"""
Build FogNet input cubes from ERA5 (N320 grid, anemoi Zarr store on S3) and fog
labels from METAR reports (Iowa Environmental Mesonet).

Each sample pairs an input time t at a station with a 32 x 32 ERA5 patch centred on
the station (predictors at t-12 h, t-6 h and t) and the observed fog state at t + lead.
Writes data/ERA5_INPUT/ERA5_CUBE_{year}_{station}_PhG{1..5}.npy and, per lead time,
data/{lead}HOURS/TARGET/target{year}_{station}_{lead}.csv (VIS_Cat: 0 = fog, 1 = non-fog).
S3 access uses AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_ENDPOINT and AWS_S3_BUCKET.

Usage:
  python prepare_base_case_data.py --start_year 2011 --end_year 2022 --target_mode C \
      --stations EICK,EIKN --lead_hours 0,6,12,24
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import io
import time
import xarray as xr
import s3fs
import dask
from dask.distributed import Client, LocalCluster
from collections import OrderedDict
from datetime import datetime, timedelta
from scipy.spatial import cKDTree

# Airport coordinates (degrees north, degrees east)
STATIONS = {
    'EICK': (51.8413, -8.4911),   # Cork
    'EIKN': (53.9103, -8.8185),   # Knock (Ireland West)
    'EIWF': (52.1872, -7.0869),   # Waterford
    'EINN': (52.7020, -8.9248),   # Shannon
    'EIDW': (53.4213, -6.2701),   # Dublin
    'EIME': (53.3017, -6.4512),   # Casement
    'EIKY': (52.1809, -9.5238),   # Kerry
    'EISG': (54.2802, -8.5992),   # Sligo
    'EIDL': (55.0442, -8.3410),   # Donegal
}

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument("--start_year", type=int, default=2011, help="Start year")
parser.add_argument("--end_year", type=int, default=2022, help="End year (inclusive)")
parser.add_argument("--years", default=None,
    help="Comma-separated list of years; overrides --start_year/--end_year")
parser.add_argument("--stations", default="EICK",
    help=f"Comma-separated station IDs; one patch and label series per station. Known: {','.join(STATIONS)}")
parser.add_argument("--lead_hours", default="24",
    help="Comma-separated lead times: inputs at t are labelled with fog at t + lead. Default=24")
parser.add_argument(
    "--target_mode", choices=["A", "B", "C"], default="C",
    help="Label source: A=T-Td proxy, B=low cloud + T-Td, C=METAR at the station")
parser.add_argument(
    "--fog_max_wind_kt", type=float, default=15.0,
    help="Mode C: reports with wind speed at or above this (kt) are not counted as fog. Default=15 kt")
parser.add_argument(
    "--months", default="all",
    help="Comma-separated months (of the label time) to keep, or 'all'. Default=all")
parser.add_argument(
    "--history_hours", default="6,12",
    help="Comma-separated hours before t whose fields are stacked with those at t "
         "(e.g. '6,12' -> t-12, t-6, t); '' for t only. Default=6,12")
parser.add_argument(
    "--patch_span_deg", default="3.4,5.6",
    help="Latitude,longitude extent of the 32 x 32 patch in degrees (about 384 km). Default=3.4,5.6")
parser.add_argument(
    "--fog_threshold_vis", type=float, default=1000.0,
    help="Visibility threshold in metres for fog (modes B & C). Default=1000m")
parser.add_argument(
    "--fog_threshold_spread", type=float, default=2.5,
    help="T-Td spread threshold in Kelvin for fog (mode A). Default=2.5 K")
parser.add_argument(
    "--fog_window_hours", type=float, default=0,
    help="Mode C: a label time is fog if a fog report occurs within +/- this many hours of it. "
         "0 = within +/-30 min (exact time). Labels go to <lead>HOURS_W<h>/; cubes are shared. Default=0")
parser.add_argument("--overwrite", action="store_true",
    help="Rebuild station-years whose cubes and labels already exist")
args = parser.parse_args()

# Paths and settings
DATA_DIR = "./data"
CUBE_DIR = os.path.join(DATA_DIR, "ERA5_INPUT")
os.makedirs(CUBE_DIR, exist_ok=True)

if args.fog_window_hours > 0 and args.target_mode != "C":
    raise SystemExit("--fog_window_hours applies to METAR labels (mode C) only")
# Label sets are kept apart by a tag: '' for the exact-time label, '_W3' for a +/-3 h window
LABEL_TAG = "" if args.fog_window_hours == 0 else f"_W{args.fog_window_hours:g}"
WINDOW_MINUTES = max(30.0, 60.0 * args.fog_window_hours)

def target_dir(lead):
    return os.path.join(DATA_DIR, f"{lead}HOURS{LABEL_TAG}", "TARGET")

stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
unknown = [s for s in stations if s not in STATIONS]
if unknown:
    raise SystemExit(f"Unknown station(s) {unknown}; add their coordinates to STATIONS")
leads = sorted({int(h) for h in args.lead_hours.split(",") if h.strip()})
months = None if args.months.lower() == "all" else {int(m) for m in args.months.split(",")}
history_hours = sorted({int(h) for h in args.history_hours.split(",") if h.strip()}, reverse=True)
offsets_hours = [-h for h in history_hours] + [0]          # oldest first, e.g. [-12, -6, 0]
span_lat, span_lon = (float(v) for v in args.patch_span_deg.split(","))
for lead in leads:
    os.makedirs(target_dir(lead), exist_ok=True)

if args.target_mode in ("A", "B") and 0 in leads:
    raise SystemExit("Modes A and B derive the label from ERA5 fields that are also inputs; at lead 0 the "
                     "label would be computed from the inputs themselves. Use mode C (METAR) for lead 0.")

print(f"Target labeling mode: {args.target_mode}")
print(f"Stations: {', '.join(stations)}")
print(f"Lead times: {', '.join(f'{l} h' for l in leads)}")
print(f"Fog label window: +/-{WINDOW_MINUTES / 60:g} h around each label time (label folders <lead>HOURS{LABEL_TAG})")
print(f"Months kept (label time): {'all' if months is None else sorted(months)}")
print(f"Input times: {', '.join('t' if o == 0 else f't{o:+d} h' for o in offsets_hours)}")

# ERA5 store on S3
def open_zarr_dataset():
    """Open the ERA5 Zarr store on S3 (credentials from the environment) as an xarray Dataset."""
    try:
        fs = s3fs.S3FileSystem(
            key=os.environ.get("AWS_ACCESS_KEY_ID"),
            secret=os.environ.get("AWS_SECRET_ACCESS_KEY"),
            client_kwargs={"endpoint_url": os.environ.get("AWS_S3_ENDPOINT")}
        )
        bucket = os.environ.get("AWS_S3_BUCKET", "shared-bucket")
        store = s3fs.S3Map(root=f"{bucket}/ml-datasets/aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8.zarr", s3=fs, check=False)
        ds = xr.open_zarr(store, consolidated=False)
        return ds
    except Exception as e:
        print(f"Error connecting to S3 Zarr: {e}")
        sys.exit(1)

# Grid mapping (nearest neighbour)
def _unit_vectors(lat, lon):
    """Points on the unit sphere, so the nearest-neighbour search uses true distances
    and works with either longitude convention (0..360 or -180..180)."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))


class GridMapper:
    """Nearest ERA5 (N320) cell for each point of a regular lat/lon patch."""
    def __init__(self, ds):
        lats, lons = ds["latitudes"].values, ds["longitudes"].values
        valid = np.isfinite(lats) & np.isfinite(lons)
        self.valid_indices = np.where(valid)[0]
        self.lats, self.lons = lats[valid], lons[valid]
        self.tree = cKDTree(_unit_vectors(self.lats, self.lons))
        print(f"ERA5 grid: {valid.sum()} cells, longitudes {np.nanmin(lons):.2f} to {np.nanmax(lons):.2f}")

    def patch(self, center_lat, center_lon, shape=(32, 32)):
        """Cell indices (row-major, north to south, west to east) of a patch centred on a point.

    Returns (indices, shape, info), info describing the requested and matched corners.
    """
        out_lats = np.linspace(center_lat + span_lat / 2, center_lat - span_lat / 2, shape[0])
        out_lons = np.linspace(center_lon - span_lon / 2, center_lon + span_lon / 2, shape[1])
        lon_grid, lat_grid = np.meshgrid(out_lons, out_lats)
        dist, k = self.tree.query(_unit_vectors(lat_grid.ravel(), lon_grid.ravel()))
        dist_km = 2 * 6371.0 * np.arcsin(np.clip(dist / 2, 0, 1))
        got_lat = self.lats[k]
        got_lon = ((self.lons[k] + 180.0) % 360.0) - 180.0
        info = {
            'center': [center_lat, center_lon], 'span_deg': [span_lat, span_lon], 'shape': list(shape),
            'requested_corners': {'NW': [out_lats[0], out_lons[0]], 'SE': [out_lats[-1], out_lons[-1]]},
            'matched_corners': {'NW': [float(got_lat[0]), float(got_lon[0])],
                                'SE': [float(got_lat[-1]), float(got_lon[-1])]},
            'max_match_distance_km': float(dist_km.max()), 'mean_match_distance_km': float(dist_km.mean()),
        }
        # N320 cells are about 31 km apart, so every point should have a cell within about 25 km
        if dist_km.max() > 50:
            raise RuntimeError(f"Patch at ({center_lat}, {center_lon}) matched cells up to "
                               f"{dist_km.max():.0f} km away: check the grid coordinates")
        return self.valid_indices[k], shape, info

# Predictors
# Pressure levels used, from the surface layer up to 700 hPa
LEVELS = [1000, 925, 850, 700]

# Raw ERA5 variables to fetch: local name -> Zarr variable name
VAR_MAPPING = OrderedDict(
    [('u10', '10u'), ('v10', '10v'), ('t2m', '2t'), ('d2m', '2d'), ('sp', 'sp'), ('skt', 'skt')]
    + [(f"{p}{lev}", f"{p}_{lev}") for p in ('t', 'u', 'v', 'q', 'w') for lev in LEVELS]
)


def _levels(prefix):
    """Names of a pressure-level variable at every level in LEVELS."""
    return [f"{prefix}{lev}" for lev in LEVELS]


# Five predictor groups, one FogNet input each. Friction velocity, TKE and
# model visibility are not used.
PHYSICAL_GROUPS = OrderedDict([
    # G1 wind: U/V at 10 m and on levels
    ('PhG1', ['u10'] + _levels('u') + ['v10'] + _levels('v')),
    # G2 moisture: specific humidity on levels
    ('PhG2', _levels('q')),
    # G3 thermodynamic profile: TMP 2 m and levels, DPT 2 m, RH 2 m and levels
    ('PhG3', ['t2m'] + _levels('t') + ['d2m', 'rh2m'] + _levels('rh')),
    # G4 moisture/microphysics: surface Q, TMP-DPT, T at the LCL, vertical velocity on levels
    ('PhG4', ['q2m', 'tmp_dpt', 'tlcl'] + _levels('w')),
    # G5 surface temperature: ERA5 skin temperature over land and sea, Td2m - skt, T2m - skt.
    # Saved at 32 x 32; FogNet resamples it to 384 x 384 itself.
    ('PhG5', ['sst', 'dpt_sst', 'tmp_sst']),
])


def _saturation_vapour_pressure(t_k):
    """Saturation vapour pressure over water in hPa (Bolton 1980, eq. 10); t_k in K."""
    return 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))


def derive_features(raw):
    """
    Build every predictor in PHYSICAL_GROUPS from the raw ERA5 fields.

    raw: dict of variable name -> array (T, 32, 32). Units: K, Pa, m/s, kg/kg, Pa/s.
    Derived fields:
      rh2m, rh{lev}  relative humidity (%), from T and Td at 2 m, and from T, q, p on levels
      q2m            2 m specific humidity (kg/kg), from Td and surface pressure
      tmp_dpt        dew point depression T2m - Td2m (K)
      tlcl           temperature at the lifted condensation level (K), Bolton (1980) eq. 15
      sst            ERA5 skin temperature skt (K), over land and sea
      dpt_sst, tmp_sst   Td2m - skt and T2m - skt (K)
    """
    f = dict(raw)
    t2m, d2m = raw['t2m'], raw['d2m']
    e2m = _saturation_vapour_pressure(d2m)                      # actual vapour pressure, hPa
    f['rh2m'] = 100.0 * e2m / _saturation_vapour_pressure(t2m)
    for lev in LEVELS:
        q = raw[f'q{lev}']
        e = q * lev / (0.622 + 0.378 * q)                       # vapour pressure, hPa
        f[f'rh{lev}'] = 100.0 * e / _saturation_vapour_pressure(raw[f't{lev}'])
    p_sfc = raw['sp'] / 100.0                                   # Pa -> hPa
    f['q2m'] = 0.622 * e2m / (p_sfc - 0.378 * e2m)
    f['tmp_dpt'] = t2m - d2m
    f['tlcl'] = 1.0 / (1.0 / (d2m - 56.0) + np.log(t2m / d2m) / 800.0) + 56.0
    f['sst'] = raw['skt']
    f['dpt_sst'] = d2m - raw['skt']
    f['tmp_sst'] = t2m - raw['skt']
    return {k: v.astype(np.float32) for k, v in f.items()}


# Feature extraction
def extract_features(ds_slice, indices, target_shape=(32, 32)):
    """Fetch the raw variables for the 32 x 32 domain and return all predictors (see derive_features)."""
    zarr_vars = ds_slice.attrs.get("variables", [])
    if not zarr_vars:
        raise ValueError("The 'variables' attribute is missing from the Zarr dataset.")
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    missing = [v for v in VAR_MAPPING.values() if v not in var_to_idx]
    if missing:
        raise ValueError(f"Variables missing from the Zarr store: {missing}")

    print(f"    Fetching {len(VAR_MAPPING)} variables for bounding box from S3...")
    # Selecting cell=indices before .values makes Dask read only the patch cells.
    subset = ds_slice["data"].isel(
        variable=[var_to_idx[v] for v in VAR_MAPPING.values()],
        ensemble=0,
        cell=indices
    ).values                                                    # (T, n_vars, 1024)
    subset = np.nan_to_num(subset, nan=0.0)

    raw = {name: subset[:, i, :].reshape(-1, target_shape[0], target_shape[1])
           for i, name in enumerate(VAR_MAPPING)}
    return derive_features(raw)


# Cube saving
def save_cube(features, rows_per_offset, key, group, var_names):
    """
    Save a (samples, H, W, D) cube. The variable axis stacks var_names at each input
    time, oldest first: D = [vars at t-12 h, vars at t-6 h, vars at t].

    rows_per_offset: for each input time, the row of `features` for every sample.
    """
    cube = np.stack([features[v][rows] for rows in rows_per_offset for v in var_names], axis=-1)
    # Uncompressed .npy so training can memory-map it. Written to a temporary file
    # and renamed, so an interrupted run does not leave a truncated cube.
    path = os.path.join(CUBE_DIR, f"ERA5_CUBE_{key}_{group}.npy")
    with open(path + ".tmp", "wb") as fh:
        np.save(fh, cube.astype(np.float32))
    os.replace(path + ".tmp", path)


def cube_paths(key):
    """Paths of the five group cubes of a station-year."""
    return [os.path.join(CUBE_DIR, f"ERA5_CUBE_{key}_{group}.npy") for group in PHYSICAL_GROUPS]


def label_paths(year, station):
    """Label file of a station-year for every lead time."""
    return [os.path.join(target_dir(lead), f"target{year}_{station}_{lead}.csv") for lead in leads]

# Label mode A: T - Td spread
def targets_mode_a(ds_slice, indices, target_shape, threshold_k):
    """Fog labels from the patch-mean T2m - Td2m spread at each time in ds_slice."""
    print(f"  [Mode A] Computing T-Td spread labels (threshold={threshold_k} K)...")
    
    zarr_vars = ds_slice.attrs.get("variables", [])
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    t2m_idx = var_to_idx['2t']
    d2m_idx = var_to_idx['2d']
    
    # Select the patch cells before .values so only they are read
    t2m_flat = ds_slice['data'].isel(variable=t2m_idx, ensemble=0, cell=indices).values
    d2m_flat = ds_slice['data'].isel(variable=d2m_idx, ensemble=0, cell=indices).values
    
    t2m = t2m_flat.reshape(-1, target_shape[0], target_shape[1])
    d2m = d2m_flat.reshape(-1, target_shape[0], target_shape[1])
    times = pd.to_datetime(ds_slice["dates"].values)
    
    spread = t2m - d2m                        # (T, H, W)
    spread_mean = spread.mean(axis=(1, 2))    # (T,) patch mean
    
    # Labels: 0 = fog, 1 = non-fog
    is_fog = spread_mean < threshold_k
    fog_label = (~is_fog).astype(int)
    vis_proxy = spread_mean * 400.0           # rough visibility proxy, for display only
    
    fog_count = is_fog.sum()
    total = len(fog_label)
    print(f"  [Mode A] Fog events: {fog_count}/{total} ({fog_count/total*100:.1f}%)")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'VIS':     vis_proxy,
        'VIS_Cat': fog_label
    })
    return df

# Label mode B: low cloud cover
def targets_mode_b(ds_slice, indices, target_shape, spread_threshold_k):
    """
    Fog labels from patch-mean low cloud cover and T - Td spread at each time in ds_slice.
    Falls back to mode A (with spread_threshold_k) if the Zarr store has no 'lcc'.
    """
    print(f"  [Mode B] Two-condition fog criterion: LCC > 0.85 AND T-Td < 4 K ...")
    
    zarr_vars = ds_slice.attrs.get("variables", [])
    var_to_idx = {v: i for i, v in enumerate(zarr_vars)}
    
    if 'lcc' not in var_to_idx:
        print(f"  [Mode B] ERROR: No 'lcc' variable in Zarr store. Falling back to Mode A.")
        return targets_mode_a(ds_slice, indices, target_shape, spread_threshold_k)
        
    t2m_idx = var_to_idx['2t']
    d2m_idx = var_to_idx['2d']
    lcc_idx = var_to_idx['lcc']
    
    # Select the patch cells before .values so only they are read
    t2m_flat = ds_slice['data'].isel(variable=t2m_idx, ensemble=0, cell=indices).values
    d2m_flat = ds_slice['data'].isel(variable=d2m_idx, ensemble=0, cell=indices).values
    lcc_flat = ds_slice['data'].isel(variable=lcc_idx, ensemble=0, cell=indices).values
    
    t2m = t2m_flat.reshape(-1, target_shape[0], target_shape[1])
    d2m = d2m_flat.reshape(-1, target_shape[0], target_shape[1])
    lcc = lcc_flat.reshape(-1, target_shape[0], target_shape[1])
    times = pd.to_datetime(ds_slice["dates"].values)

    spread_mean = (t2m - d2m).mean(axis=(1, 2))          # (T,)
    lcc_mean    = lcc.mean(axis=(1, 2))

    # Fog: high low-cloud cover and near saturation. Labels: 0 = fog, 1 = non-fog
    is_fog = (lcc_mean > 0.85) & (spread_mean < 4.0)
    fog_label = (~is_fog).astype(int)

    fog_count = is_fog.sum()
    total = len(fog_label)
    print(f"  [Mode B] Fog events: {fog_count}/{total} ({fog_count/total*100:.1f}%)")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'LCC':     lcc_mean,
        'TdSpread': spread_mean,
        'VIS_Cat': fog_label
    })
    return df

# Label mode C: METAR reports
def _reports_fog_or_mist(wxcodes):
    """True if a METAR present-weather group reports fog or mist at the station.

    Matches FG (including BCFG, MIFG, PRFG, FZFG) and BR; VCFG (fog in the vicinity)
    does not count.
    """
    if not isinstance(wxcodes, str):
        return False
    return any((tok.endswith("FG") or tok.endswith("BR")) and not tok.startswith("VC")
               for tok in wxcodes.split())


METAR_CACHE_DIR = "./data/METAR/"
RETRY_STATUS = {429, 500, 502, 503, 504}


def _download_metar(params, cache_name, attempts=6, first_wait_s=30):
    """
    Iowa Environmental Mesonet CSV for `params`. Temporary failures (HTTP 429/5xx,
    timeouts, connection errors) are retried after 30 s, 60 s, 120 s, ...
    Downloads with data are cached in METAR_CACHE_DIR and reused on later runs.
    """
    import requests
    cache_path = os.path.join(METAR_CACHE_DIR, cache_name)
    if os.path.exists(cache_path):
        print(f"  [Mode C] Using cached METAR data {cache_path}")
        with open(cache_path, encoding="utf-8") as fh:
            return fh.read()

    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, params=params, timeout=300)
            if resp.status_code == 200:
                # Cache only replies with data rows; an empty reply may be a temporary
                # gap on the server side and is requested again on the next run.
                if len(resp.text.strip().splitlines()) > 1:
                    os.makedirs(METAR_CACHE_DIR, exist_ok=True)
                    with open(cache_path + ".tmp", "w", encoding="utf-8") as fh:
                        fh.write(resp.text)
                    os.replace(cache_path + ".tmp", cache_path)
                return resp.text
            if resp.status_code not in RETRY_STATUS:
                raise RuntimeError(f"[Mode C] METAR API returned {resp.status_code}")
            problem = f"HTTP {resp.status_code}"
        except (requests.ConnectionError, requests.Timeout) as err:
            problem = type(err).__name__
        if attempt == attempts:
            raise RuntimeError(f"[Mode C] METAR download failed after {attempts} attempts ({problem})")
        wait = first_wait_s * 2 ** (attempt - 1)
        print(f"  [Mode C] {problem}; retrying in {wait} s (attempt {attempt + 1}/{attempts})...")
        time.sleep(wait)


def targets_mode_c(ds_slice, station_ids_str, threshold_m, max_wind_kt, window_minutes=30, times=None):
    """
    Fog labels from METAR reports (Iowa Environmental Mesonet) at each time in
    ds_slice, or at `times` if given.

    station_ids_str is one station ID, or a comma-separated list (fog if any station
    reports fog). A time is fog (0) if a report within +/- window_minutes has
    visibility < threshold_m, a fog or mist code (FG/BR) and wind < max_wind_kt;
    non-fog (1) if it has valid reports but none qualifies; missing (-1) if no report
    has a valid visibility. The caller drops missing times.
    """
    stations = [s.strip().upper() for s in station_ids_str.split(',')]
    print(f"  [Mode C] Fetching METAR data for stations: {stations}")

    # Label times: the ERA5 times of ds_slice, or explicit times for leads that are not a
    # multiple of the ERA5 step (e.g. 3 h: labels at 03/09/15/21 UTC)
    times = pd.to_datetime(ds_slice['dates'].values) if times is None else pd.DatetimeIndex(times)
    start_dt = min(times) - timedelta(minutes=window_minutes + 30)
    end_dt   = max(times) + timedelta(days=1)

    params = {
        'station':  stations, 'data': ['vsby', 'sknt', 'wxcodes'],
        'year1': start_dt.year, 'month1': start_dt.month, 'day1': start_dt.day,
        'year2': end_dt.year, 'month2': end_dt.month, 'day2': end_dt.day,
        'tz': 'Etc/UTC', 'format': 'onlycomma', 'latlon': 'no',
        'missing': 'M', 'trace': 'T', 'direct': 'no', 'report_type': ['3', '4'],
    }

    print("  [Mode C] Downloading from Iowa State Mesonet API...")
    cache_name = f"{'_'.join(stations)}_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.csv"
    text = _download_metar(params, cache_name)

    obs = pd.read_csv(io.StringIO(text), comment='#', na_values=['M'])
    if 'vsby' not in obs.columns:
        raise RuntimeError("[Mode C] Unexpected METAR reply. Response sample:\n" + text[:500])
    if obs.empty:
        print(f"  [Mode C] WARNING: no METAR reports for {stations} in this period; all times marked as missing")
        return pd.DataFrame({'Date': [t.strftime('%Y%m%d%H') for t in times],
                             'VIS': np.nan, 'VIS_Cat': np.full(len(times), -1)})
    obs['valid'] = pd.to_datetime(obs['valid'])
    obs['vis_m'] = pd.to_numeric(obs['vsby'], errors='coerce') * 1609.34     # statute miles -> m
    obs['sknt'] = pd.to_numeric(obs['sknt'], errors='coerce')
    obs['fog_wx'] = obs['wxcodes'].apply(_reports_fog_or_mist)
    # Missing wind does not rule out fog; only a reported strong wind does.
    calm_enough = ~(obs['sknt'] >= max_wind_kt)
    obs['is_fog'] = (obs['vis_m'] < threshold_m) & obs['fog_wx'] & calm_enough
    obs = obs.dropna(subset=['vis_m']).set_index('valid').sort_index()

    fog_labels, vis_values, n_wind_vetoed = [], [], 0
    for t in times:
        window = obs.loc[t - timedelta(minutes=window_minutes):t + timedelta(minutes=window_minutes)]
        if window.empty:
            fog_labels.append(-1)
            vis_values.append(np.nan)
            continue
        fog_labels.append(0 if window['is_fog'].any() else 1)
        vis_values.append(window['vis_m'].min())
        low_fog = (window['vis_m'] < threshold_m) & window['fog_wx']
        if low_fog.any() and not window['is_fog'].any():
            n_wind_vetoed += 1

    fog_labels = np.array(fog_labels)
    n_valid = int((fog_labels >= 0).sum())
    fog_count = int((fog_labels == 0).sum())
    print(f"  [Mode C] Fog events: {fog_count}/{n_valid} ({fog_count/max(n_valid, 1)*100:.1f}%)  "
          f"missing: {len(fog_labels) - n_valid}  removed by wind rule: {n_wind_vetoed}")

    df = pd.DataFrame({
        'Date':    [t.strftime('%Y%m%d%H') for t in times],
        'VIS':     vis_values,
        'VIS_Cat': fog_labels
    })
    return df

# Labels only, without S3 access
def labels_from_existing_cubes(years):
    """Write labels for station-years whose input cubes already exist (mode C only).

    The cubes hold one row per 6-hourly input time of the year (row i = 1 January 00 UTC +
    6 h * i), so the input times are known without opening the ERA5 store; they are checked
    against the existing 0 h label files (InputDate and CubeRow) before any label is written.
    Returns False, without writing anything, if any station-year still needs ERA5.
    """
    if args.target_mode != "C" or args.history_hours.replace(" ", "") != "6,12":
        return False
    zero_dir = os.path.join(DATA_DIR, "0HOURS", "TARGET")
    plan = []
    for station in stations:
        for year in years:
            key = f"{year}_{station}"
            if not args.overwrite and all(map(os.path.exists, label_paths(year, station))):
                continue
            zero = os.path.join(zero_dir, f"target{year}_{station}_0.csv")
            if not os.path.exists(zero):
                return False
            z = pd.read_csv(zero, dtype={'InputDate': str})
            if len(z) == 0:                                   # station-year without observations
                plan.append((station, year, None))
                continue
            if not all(map(os.path.exists, cube_paths(key))):
                return False
            n_rows = np.load(cube_paths(key)[0], mmap_mode="r").shape[0]
            inputs = pd.date_range(f"{year}-01-01 00:00", periods=n_rows, freq="6h")
            if n_rows != 4 * (366 if pd.Timestamp(f"{year}-12-31").dayofyear == 366 else 365) or \
                    (pd.to_datetime(z['InputDate'], format="%Y%m%d%H").values != inputs[z['CubeRow']].values).any():
                raise SystemExit(f"{key}: cube rows do not match the 0 h labels' input times; "
                                 "rebuild with S3 access instead")
            plan.append((station, year, inputs))
    print("Input cubes exist for every station-year that needs labels: building labels from METAR "
          "without opening the ERA5 store")
    for station, year, inputs in plan:
        key = f"{year}_{station}"
        if inputs is None:
            for path in label_paths(year, station):
                pd.DataFrame(columns=['InputDate', 'Date', 'Station', 'CubeRow', 'VIS', 'VIS_Cat']).to_csv(path, index=False)
            print(f"\n{key}: no observations (recorded earlier); empty label files written")
            continue
        print(f"\nProcessing {key} (labels only)...")
        for lead in leads:
            lab_times = inputs + pd.Timedelta(hours=lead)
            lab = targets_mode_c(None, station, args.fog_threshold_vis, args.fog_max_wind_kt, WINDOW_MINUTES,
                                 times=lab_times)
            vis_cat = lab['VIS_Cat'].values
            in_season = np.ones(len(inputs), bool) if months is None else np.isin(lab_times.month, list(months))
            rows = np.where(in_season & (vis_cat >= 0))[0]
            df = pd.DataFrame({
                'InputDate': [t.strftime('%Y%m%d%H') for t in inputs[rows]],
                'Date':      lab['Date'].values[rows],
                'Station':   station,
                'CubeRow':   rows,
                'VIS':       lab['VIS'].values[rows],
                'VIS_Cat':   vis_cat[rows].astype(int),
            })
            path = os.path.join(target_dir(lead), f"target{year}_{station}_{lead}.csv")
            df.to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)
            n_fog = int((df['VIS_Cat'] == 0).sum())
            print(f"  Lead {lead:>2} h: {len(df)}/{len(inputs)} samples kept "
                  f"({int((~in_season).sum())} outside months, {int((in_season & (vis_cat < 0)).sum())} no observation), "
                  f"{n_fog} fog ({100 * n_fog / max(len(df), 1):.1f}%) -> {path}")
        print(f"Finished {key}: {len(inputs)} input times.")
    return True


# Main
if __name__ == "__main__":
    _years = ([int(y) for y in args.years.split(',')] if args.years
              else range(args.start_year, args.end_year + 1))
    if labels_from_existing_cubes(_years):
        sys.exit(0)

    print("Starting Dask LocalCluster...")
    cluster = LocalCluster(n_workers=4, threads_per_worker=2, memory_limit='4GB')
    client = Client(cluster)
    print(f"Dask dashboard: {client.dashboard_link}")

    print("Opening Zarr store from S3...")
    ds = open_zarr_dataset()
    mapper = GridMapper(ds)

    times_array = pd.to_datetime(ds["dates"].values)
    n_times = len(times_array)
    step_hours = int(round(np.median(np.diff(times_array.values)) / np.timedelta64(1, 'h')))
    if any(o % step_hours for o in offsets_hours):
        raise ValueError(f"History hours must be multiples of the {step_hours} h data interval")
    # Leads on the ERA5 time grid take their labels at ERA5 times; other leads (e.g. 3 h) take
    # them from METAR at t + lead directly, which only mode C can do.
    grid_leads = [l for l in leads if l % step_hours == 0]
    off_grid_leads = [l for l in leads if l % step_hours]
    if off_grid_leads and args.target_mode != "C":
        raise SystemExit(f"Leads {off_grid_leads} h are not multiples of the {step_hours} h ERA5 step; "
                         "only METAR labels (mode C) can be taken at those times")
    offset_steps = [o // step_hours for o in offsets_hours]
    lead_steps = {l: l // step_hours for l in grid_leads}

    years = ([int(y) for y in args.years.split(',')] if args.years
             else range(args.start_year, args.end_year + 1))

    for station in stations:
        lat0, lon0 = STATIONS[station]
        indices, target_shape, info = mapper.patch(lat0, lon0)
        info['station'] = station
        with open(os.path.join(CUBE_DIR, f"patch_{station}.json"), "w") as fh:
            json.dump(info, fh, indent=2)
        print(f"\n=== {station} ({lat0:.2f}N, {lon0:.2f}E): patch NW {info['matched_corners']['NW']}, "
              f"SE {info['matched_corners']['SE']}, max match distance {info['max_match_distance_km']:.1f} km")

        for year in years:
            key = f"{year}_{station}"
            labels_done = all(map(os.path.exists, label_paths(year, station)))
            no_data = labels_done and all(len(pd.read_csv(p)) == 0 for p in label_paths(year, station))
            if not args.overwrite and labels_done and (no_data or all(map(os.path.exists, cube_paths(key)))):
                print(f"\n{key}: {'no observations (recorded earlier)' if no_data else 'cubes and labels already exist'}, skipping")
                continue
            print(f"\nProcessing {key}...")
            valid_idx = np.where(times_array.year == year)[0]
            if len(valid_idx) == 0:
                raise ValueError(f"No data found for year {year} in Zarr store. Halting pipeline.")

            # Inputs: every time of the year whose full history is in the archive.
            # History fields for early January come from the end of the previous year.
            input_idx = valid_idx[valid_idx + min(offset_steps) >= 0]
            for o, k in zip(offsets_hours, offset_steps):
                if ((times_array[input_idx + k] - times_array[input_idx]) != pd.Timedelta(hours=o)).any():
                    raise ValueError(f"{key}: history times at the wrong spacing (gap in the Zarr time axis)")

            # Labels for every time any lead needs: from the first input to the last input
            # plus the longest lead (late-December labels come from the next January).
            lab_lo = int(input_idx[0])
            lab_hi = int(min(input_idx[-1] + max(lead_steps.values(), default=0), n_times - 1))
            labels = None
            if grid_leads:
                label_range = np.arange(lab_lo, lab_hi + 1)
                ds_label = ds.isel(time=label_range)
                if args.target_mode == "A":
                    labels = targets_mode_a(ds_label, indices, target_shape, args.fog_threshold_spread)
                elif args.target_mode == "B":
                    labels = targets_mode_b(ds_label, indices, target_shape, args.fog_threshold_spread)
                else:
                    labels = targets_mode_c(ds_label, station, args.fog_threshold_vis, args.fog_max_wind_kt, WINDOW_MINUTES)
            # Off-grid leads: one METAR label per input time, at t + lead
            off_grid_labels = {
                lead: targets_mode_c(None, station, args.fog_threshold_vis, args.fog_max_wind_kt, WINDOW_MINUTES,
                                     times=times_array[input_idx] + pd.Timedelta(hours=lead))
                for lead in off_grid_leads}

            # A station-year without any observation gets empty label files and no cubes
            all_cats = ([labels['VIS_Cat'].values] if labels is not None else []) + \
                       [l['VIS_Cat'].values for l in off_grid_labels.values()]
            if all((c < 0).all() for c in all_cats):
                for path in label_paths(year, station):
                    pd.DataFrame(columns=['InputDate', 'Date', 'Station', 'CubeRow', 'VIS', 'VIS_Cat']).to_csv(path, index=False)
                print(f"  {key}: no observations at all; empty label files written, no cubes. Skipping.")
                continue

            # Input cubes (shared by all lead times and label sets): one row per input time.
            # Existing cubes are reused, so another label set does not re-extract ERA5.
            if not args.overwrite and all(map(os.path.exists, cube_paths(key))):
                print(f"  Reusing existing input cubes for {key}")
            else:
                needed = np.unique(np.concatenate([input_idx + k for k in offset_steps]))
                print(f"  Extracting and regridding features for {len(needed)} times...")
                features = extract_features(ds.isel(time=needed), indices, target_shape)
                rows_per_offset = [np.searchsorted(needed, input_idx + k) for k in offset_steps]
                for group, var_names in PHYSICAL_GROUPS.items():
                    save_cube(features, rows_per_offset, key, group, var_names)

            # Labels per lead time
            for lead in leads:
                if lead in off_grid_labels:
                    # METAR exists beyond the ERA5 archive, so every input time gets a label time
                    lab = off_grid_labels[lead]
                    ok = np.ones(len(input_idx), dtype=bool)
                    label_months = (times_array[input_idx] + pd.Timedelta(hours=lead)).month
                else:
                    lab_idx = input_idx + lead_steps[lead]
                    ok = lab_idx <= lab_hi
                    spacing = (times_array[np.minimum(lab_idx, n_times - 1)] - times_array[input_idx])
                    if (ok & (spacing != pd.Timedelta(hours=lead))).any():
                        raise ValueError(f"{key}: label times at the wrong spacing (gap in the Zarr time axis)")
                    lab = labels.iloc[np.where(ok, lab_idx - lab_lo, 0)].reset_index(drop=True)
                    label_months = times_array[np.minimum(lab_idx, n_times - 1)].month
                vis_cat = np.where(ok, lab['VIS_Cat'].values, -1)
                in_season = ok.copy() if months is None else ok & np.isin(label_months, list(months))
                keep = in_season & (vis_cat >= 0)
                rows = np.where(keep)[0]
                df = pd.DataFrame({
                    'InputDate': [t.strftime('%Y%m%d%H') for t in times_array[input_idx[rows]]],
                    'Date':      lab['Date'].values[rows],
                    'Station':   station,
                    'CubeRow':   rows,
                    'VIS':       lab['VIS'].values[rows] if 'VIS' in lab else np.nan,
                    'VIS_Cat':   vis_cat[rows].astype(int),
                })
                path = os.path.join(target_dir(lead), f"target{year}_{station}_{lead}.csv")
                df.to_csv(path + ".tmp", index=False)
                os.replace(path + ".tmp", path)
                n_fog = int((df['VIS_Cat'] == 0).sum())
                print(f"  Lead {lead:>2} h: {len(df)}/{len(input_idx)} samples kept "
                      f"({int((~ok).sum())} beyond archive, {int((ok & ~in_season).sum())} outside months, "
                      f"{int((in_season & (vis_cat < 0)).sum())} no observation), "
                      f"{n_fog} fog ({100 * n_fog / max(len(df), 1):.1f}%) -> {path}")

            print(f"Finished {key}: {len(input_idx)} input times.")

    client.close()
    cluster.close()
