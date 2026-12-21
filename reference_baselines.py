"""Reference forecasts (climatology, persistence, logistic regression, dew-point rule), scored
like FogNet on the same samples with the probability threshold of maximum HSS on training data.
Logistic regression uses all predictors at the patch centre; the dew-point rule forecasts fog
when T2m - Td2m is below a trained threshold and the 10 m wind is below 15 kt.
Writes the score table (--out) and, next to it, reference_predictions.csv and
reference_thresholds.json for bootstrap_ci.py.
Usage: python reference_baselines.py --lead_hours 24 [--label_tag _W3] --out runs/<run_folder>/lead_24h_w0/reference_baselines.csv
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
import cnn_evaluate                                                  # noqa: E402
from fognet_data import load_split, load_cube, sample_keys, target_dir  # noqa: E402

SPLITS = cnn_evaluate.SPLIT_NAMES


def as_probs(p_nonfog):
    """Return an (N, 2) array [P(fog), P(non-fog)], the layout expected by cnn_evaluate."""
    p_nonfog = np.asarray(p_nonfog, dtype=float)
    return np.c_[1.0 - p_nonfog, p_nonfog]


def centre_group(group_files, rows):
    """Predictors of one group at the patch-centre grid point, shape (samples, depth)."""
    parts = []
    for path, r in zip(group_files, rows):
        cube = load_cube(path)
        row_c, col_c = cube.shape[1] // 2, cube.shape[2] // 2
        parts.append(np.asarray(cube[r][:, row_c, col_c, :]))
    return np.concatenate(parts)


def centre_features(files, rows):
    """Predictors of all groups at the patch-centre grid point, shape (samples, features)."""
    return np.concatenate([centre_group(group_files, rows) for group_files in files], axis=1)


# Variables of groups 1 and 4 per input time, in cube order (prepare_base_case_data.PHYSICAL_GROUPS).
# Input times are stacked oldest first, so the values at time t are the last block of the depth axis.
G1_VARS = ['u10', 'u1000', 'u925', 'u850', 'u700', 'v10', 'v1000', 'v925', 'v850', 'v700']
G4_VARS = ['q2m', 'tmp_dpt', 'tlcl', 'w1000', 'w925', 'w850', 'w700']
FOG_MAX_WIND_MS = 15 * 0.514444      # 15 kt, the wind limit of the fog labels


def dewpoint_rule_score(files, rows):
    """Dew-point depression rule at the station grid point at the input time t.

    Returns a pseudo-probability of non-fog P = 1 - exp(-(T2m - Td2m) / 2 K), set to 1 where the
    10 m wind is 15 kt or more, so the usual threshold scan on P picks the depression threshold
    (P <= p  <=>  T2m - Td2m <= -2 ln(1 - p) K). Also returns the depression (K) and wind (m/s).
    """
    g1, g4 = centre_group(files[0], rows), centre_group(files[3], rows)
    if g1.shape[1] % len(G1_VARS) or g4.shape[1] % len(G4_VARS):
        raise ValueError("Unexpected cube depth: group variables do not match prepare_base_case_data.PHYSICAL_GROUPS")
    t1, t4 = g1.shape[1] - len(G1_VARS), g4.shape[1] - len(G4_VARS)      # start of the block at time t
    wind = np.hypot(g1[:, t1 + G1_VARS.index('u10')], g1[:, t1 + G1_VARS.index('v10')])
    depression = np.maximum(g4[:, t4 + G4_VARS.index('tmp_dpt')], 0.0)
    p_nonfog = np.where(wind < FOG_MAX_WIND_MS, 1.0 - np.exp(-depression / 2.0), 1.0)
    return p_nonfog, depression, wind


def depression_threshold(p):
    """T2m - Td2m threshold (K) equivalent to a threshold p on the pseudo-probability."""
    return float(-2.0 * np.log(1.0 - min(p, 0.999999)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--lead_hours", type=int, default=24)
    parser.add_argument("--label_tag", default="",
                        help="Label set: '' = fog at the label time, '_W3' = fog within +/-3 h (folder <lead>HOURS<tag>)")
    parser.add_argument("--stations", default="EICK,EIKN")
    parser.add_argument("--train_years", default="2011,2012,2013,2014,2015,2016,2017,2019,2021")
    parser.add_argument("--val_years", default="2018,2020")
    parser.add_argument("--test_years", default="2022")
    parser.add_argument("--out", default="runs/reference_baselines.csv")
    args = parser.parse_args()

    lead, tag = args.lead_hours, args.label_tag
    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    years = {'training': args.train_years.split(","), 'validation': args.val_years.split(","),
             'testing': args.test_years.split(",")}
    data = {s: load_split(args.data_dir, sample_keys(years[s], stations), lead, tag) for s in SPLITS}
    tables = {s: data[s][2] for s in SPLITS}
    labels = {s: tables[s]['VIS_Cat'].to_numpy(dtype=int) for s in SPLITS}
    station_of = {s: tables[s]['Station'].to_numpy() for s in SPLITS}
    predictions = {s: tables[s][['Station', 'InputDate', 'Date', 'VIS_Cat']].assign(split=s) for s in SPLITS}
    thresholds = {}

    rows = []

    def add_row(method, mode, split, station, threshold, scores, sel, note):
        rows.append({'method': method, 'thresholds': mode, 'split': split, 'station': station, 'threshold': threshold,
                     'note': note, 'samples': int(sel.sum()), 'fog': int((labels[split][sel] == 0).sum()),
                     **dict(zip(cnn_evaluate.REPORT_LABELS, [float(v) for v in scores]))})

    # Climatology: constant forecast of the training fog rate
    fog_rate = float(np.mean(labels['training'] == 0))
    probs = {s: as_probs(np.full(len(labels[s]), 1.0 - fog_rate)) for s in SPLITS}
    thr, scores = cnn_evaluate.evaluate_with_training_threshold(*[(labels[s], probs[s]) for s in SPLITS])
    for s, sc in zip(SPLITS, scores):
        add_row('Climatology', 'global', s, 'all', thr, sc, np.ones(len(labels[s]), bool),
                f"constant P(fog) = {fog_rate:.3f}")
    thresholds['Climatology'] = {'global': float(thr), 'fog_rate': fog_rate}

    # Persistence: fog observed at the input time. Always the exact-time observation, since a
    # windowed label at t includes reports up to t + window, not yet known at the input time.
    if lead > 0:
        # Observed fog by (station, time) from the exact-time labels. The 0 h labels cover every
        # input time (00/06/12/18 UTC); for leads off the 6 h grid (e.g. 3 h) they are required.
        observed = {}
        obs_paths = []
        for d, L in [(target_dir(args.data_dir, 0, ""), 0), (target_dir(args.data_dir, lead, ""), lead)]:
            obs_paths += glob.glob(os.path.join(d, f"target*_{L}.csv"))
        if not obs_paths or (lead % 6 and not glob.glob(os.path.join(target_dir(args.data_dir, 0, ""), "target*_0.csv"))):
            raise SystemExit(f"Persistence needs the exact-time labels at the input times "
                             f"({target_dir(args.data_dir, 0, '')}; prepare_base_case_data.py --lead_hours 0 "
                             f"--fog_window_hours 0)")
        for path in obs_paths:
            t = pd.read_csv(path, dtype={'Date': str, 'Station': str})
            observed.update(zip(zip(t['Station'], t['Date']), t['VIS_Cat'].astype(int)))
        note = "fog at t -> fog at t + lead"
        for s in SPLITS:
            t = tables[s]
            obs_now = pd.Series([observed.get(k) for k in zip(t['Station'], t['InputDate'])], dtype=float).to_numpy()
            keep = ~np.isnan(obs_now)
            predictions[s]['Persistence_P_nonfog'] = obs_now
            p = as_probs(np.nan_to_num(obs_now, nan=1.0))
            add_row('Persistence', 'fixed', s, 'all', 0.5, cnn_evaluate.test_eval(labels[s][keep], p[keep], 0.5), keep, note)
            for st in stations:
                sel = (station_of[s] == st) & keep
                if sel.any():
                    add_row('Persistence', 'fixed', s, st, 0.5, cnn_evaluate.test_eval(labels[s][sel], p[sel], 0.5), sel, note)
            print(f"Persistence {s}: observation at input time available for {keep.sum()}/{len(keep)} samples")
        thresholds['Persistence'] = {'fixed': 0.5}
    else:
        print("Persistence: not defined at lead 0 (it would be the label itself); skipped")

    # Logistic regression on the predictors at the patch-centre grid point
    X = {s: centre_features(data[s][0], data[s][1]) for s in SPLITS}
    for s in SPLITS:
        if len(X[s]) != len(labels[s]):
            raise ValueError(f"{s}: {len(X[s])} input samples but {len(labels[s])} labels")
    mean, std = X['training'].mean(axis=0), X['training'].std(axis=0)
    std[std < 1e-12] = 1.0
    model = LogisticRegression(max_iter=5000)
    model.fit((X['training'] - mean) / std, labels['training'])
    # predict_proba columns follow model.classes_ = [0 (fog), 1 (non-fog)]
    probs = {s: model.predict_proba((X[s] - mean) / std) for s in SPLITS}
    lr_rows, g_thr, s_thr = cnn_evaluate.station_score_table({s: (labels[s], probs[s], station_of[s]) for s in SPLITS})
    note = f"{X['training'].shape[1]} predictors at the patch centre"
    rows += [{'method': 'Logistic regression', 'note': note, **r} for r in lr_rows]
    for s in SPLITS:
        predictions[s]['LR_P_nonfog'] = probs[s][:, 1]
    thresholds['Logistic regression'] = {'global': float(g_thr), 'per_station': {k: float(v) for k, v in s_thr.items()}}

    # Dew-point depression rule at the station grid point at the input time
    dpd = {s: dewpoint_rule_score(data[s][0], data[s][1]) for s in SPLITS}
    dpd_rows, g_thr, s_thr = cnn_evaluate.station_score_table(
        {s: (labels[s], as_probs(dpd[s][0]), station_of[s]) for s in SPLITS})
    note = (f"fog if T2m - Td2m <= {depression_threshold(g_thr):.2f} K (training) and 10 m wind < 15 kt, "
            "station grid point at the input time")
    rows += [{'method': 'Dew-point rule', 'note': note, **r} for r in dpd_rows]
    for s in SPLITS:
        predictions[s]['DPD_P_nonfog'] = dpd[s][0]
    thresholds['Dew-point rule'] = {
        'global': float(g_thr), 'per_station': {k: float(v) for k, v in s_thr.items()},
        'depression_K_global': depression_threshold(g_thr),
        'depression_K_per_station': {k: depression_threshold(v) for k, v in s_thr.items()}}
    print(f"Dew-point rule: {note}; per station " + ", ".join(
        f"{k} {depression_threshold(v):.2f} K" for k, v in s_thr.items()))

    df = pd.DataFrame(rows)
    print(f"\nReference forecasts ({lead} h lead{', labels ' + tag if tag else ''}, thresholds chosen on training data)\n")
    print(f"{'Method':<21}{'Thresholds':<13}{'Split':<12}{'Station':<9}{'HSS':>8}{'PSS':>8}{'POD':>8}{'FAR':>8}{'fog':>7}")
    for _, r in df.iterrows():
        print(f"{r['method']:<21}{r['thresholds']:<13}{r['split']:<12}{r['station']:<9}{r['HSS']:>8.3f}{r['PSS']:>8.3f}"
              f"{r['POD']:>8.3f}{r['FAR']:>8.3f}{r['fog']:>7}")
    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out, index=False)
    pred_path = os.path.join(out_dir, "reference_predictions.csv")
    pd.concat([predictions[s] for s in SPLITS], ignore_index=True).to_csv(pred_path, index=False)
    thr_path = os.path.join(out_dir, "reference_thresholds.json")
    with open(thr_path, "w") as fh:
        json.dump({'lead_hours': lead, 'label_tag': tag, 'stations': stations, **thresholds}, fh, indent=2)
    print(f"\nSaved {args.out}, {pred_path} and {thr_path}")


if __name__ == "__main__":
    main()
