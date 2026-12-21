"""Day-block bootstrap intervals for the HSS of FogNet (seeds and seed ensemble) and the
reference forecasts in one lead folder, from saved predictions; nothing is retrained.
All samples of a calendar day form one block; days are resampled with replacement and every
forecast is scored on the same resampled days, so the differences between forecasts are paired.
Writes bootstrap_ci.csv (HSS, 2.5-97.5 % interval, fraction of resamples with difference <= 0)
plus ensemble_predictions.csv and ensemble_thresholds.json in the lead folder.
Usage: python bootstrap_ci.py --lead_dir runs/<run_folder>/lead_24h_w0 [--n_boot 2000]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

KEY = ['split', 'Station', 'Date']


def hss(c):
    """HSS from counts (..., 4) ordered as hits, misses, false alarms, correct rejections."""
    a, m, f, d = np.moveaxis(np.asarray(c, dtype=float), -1, 0)
    den = (a + m) * (m + d) + (a + f) * (f + d)
    return np.where(den > 0, 2 * (a * d - f * m) / np.where(den > 0, den, 1), np.nan)


THRESHOLDS = np.arange(0, 1, 0.001)


def hss_optimal_threshold(y, p_nonfog):
    """Threshold on P(non-fog) with the highest HSS, scanned as in cnn_evaluate.Optimal_Thr
    (0 to 0.999 in steps of 0.001, last of tied maxima)."""
    obs = (np.asarray(y) == 0)[:, None]
    pred = np.asarray(p_nonfog)[:, None] <= THRESHOLDS[None, :]
    a, b = (pred & obs).sum(0), (pred & ~obs).sum(0)
    c, d = (~pred & obs).sum(0), (~pred & ~obs).sum(0)
    h = 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d) + 1e-6)
    return float(THRESHOLDS[np.where(h == h.max())[0][-1]])


def load_seeds(lead_dir):
    """Return [(seed folder name, predictions, run_summary)] for the seed runs in a lead folder."""
    seeds = []
    for run in sorted(glob.glob(os.path.join(lead_dir, "seed_*"))):
        pred, summ = os.path.join(run, "predictions.csv"), os.path.join(run, "run_summary.json")
        if not (os.path.exists(pred) and os.path.exists(summ)):
            print(f"Skipping {run}: predictions.csv or run_summary.json missing")
            continue
        with open(summ) as fh:
            s = json.load(fh)
        seeds.append((os.path.basename(run), pd.read_csv(pred, dtype={'Station': str, 'Date': str}), s))
    return seeds


def ensemble_predictions(seeds, out_dir=None):
    """Seed ensemble: mean P(non-fog) per sample, with global and per-station thresholds
    chosen on its training samples. Files are written to out_dir unless it is None."""
    ens = seeds[0][1][KEY + ['InputDate', 'VIS_Cat']].copy()
    for name, df, _ in seeds:
        m = ens[KEY].merge(df[KEY + ['P_nonfog']], on=KEY, how='left', validate='one_to_one')
        ens[f"P_nonfog_{name}"] = m['P_nonfog'].to_numpy()
    ens['P_nonfog'] = ens[[f"P_nonfog_{name}" for name, _, _ in seeds]].mean(axis=1)
    ens['P_fog'] = 1 - ens['P_nonfog']
    tr = ens[ens.split == 'training']
    g_thr = hss_optimal_threshold(tr.VIS_Cat, tr.P_nonfog)
    s_thr = {st: (hss_optimal_threshold(g.VIS_Cat, g.P_nonfog) if (g.VIS_Cat == 0).any() else g_thr)
             for st, g in tr.groupby('Station')}
    if out_dir is not None:
        ens.to_csv(os.path.join(out_dir, "ensemble_predictions.csv"), index=False)
        with open(os.path.join(out_dir, "ensemble_thresholds.json"), "w") as fh:
            json.dump({'seeds': [name for name, _, _ in seeds], 'threshold': g_thr, 'station_thresholds': s_thr},
                      fh, indent=2)
    return ens, {'threshold': g_thr, 'station_thresholds': s_thr}


def day_counts(day, n_days, obs_fog, pred_fog):
    """Contingency counts per day, shape (n_days, 4)."""
    cells = [obs_fog & pred_fog, obs_fog & ~pred_fog, ~obs_fog & pred_fog, ~obs_fog & ~pred_fog]
    return np.stack([np.bincount(day, weights=c.astype(float), minlength=n_days) for c in cells], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lead_dir", required=True)
    parser.add_argument("--splits", default="validation,testing")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seeds = load_seeds(args.lead_dir)
    if not seeds:
        raise SystemExit(f"No FogNet predictions in {args.lead_dir}/seed_*")
    ref_path = os.path.join(args.lead_dir, "reference_predictions.csv")
    ref, ref_thr = None, {}
    if os.path.exists(ref_path):
        ref = pd.read_csv(ref_path, dtype={'Station': str, 'Date': str})
        with open(os.path.join(args.lead_dir, "reference_thresholds.json")) as fh:
            ref_thr = json.load(fh)
    else:
        print(f"No {ref_path}: FogNet intervals only")
    ens = ens_thr = None
    if len(seeds) > 1:
        ens, ens_thr = ensemble_predictions(seeds, args.lead_dir)
        print(f"FogNet ensemble of {len(seeds)} seeds: threshold {ens_thr['threshold']:.3f} (training data), per station "
              + ", ".join(f"{k} {v:.3f}" for k, v in ens_thr['station_thresholds'].items()))

    rng = np.random.default_rng(args.seed)
    rows = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        base = seeds[0][1][seeds[0][1].split == split][KEY + ['VIS_Cat']].reset_index(drop=True)
        if base.empty:
            continue
        station = base['Station'].to_numpy()
        obs_fog = base['VIS_Cat'].to_numpy() == 0

        def aligned(df, col):
            """Column of df in the row order of base, matched on split, station and label time."""
            m = base[KEY].merge(df[df.split == split][KEY + [col]], on=KEY, how='left', validate='one_to_one')
            return m[col].to_numpy(dtype=float)

        def decide(p_nonfog, thr_global, thr_station):
            """Fog forecast (P(non-fog) <= threshold) with the global and per-station thresholds."""
            per_st = np.array([thr_station.get(st, thr_global) for st in station], dtype=float)
            return {'global': p_nonfog <= thr_global, 'per_station': p_nonfog <= per_st}

        fognet = [decide(aligned(df, 'P_nonfog'), s['threshold'], s.get('station_thresholds', {})) for _, df, s in seeds]
        fn_ens = None if ens is None else decide(aligned(ens, 'P_nonfog'), ens_thr['threshold'], ens_thr['station_thresholds'])
        lr = pers = None
        if ref is not None and 'LR_P_nonfog' in ref:
            t = ref_thr['Logistic regression']
            lr = decide(aligned(ref, 'LR_P_nonfog'), t['global'], t['per_station'])
        dpd = None
        if ref is not None and 'DPD_P_nonfog' in ref:
            t = ref_thr['Dew-point rule']
            dpd = decide(aligned(ref, 'DPD_P_nonfog'), t['global'], t['per_station'])
        # Persistence and its differences use only samples with an observation at the input time
        pers_avail = np.zeros(len(base), bool)
        if ref is not None and 'Persistence_P_nonfog' in ref:
            p = aligned(ref, 'Persistence_P_nonfog')
            pers_avail = ~np.isnan(p)
            pers = p == 0

        for st_name in ['all'] + sorted(set(station)):
            in_st = np.ones(len(base), bool) if st_name == 'all' else station == st_name
            days = pd.to_datetime(base["Date"][in_st], format="%Y%m%d%H").dt.normalize()
            day_codes, day_index = np.unique(days.to_numpy(), return_inverse=True)
            n_days = len(day_codes)
            # W[b, d]: number of times day d is drawn in resample b
            idx = rng.integers(0, n_days, size=(args.n_boot, n_days))
            W = np.zeros((args.n_boot, n_days))
            np.add.at(W, (np.repeat(np.arange(args.n_boot), n_days), idx.ravel()), 1.0)

            def scores(pred, mask=None):
                """HSS on all samples and HSS per resample for a yes/no forecast over base."""
                sel = in_st if mask is None else in_st & mask
                keep = sel[in_st]
                c = day_counts(day_index[keep], n_days, obs_fog[sel], pred[sel])
                return float(hss(c.sum(0))), hss(W @ c)

            def add(mode, quantity, point, boot, mask=None, diff=False):
                sel = in_st if mask is None else in_st & mask
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                rows.append({'split': split, 'station': st_name, 'thresholds': mode, 'quantity': quantity,
                             'HSS': point, 'ci_low': lo, 'ci_high': hi,
                             'p_not_better': float(np.mean(boot[~np.isnan(boot)] <= 0)) if diff else np.nan,
                             'samples': int(sel.sum()), 'fog': int(obs_fog[sel].sum()), 'days': n_days,
                             'seeds': len(seeds)})

            for mode in ['global', 'per_station']:
                # FogNet: mean over seeds of the point HSS and of the resampled HSS
                fn = [scores(d[mode]) for d in fognet]
                fn_point, fn_boot = np.mean([f[0] for f in fn]), np.nanmean([f[1] for f in fn], axis=0)
                add(mode, 'FogNet', fn_point, fn_boot)
                if lr is not None:
                    lr_point, lr_boot = scores(lr[mode])
                    add(mode, 'Logistic regression', lr_point, lr_boot)
                    add(mode, 'FogNet - Logistic regression', fn_point - lr_point, fn_boot - lr_boot, diff=True)
                if pers is not None and pers_avail[in_st].any():
                    fp = [scores(d[mode], pers_avail) for d in fognet]
                    fp_point, fp_boot = np.mean([f[0] for f in fp]), np.nanmean([f[1] for f in fp], axis=0)
                    p_point, p_boot = scores(pers, pers_avail)
                    if mode == 'global':
                        add('fixed', 'Persistence', p_point, p_boot, pers_avail)
                    add(mode, 'FogNet - Persistence', fp_point - p_point, fp_boot - p_boot, pers_avail, diff=True)
                if fn_ens is not None:
                    e_point, e_boot = scores(fn_ens[mode])
                    add(mode, 'FogNet ensemble', e_point, e_boot)
                    if lr is not None:
                        add(mode, 'FogNet ensemble - Logistic regression', e_point - lr_point, e_boot - lr_boot, diff=True)
                    if pers is not None and pers_avail[in_st].any():
                        ep_point, ep_boot = scores(fn_ens[mode], pers_avail)
                        add(mode, 'FogNet ensemble - Persistence', ep_point - p_point, ep_boot - p_boot, pers_avail, diff=True)
                if dpd is not None:
                    d_point, d_boot = scores(dpd[mode])
                    add(mode, 'Dew-point rule', d_point, d_boot)
                    add(mode, 'FogNet - Dew-point rule', fn_point - d_point, fn_boot - d_boot, diff=True)
                    if fn_ens is not None:
                        add(mode, 'FogNet ensemble - Dew-point rule', e_point - d_point, e_boot - d_boot, diff=True)

    df = pd.DataFrame(rows)
    out = os.path.join(args.lead_dir, "bootstrap_ci.csv")
    df.to_csv(out, index=False)
    print(f"\nDay-block bootstrap ({args.n_boot} resamples, {len(seeds)} FogNet seeds): HSS [2.5 %, 97.5 %]\n")
    for r in df[df.station == 'all'].itertuples():
        extra = f"   P(diff <= 0) = {r.p_not_better:.3f}" if r.p_not_better == r.p_not_better else ""
        print(f"  {r.split:<11}{r.thresholds:<12}{r.quantity:<40}{r.HSS:>7.3f}  [{r.ci_low:.3f}, {r.ci_high:.3f}]{extra}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
