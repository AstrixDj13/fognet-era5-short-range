"""Paired comparison of two lead-time sweeps (a FogNet variant against the benchmark) on the
same samples, from saved predictions. For each lead folder and the seeds present in both runs,
scores the mean of the single-seed models and the seed ensemble, and gives the HSS difference
variant - benchmark with a 95 % day-block bootstrap interval (same resampled days for both runs).
Writes comparison_vs_<benchmark folder>.csv in the variant run folder.
Usage: python compare_runs.py --benchmark runs/<benchmark_run> --variant runs/<variant_run> [--n_boot 2000]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from bootstrap_ci import KEY, day_counts, ensemble_predictions, hss, load_seeds


def decisions(df, base, split, thr_global, thr_station):
    """Fog forecast (P(non-fog) <= threshold) in the row order of base, with global and per-station thresholds."""
    m = base[KEY].merge(df[df.split == split][KEY + ['P_nonfog']], on=KEY, how='left', validate='one_to_one')
    if m['P_nonfog'].isna().any():
        raise SystemExit(f"{split}: the two runs do not have the same samples")
    p = m['P_nonfog'].to_numpy(dtype=float)
    per_st = np.array([thr_station.get(st, thr_global) for st in base['Station']], dtype=float)
    return {'global': p <= thr_global, 'per_station': p <= per_st}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--splits", default="validation,testing")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    for lead_dir in sorted(glob.glob(os.path.join(args.variant, "lead_*h_w*"))):
        name = os.path.basename(lead_dir)
        bench_dir = os.path.join(args.benchmark, name)
        if not os.path.isdir(bench_dir):
            print(f"{name}: not in the benchmark, skipped")
            continue
        runs = {'benchmark': {n: (df, s) for n, df, s in load_seeds(bench_dir)},
                'variant': {n: (df, s) for n, df, s in load_seeds(lead_dir)}}
        # Only seeds present in both runs, so that the ensembles have the same size
        common = sorted(set(runs['benchmark']) & set(runs['variant']))
        if not common:
            print(f"{name}: no common seeds, skipped")
            continue
        lead, window = name.split('_')[1], name.split('_')[2]
        models = {}
        for which, seeds in runs.items():
            chosen = [(n, seeds[n][0], seeds[n][1]) for n in common]
            ens, thr = ensemble_predictions(chosen) if len(chosen) > 1 else (None, None)
            models[which] = (chosen, ens, thr)

        for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
            first = runs['benchmark'][common[0]][0]
            base = first[first.split == split][KEY + ['VIS_Cat']].reset_index(drop=True)
            obs_fog = base['VIS_Cat'].to_numpy() == 0
            days = pd.to_datetime(base['Date'], format="%Y%m%d%H").dt.normalize()
            day_codes, day_index = np.unique(days.to_numpy(), return_inverse=True)
            n_days = len(day_codes)
            # W[b, d]: number of times day d is drawn in resample b
            idx = rng.integers(0, n_days, size=(args.n_boot, n_days))
            W = np.zeros((args.n_boot, n_days))
            np.add.at(W, (np.repeat(np.arange(args.n_boot), n_days), idx.ravel()), 1.0)

            def score(pred):
                c = day_counts(day_index, n_days, obs_fog, pred)
                return float(hss(c.sum(0))), hss(W @ c)

            for mode in ['global', 'per_station']:
                result = {}
                for which, (chosen, ens, thr) in models.items():
                    singles = [score(decisions(df, base, split, s['threshold'], s.get('station_thresholds', {}))[mode])
                               for _, df, s in chosen]
                    result[(which, 'mean of seeds')] = (np.mean([x[0] for x in singles]),
                                                        np.nanmean([x[1] for x in singles], axis=0))
                    if ens is not None:
                        result[(which, 'ensemble')] = score(decisions(ens, base, split, thr['threshold'],
                                                                      thr['station_thresholds'])[mode])
                for quantity in ['mean of seeds', 'ensemble']:
                    if ('variant', quantity) not in result:
                        continue
                    (b_pt, b_bt), (v_pt, v_bt) = result[('benchmark', quantity)], result[('variant', quantity)]
                    diff = v_bt - b_bt
                    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                    rows.append({'lead': int(lead[:-1]), 'window': window, 'split': split, 'thresholds': mode,
                                 'quantity': quantity, 'seeds': len(common), 'benchmark_HSS': b_pt, 'variant_HSS': v_pt,
                                 'difference': v_pt - b_pt, 'ci_low': lo, 'ci_high': hi,
                                 'p_not_better': float(np.mean(diff[~np.isnan(diff)] <= 0)),
                                 'samples': len(base), 'fog': int(obs_fog.sum())})

    if not rows:
        raise SystemExit("Nothing to compare")
    df = pd.DataFrame(rows).sort_values(['window', 'thresholds', 'split', 'quantity', 'lead'])
    out = os.path.join(args.variant, f"comparison_vs_{os.path.basename(os.path.normpath(args.benchmark))}.csv")
    df.to_csv(out, index=False)
    print(f"\nVariant {args.variant} minus benchmark {args.benchmark} (HSS, pooled; 95% paired day-block interval)\n")
    for (w, mode), g in df.groupby(['window', 'thresholds'], sort=False):
        print(f"Labels {w}, thresholds {mode}:")
        for r in g.itertuples():
            print(f"  {r.split:<11}{r.quantity:<15}{r.lead:>3} h   {r.benchmark_HSS:.3f} -> {r.variant_HSS:.3f}   "
                  f"{r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]   P(not better) {r.p_not_better:.3f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
