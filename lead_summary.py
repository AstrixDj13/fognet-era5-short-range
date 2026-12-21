"""Collect the results of a lead-time sweep into one table and HSS-versus-lead figures.
Reads every lead_<L>h_w<W>/ folder of the run (W = 0: fog at the label time, W = 3: fog within
+/-3 h; folders without _w<W> count as W = 0): seed summaries, reference_baselines.csv and
bootstrap_ci.csv. Scores are given with global and per-station thresholds.
Writes lead_summary.csv, hss_vs_lead_w<W>.png and hss_vs_lead_windows.png in the run folder.
Usage: python lead_summary.py --sweep_dir runs/<run_folder>
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({'font.size': 9})

SCORES = ['HSS', 'PSS', 'POD', 'FAR']
METHODS = ['FogNet', 'FogNet ensemble', 'Logistic regression', 'Dew-point rule', 'Persistence', 'Climatology']
DIFFS = ['FogNet - Logistic regression', 'FogNet - Persistence', 'FogNet - Dew-point rule',
         'FogNet ensemble - Logistic regression', 'FogNet ensemble - Persistence', 'FogNet ensemble - Dew-point rule']
MODES = ['global', 'per_station']


def collect(sweep_dir):
    """One row per score: FogNet seed summaries, reference forecasts and bootstrap intervals."""
    rows = []
    for lead_dir in sorted(glob.glob(os.path.join(sweep_dir, "lead_*h*"))):
        m = re.search(r"lead_(\d+)h(?:_w(\d+(?:\.\d+)?))?$", os.path.normpath(lead_dir))
        if not m or not os.path.isdir(lead_dir):
            continue
        lead, window = int(m.group(1)), float(m.group(2) or 0)
        common = {'window': window, 'lead': lead}

        stations = os.path.join(lead_dir, "seed_summary_stations.csv")
        per_run = os.path.join(lead_dir, "seed_summary_per_run.csv")
        st = pd.read_csv(stations) if os.path.exists(stations) else None
        if st is not None and 'thresholds' in st:
            for r in st.to_dict('records'):
                rows.append({**common, 'method': 'FogNet', 'thresholds': r['thresholds'], 'split': r['split'],
                             'station': r['station'], 'runs': r.get('runs'),
                             **{f"{s}_mean": r[f"{s}_mean"] for s in SCORES}, **{f"{s}_std": r[f"{s}_std"] for s in SCORES}})
        elif os.path.exists(per_run):                    # summaries without per-station thresholds
            for split, g in pd.read_csv(per_run).groupby('split'):
                rows.append({**common, 'method': 'FogNet', 'thresholds': 'global', 'split': split, 'station': 'all',
                             'runs': len(g), **{f"{s}_mean": g[s].mean() for s in SCORES},
                             **{f"{s}_std": g[s].std() for s in SCORES}})

        ref = os.path.join(lead_dir, "reference_baselines.csv")
        if os.path.exists(ref):
            d = pd.read_csv(ref)
            if 'thresholds' not in d:
                d['thresholds'] = 'global'
            for r in d.to_dict('records'):
                rows.append({**common, 'method': r['method'], 'thresholds': r['thresholds'], 'split': r['split'],
                             'station': r['station'], **{f"{s}_mean": r[s] for s in SCORES}})

        ci = os.path.join(lead_dir, "bootstrap_ci.csv")
        if os.path.exists(ci):
            for r in pd.read_csv(ci).to_dict('records'):
                rows.append({**common, 'method': r['quantity'], 'thresholds': r['thresholds'], 'split': r['split'],
                             'station': r['station'], 'HSS_mean': r['HSS'], 'HSS_ci_low': r['ci_low'],
                             'HSS_ci_high': r['ci_high'], 'p_not_better': r['p_not_better'], 'source': 'bootstrap'})
    return pd.DataFrame(rows)


def lookup(df, method, mode, split, lead, window, station='all', source=None):
    """Score row for one table cell; persistence (thresholds 'fixed') serves both threshold rules."""
    modes = [mode, 'fixed']
    sel = df[(df.method == method) & df.thresholds.isin(modes) & (df.split == split) & (df.lead == lead)
             & (df.window == window) & (df.station == station)]
    boot = sel[sel.source == 'bootstrap']
    if source:
        sel = boot
    else:
        sel = sel[sel.source != 'bootstrap']
        if sel.empty:              # the seed ensemble is scored only by bootstrap_ci.py
            sel = boot
    return None if sel.empty else sel.iloc[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep_dir", required=True)
    args = parser.parse_args()

    df = collect(args.sweep_dir)
    if df.empty:
        raise SystemExit(f"No lead_*h results found in {args.sweep_dir}")
    if 'source' not in df:
        df['source'] = None
    df = df.sort_values(['window', 'thresholds', 'station', 'split', 'method', 'lead'])
    out_csv = os.path.join(args.sweep_dir, "lead_summary.csv")
    df.to_csv(out_csv, index=False)

    windows = sorted(df['window'].unique())
    leads = sorted(df['lead'].unique())
    for w in windows:
        label = "fog at the label time" if w == 0 else f"fog within +/-{w:g} h"
        for mode in MODES:
            if df[(df.window == w) & (df.thresholds == mode)].empty:
                continue
            print(f"\nHSS by lead time, labels: {label}, thresholds: {mode} "
                  f"(pooled over stations; FogNet mean +/- std over seeds; [95 % bootstrap interval])")
            for split in ['validation', 'testing']:
                print(f"{split.capitalize()}:")
                print(f"  {'Method':<21}" + "".join(f"{f'{l} h':>30}" for l in leads))
                for m in METHODS:
                    cells = []
                    for l in leads:
                        r = lookup(df, m, mode, split, l, w)
                        if r is None:
                            cells.append("-")
                            continue
                        sd = r.get('HSS_std', float('nan'))
                        cell = f"{r.HSS_mean:.3f}" + (f" +/- {sd:.3f}" if m == 'FogNet' and sd == sd else "")
                        ci = lookup(df, m, mode, split, l, w, source=True)
                        if ci is not None:
                            cell += f" [{ci.HSS_ci_low:.2f},{ci.HSS_ci_high:.2f}]"
                        cells.append(cell)
                    print(f"  {m:<21}" + "".join(f"{c:>30}" for c in cells))
                for diff in DIFFS:
                    cells = []
                    for l in leads:
                        ci = lookup(df, diff, mode, split, l, w, source=True)
                        cells.append("-" if ci is None else
                                     f"{ci.HSS_mean:+.3f} [{ci.HSS_ci_low:+.2f},{ci.HSS_ci_high:+.2f}]")
                    if any(c != "-" for c in cells):
                        name = (diff.replace('Logistic regression', 'LR').replace('Persistence', 'Pers.')
                                .replace('Dew-point rule', 'DPD').replace('FogNet ensemble', 'FogNet ens.'))
                        print(f"  {name:<21}" + "".join(f"{c:>30}" for c in cells))

    # One figure per label window: HSS against lead time, both threshold rules
    style = {'FogNet': ('#2a6fb0', 'o'), 'FogNet ensemble': ('#123a6b', 'D'), 'Logistic regression': ('#e08a2c', 's'),
             'Dew-point rule': ('#8e44ad', 'v'), 'Persistence': ('#3c9a5f', '^')}
    outputs = [out_csv]
    for w in windows:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
        for ax, split, title in [(axes[0], 'validation', 'Validation'), (axes[1], 'testing', 'Test')]:
            for m, (c, mk) in style.items():
                for mode, ls, alpha in [('global', '-', 1.0), ('per_station', '--', 0.6)]:
                    if m in ('Persistence', 'FogNet ensemble', 'Dew-point rule') and mode == 'per_station':
                        continue
                    pts = [(l, lookup(df, m, mode, split, l, w)) for l in leads]
                    pts = [(l, r) for l, r in pts if r is not None]
                    if not pts:
                        continue
                    x = [l for l, _ in pts]
                    y = [r.HSS_mean for _, r in pts]
                    name = m if m in ('Persistence', 'FogNet ensemble', 'Dew-point rule') else f"{m} ({'one threshold' if mode == 'global' else 'per-station thr.'})"
                    if m == 'FogNet':
                        yerr = [r.get('HSS_std', 0) if r.get('HSS_std', 0) == r.get('HSS_std', 0) else 0 for _, r in pts]
                        ax.errorbar(x, y, yerr=yerr, color=c, marker=mk, ls=ls, alpha=alpha, capsize=3, label=name)
                    else:
                        ax.plot(x, y, color=c, marker=mk, ls=':' if m == 'Persistence' else ls, alpha=alpha, label=name)
            ax.axhline(0, color='k', lw=0.8)
            ax.set_xticks(leads)
            ax.set_xlabel("Lead time (h)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Heidke skill score")
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=8)
        fig.suptitle("Fog at the label time" if w == 0 else f"Fog within +/-{w:g} h of the label time", fontsize=10)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        out_png = os.path.join(args.sweep_dir, f"hss_vs_lead_w{w:g}.png")
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        outputs.append(out_png)

    # Label windows side by side (global threshold)
    if len(windows) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
        for ax, split, title in [(axes[0], 'validation', 'Validation'), (axes[1], 'testing', 'Test')]:
            for w, ls in zip(windows, ['-', '--', '-.', ':']):
                for m in ['FogNet', 'Logistic regression']:
                    pts = [(l, lookup(df, m, 'global', split, l, w)) for l in leads]
                    pts = [(l, r) for l, r in pts if r is not None]
                    if pts:
                        ax.plot([l for l, _ in pts], [r.HSS_mean for _, r in pts], color=style[m][0], marker=style[m][1],
                                ls=ls, label=f"{m}, {'exact time' if w == 0 else f'+/-{w:g} h'}")
            ax.axhline(0, color='k', lw=0.8)
            ax.set_xticks(leads)
            ax.set_xlabel("Lead time (h)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Heidke skill score")
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        out_png = os.path.join(args.sweep_dir, "hss_vs_lead_windows.png")
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        outputs.append(out_png)
    print(f"\nSaved {', '.join(outputs)}")


if __name__ == "__main__":
    main()
