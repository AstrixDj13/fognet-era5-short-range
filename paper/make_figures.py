"""Figures of the paper: HSS against lead time, performance diagram and input domains.

--run_dir   main run: run_pipeline.sh with LEADS="0 6 12 24" FOG_WINDOWS="0 3". Uses its
            lead_summary.csv and, per lead_<L>h_w0/, ensemble_predictions.csv,
            ensemble_thresholds.json and reference_baselines.csv. The climatology panels take
            the labels from lead_0h_w0/ensemble_predictions.csv.
--lead3_dir 3 h run: run_pipeline.sh with LEADS=3 FOG_WINDOWS=0 SEEDS="1 2 3" (persistence
            needs the 0 h exact-time labels prepared by the main run). Uses
            lead_3h_w0/seed_summary_per_run.csv and lead_3h_w0/bootstrap_ci.csv.
Figures are written to figures/ next to this script (PDF and PNG). Requires cartopy.
Usage: python paper/make_figures.py --run_dir runs/<main_run> --lead3_dir runs/<lead3_run>
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run_dir", required=True, help="main run folder (leads 0, 6, 12, 24 h, windows 0 and 3 h)")
parser.add_argument("--lead3_dir", required=True, help="3 h lead run folder (exact-time labels)")
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = args.run_dir
LEADS = [0, 6, 12, 24]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

ls = pd.read_csv(os.path.join(RUN, "lead_summary.csv"))
# 3 h lead, exact-time labels: seeds 1-3, for an ensemble of the same size as in the main run
LEAD3 = args.lead3_dir
B3 = pd.read_csv(os.path.join(LEAD3, "lead_3h_w0", "bootstrap_ci.csv"))


def row(method, L, w, boot):
    """Pooled test-year row of lead_summary.csv; boot selects the bootstrap rows."""
    d = ls[(ls.method == method) & (ls.lead == L) & (ls.window == w) & (ls.split == "testing") & (ls.station == "all")
           & ls.thresholds.isin(["global", "fixed"])]
    d = d[d.source == "bootstrap"] if boot else d[d.source != "bootstrap"]
    return d.iloc[0] if len(d) else None


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
for ax, w, title in [(axes[0], 0, "(a) Fog at the label time"), (axes[1], 3, "(b) Fog within ±3 h of the label time")]:
    ens = [row("FogNet ensemble", L, w, True) for L in LEADS]
    ax.fill_between(LEADS, [r.HSS_ci_low for r in ens], [r.HSS_ci_high for r in ens], color="#123a6b", alpha=0.15, lw=0)
    ax.plot(LEADS, [r.HSS_mean for r in ens], color="#123a6b", marker="D", ms=4, lw=1.6, label="FogNet ensemble (95% interval)")
    single = [row("FogNet", L, w, False) for L in LEADS]
    ax.errorbar(LEADS, [r.HSS_mean for r in single], yerr=[r.HSS_std for r in single], color="#2a6fb0", marker="o", ms=3,
                lw=1, capsize=2, alpha=0.8, label="FogNet single model (mean ± sd)")
    ax.plot(LEADS, [row("Logistic regression", L, w, False).HSS_mean for L in LEADS], color="#e08a2c", marker="s", ms=3,
            ls="--", lw=1.1, label="Logistic regression (station point)")
    ax.plot(LEADS, [row("Dew-point rule", L, w, False).HSS_mean for L in LEADS], color="#8e44ad", marker="v", ms=3.5,
            ls="-.", lw=1.1, label="Dew-point rule (station point)")
    ax.plot(LEADS[1:], [row("Persistence", L, w, False).HSS_mean for L in LEADS[1:]], color="#3c9a5f", marker="^", ms=3.5,
            ls=":", lw=1.3, label="Persistence")
    if w == 0:
        # 3 h: labels at 03/09/15/21 UTC, a different sample set, so open markers not joined to the lines
        for q, col, mk, ms in [("FogNet ensemble", "#123a6b", "D", 4.5), ("Logistic regression", "#e08a2c", "s", 3.5),
                               ("Dew-point rule", "#8e44ad", "v", 4), ("Persistence", "#3c9a5f", "^", 4)]:
            b3 = B3[(B3.quantity == q) & (B3.split == "testing") & (B3.station == "all")
                    & B3.thresholds.isin(["global", "fixed"])].iloc[0]
            ax.plot([3], [b3.HSS], marker=mk, ms=ms, mfc="white", mec=col, mew=1.1, ls="")
        p3 = pd.read_csv(os.path.join(LEAD3, "lead_3h_w0", "seed_summary_per_run.csv"))
        p3 = p3[(p3.split == "testing") & p3.run.isin(["seed_1", "seed_2", "seed_3"])].HSS
        ax.errorbar([3], [p3.mean()], yerr=[p3.std()], color="#2a6fb0", marker="o", ms=3, mfc="white", capsize=2, lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(LEADS + [3] if w == 0 else LEADS); ax.set_xlabel("Lead time (h)"); ax.set_title(title, fontsize=8.5); ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("Heidke skill score (test 2022)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center right", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 0.74, 1))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"hss_vs_lead.{ext}"), dpi=300)
print("saved figures/hss_vs_lead.pdf/.png")

import numpy as np

# Performance diagram: detection and success ratio on the test year (fog at the label time)
import json

PD_LEADS = [0, 6, 12, 24]
REFS = [("Logistic regression", "Logistic regression", "#e08a2c", "s"), ("Dew-point rule", "Dew-point rule", "#8e44ad", "v"),
        ("Persistence", "Persistence", "#3c9a5f", "^")]
pts = {"FogNet ensemble": []}
for L in PD_LEADS:
    e = pd.read_csv(os.path.join(RUN, f"lead_{L}h_w0", "ensemble_predictions.csv"))
    thr = json.load(open(os.path.join(RUN, f"lead_{L}h_w0", "ensemble_thresholds.json")))["threshold"]
    e = e[e.split == "testing"]
    obs, pred = e.VIS_Cat == 0, e.P_nonfog < thr
    hit, miss, fa = (pred & obs).sum(), (~pred & obs).sum(), (pred & ~obs).sum()
    cr = len(e) - hit - miss - fa
    n = len(e); exp = ((hit + miss) * (hit + fa) + (cr + miss) * (cr + fa)) / n
    hss_check = (hit + cr - exp) / (n - exp)
    # the recomputed HSS must match the bootstrap table
    assert abs(hss_check - row("FogNet ensemble", L, 0, True).HSS_mean) < 1e-6, (L, hss_check)
    pts["FogNet ensemble"].append((L, hit / (hit + miss), hit / (hit + fa)))
    r = pd.read_csv(os.path.join(RUN, f"lead_{L}h_w0", "reference_baselines.csv"))
    for q, _, _, _ in REFS:
        d = r[(r.method == q) & (r.split == "testing") & (r.station == "all") & r.thresholds.isin(["global", "fixed"])]
        if len(d):
            d = d.iloc[0]
            pts.setdefault(q, []).append((L, d.Hit / (d.Hit + d.Miss), d.Hit / (d.Hit + d.FA)))

fig, ax = plt.subplots(figsize=(3.45, 2.3))
sr, pod = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
csi = 1 / (1 / sr + 1 / pod - 1)
cs = ax.contour(sr, pod, csi, levels=[0.1, 0.2, 0.3, 0.4, 0.5], colors="#bbbbbb", linewidths=0.5)
ax.clabel(cs, fmt="CSI %.1f", fontsize=5, inline=True)
for b in [0.5, 1, 2, 4]:
    x = np.linspace(0, 1, 50)
    ax.plot(x, b * x, color="#dddddd", lw=0.5, ls="--")
    xe, ye = (0.63 / b, 0.63) if b >= 1 else (0.63, 0.63 * b)
    ax.text(xe, ye, f"bias {b:g}", fontsize=5, color="#999999", ha="right", va="top")
for q, lab_, col, mk in [("FogNet ensemble", "FogNet ensemble", "#123a6b", "D")] + REFS:
    p = pts[q]
    ax.plot([v[2] for v in p], [v[1] for v in p], color=col, lw=0.8, alpha=0.6)
    ax.plot([v[2] for v in p], [v[1] for v in p], color=col, marker=mk, ms=4 if q == "FogNet ensemble" else 3.4,
            ls="", label=lab_)
    for L, po, s in p:
        ax.annotate(f"{L}", (s, po), xytext=(3, 2), textcoords="offset points", fontsize=5.5, color=col)
ax.set_xlim(0, 0.65); ax.set_ylim(0, 0.65)
ax.set_xlabel("Success ratio (1 $-$ false-alarm ratio)", fontsize=7); ax.set_ylabel("Probability of detection", fontsize=7)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6, frameon=True, framealpha=0.9, loc="lower right")
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"performance.{ext}"), dpi=300)
print("saved figures/performance.pdf/.png")
for q, p in pts.items():
    print(q, [(L, round(a, 3), round(b, 3)) for L, a, b in p])


# Input patches of the two airports and their fog climatology
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.gridspec import GridSpec

SPAN_LAT, SPAN_LON, NPIX = 3.4, 5.6, 32      # patch span (deg) and size, as in prepare_base_case_data.py
AIRPORTS = [("EICK", "Cork", 51.8413, -8.4911, "#c0392b", "o"), ("EIKN", "Knock", 53.9103, -8.8185, "#123a6b", "s")]
PC = ccrs.PlateCarree()
fig = plt.figure(figsize=(3.45, 2.55))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1], hspace=0.62, wspace=0.32,
              left=0.085, right=0.985, top=0.93, bottom=0.09)
ax = fig.add_subplot(gs[:, 0], projection=ccrs.LambertConformal(central_longitude=-8.5, central_latitude=53))
ax.set_extent([-11.9, -5.4, 49.95, 55.8], crs=PC)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#efefe8", zorder=0)
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e3eef7", zorder=0)
ax.coastlines("50m", lw=0.4, color="#555555")
for st, name, la, lo, col, mk in AIRPORTS:
    g_lo, g_la = np.meshgrid(np.linspace(lo - SPAN_LON / 2, lo + SPAN_LON / 2, NPIX),
                             np.linspace(la + SPAN_LAT / 2, la - SPAN_LAT / 2, NPIX))
    ax.scatter(g_lo, g_la, s=0.25, color=col, alpha=0.6, lw=0, transform=PC, zorder=3)
    w, e, s, n = lo - SPAN_LON / 2, lo + SPAN_LON / 2, la - SPAN_LAT / 2, la + SPAN_LAT / 2
    t = np.linspace(0, 1, 50)
    bx = np.concatenate([w + (e - w) * t, np.full(50, e), e - (e - w) * t, np.full(50, w)])
    by = np.concatenate([np.full(50, s), s + (n - s) * t, np.full(50, n), n - (n - s) * t])
    ax.plot(bx, by, color=col, lw=0.9, transform=PC, zorder=4)
    ax.plot(lo, la, marker=mk, ms=4, mfc=col, mec="white", mew=0.6, transform=PC, zorder=5)
    ax.text(lo + 0.25, la + 0.12, name, fontsize=6, color=col, fontweight="bold", transform=PC, zorder=6)
gl = ax.gridlines(draw_labels=True, lw=0.3, color="gray", alpha=0.6, ls="--", x_inline=False, y_inline=False,
                  xlocs=[-12, -10, -8, -6], ylocs=[50, 52, 54, 56])
gl.top_labels = gl.right_labels = False
gl.xlabel_style = gl.ylabel_style = {"size": 5.5}
gl.rotate_labels = False
ax.set_title("(a) Input patches", fontsize=7)

lab = pd.read_csv(os.path.join(RUN, "lead_0h_w0", "ensemble_predictions.csv"))
lab["fog"] = lab.VIS_Cat == 0
_d = lab.Date.astype(str)
lab["month"], lab["hour"] = _d.str[4:6].astype(int), _d.str[8:10].astype(int)
axm, axh = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
for st, name, la, lo, col, mk in AIRPORTS:
    m = lab[lab.Station == st].groupby("month").fog.mean() * 100
    axm.plot(m.index, m.values, color=col, marker=mk, ms=2, lw=0.9, label=name)
    h = lab[lab.Station == st].groupby("hour").agg(n=("fog", "size"), r=("fog", "mean"))
    h = h[h.n >= 100]                       # Knock has almost no 00 UTC reports (closed at night)
    axh.bar(h.index + (-0.9 if st == "EICK" else 0.9), h.r * 100, width=1.8, color=col, alpha=0.85)
axm.set_xticks(range(1, 13)); axm.set_xticklabels("JFMAMJJASOND")
axm.set_title("(b) Fog frequency, month (%)", fontsize=6)
axm.legend(fontsize=5.5, frameon=False, loc="upper center", ncol=2, handlelength=1.2, borderaxespad=0.1)
axm.set_ylim(0, 15)
axh.set_xticks([0, 6, 12, 18]); axh.set_xticklabels(["00", "06", "12", "18 UTC"])
axh.set_title("(c) Fog frequency, hour (%)", fontsize=6)
for a in (axm, axh):
    a.grid(alpha=0.3, lw=0.4); a.tick_params(labelsize=5.5, pad=1.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"domain.{ext}"), dpi=300)
print("saved figures/domain.pdf/.png")
