#!/usr/bin/env python3
"""
make_r2_figures.py -- round-2 revision: Fig. 8 and Tables VII and VIII of the revised manuscript (Sections 7.9, 7.10).
Run from the repository root:   python3 r2/make_r2_figures.py      (read-only; writes figures/ and tables/)

Inputs:  results/r2/_<label>.json        (r2/r2_eval.py: the RCU rule and the unseen-traffic evaluations)
         results/stage4b/_<label>.json   (per-vehicle re-evaluations of the archived configurations)
Every value is taken from the common window (intervals >= 40), so archived values differ slightly from
those of Sections 7.2-7.8 (results/_ci_summary_v2.json; Section 6.7 of the manuscript gives the differences).
Outputs: figures/fig7E_rcu.{pdf,png}     Fig. 8: safety against M1 delivery, (a) N = 10, M = 5; (b) N = 10, M = 7
         tables/T_rcu.tex                Table VII: the RCU rule against the archived configurations, and its imperfections
         tables/T_unseen.tex             Table VIII: the archived policies (and the RCU rule) on unseen traffic, N = 10
         figures/captions_r2.md          caption of Fig. 8
Captions are those of the manuscript. Rows not tabulated (1- and 5-interval staleness and 0.1 loss on the
archived traffic, 5-interval staleness under random arrivals, M = 7 under random arrivals, and N = 4 on unseen
traffic) are in results/r2/REPORT.txt.
Style: as make_figures.py (Okabe-Ito colours, a distinct marker per scheme, 95% t-intervals over seeds,
intervals clipped at 1 marked *, the 0.95 line on safety axes only).
"""
import json, math, pathlib, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REQ = 0.95
W2 = 190 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 300})
STYLE = {"SB-SPS": ("#D55E00", "s"), "Mode 0c": ("#0072B2", "o"),
         "Partition": ("#CC79A7", "X"), "RCU rule": ("#000000", "h")}
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
MISSING = []

# ------------------------------------------------------------------------------------------- data access
def _load(label):
    for d in (pathlib.Path("results/r2"), pathlib.Path("results/stage4b")):
        f = d / f"_{label}.json"
        if f.exists():
            return json.loads(f.read_text())
    MISSING.append(label)
    return None

def group(labels, part=None):
    """Common-window records of one configuration over its seeds (part: an outage_split key)."""
    recs = [r for r in (_load(l) for l in labels) if r is not None]
    return [r["outage_split"][part] if part else r["common_window_40"] for r in recs]

def iv(recs, key):
    """Mean and two-sided 95% t-interval over seeds: dict(mean, lo, hi, n, clipped)."""
    xs = [r[key] for r in recs if r.get(key) is not None]
    if not xs:
        return None
    m = st.mean(xs)
    h = T975[len(xs)] * st.stdev(xs) / math.sqrt(len(xs)) if len(xs) >= 2 else 0.0
    return {"mean": m, "lo": m - h, "hi": m + h, "n": len(xs), "clipped": m + h > 1.0 or m - h < 0.0}

def seeds(fmt, n):
    return [fmt.format(k=k) for k in range(1, n + 1)]

def rcu(variant, traffic, N, M):
    return seeds(f"SB_{variant}_{traffic}_N{N}_M{M}_seed{{k}}", 5)

ARCH = {"Mode 0c, N=4":  seeds("A_mode0c_seed{k}_5000ep_gaefix_g05_ent01", 5),
        "SB-SPS, N=4":   seeds("SBSPS_rsrp80w40_N4_seed{k}", 5),
        "Mode 0c, N=10": seeds("A_mode0c_N10_seed{k}_gaefix_g05_ent01", 5),
        "SB-SPS, N=10":  seeds("SBSPS_rsrp80w40_N10_seed{k}", 5),
        "Mode 0c, M=7":  seeds("A_mode0c_N10_M7_seed{k}_gaefix_g05_ent01", 3),
        "pool 5, M=7":   seeds("D_N10_M7_pool5_seed{k}_gaefix_g05_ent01", 3),
        "SB-SPS, M=7":   seeds("SA_default_SBSPS_rsrp80w40_N10_M7_seed{k}", 5),
        "SB-SPS, N=20":  seeds("SA_default_SBSPS_rsrp80w40_N20_seed{k}", 5)}

def unseen(traffic, scheme, N):
    if scheme == "Mode 0c":
        core = "A_mode0c_seed{k}_5000ep_gaefix_g05_ent01" if N == 4 else "A_mode0c_N10_seed{k}_gaefix_g05_ent01"
    else:
        core = f"SBSPS_rsrp80w40_N{N}_seed{{k}}"
    return seeds(f"SA_{traffic}_{core}", 5)

# ------------------------------------------------------------------------------------------- Fig. 8
def cross(ax, x, y, color, marker, filled=True, size=5.0, xbar=True, z=3):
    if x is None or y is None:
        return
    xe = [[x["mean"] - max(x["lo"], 0)], [min(x["hi"], 1) - x["mean"]]] if xbar else None
    ax.errorbar([x["mean"]], [y["mean"]], xerr=xe, yerr=[[y["mean"] - max(y["lo"], 0)], [min(y["hi"], 1) - y["mean"]]],
                fmt=marker, color=color, mfc=color if filled else "white", mec=color, ms=size, mew=0.9,
                elinewidth=0.7, capsize=1.6, zorder=z)

def panel(ax, pts, title, xlim, ylim):
    """pts: (legend text, colour, marker, records). Filled: mean (crosshair: 95% intervals on both axes);
    hollow: WIRC at the same M1 delivery (vertical interval only), joined to its mean."""
    for text, color, marker, recs in pts:
        if not recs:
            continue
        x, y, w = iv(recs, "m1_pdr_mean"), iv(recs, "m0_pdr_mean"), iv(recs, "wirc")
        ax.plot([x["mean"], x["mean"]], [w["mean"], y["mean"]], color=color, lw=0.6, alpha=0.5, zorder=2)
        cross(ax, x, w, color, marker, filled=False, size=4.2, xbar=False)
        cross(ax, x, y, color, marker, filled=True)
    ax.axhline(REQ, ls=(0, (4, 2)), lw=0.8, color="#333333", zorder=1)
    ax.text(1.0, REQ, " 0.95", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6.5, color="#333333")
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel("M1 delivery (PDR)"); ax.set_title(title, loc="left")

RCU_VARIANTS = {"fresh": ("RCU rule", "h"), "noncomp0.2": ("RCU rule, 20% ignore it", ">"),
                "noncomp0.5": ("RCU rule, 50% ignore it", "<"), "outage100": ("RCU rule, after an outage", "d")}

def fig7():
    black = STYLE["RCU rule"][0]
    a_pts = [(RCU_VARIANTS[v][0], black, RCU_VARIANTS[v][1],
              group(rcu(v, "default", 10, 5), part="after_all" if v == "outage100" else None)) for v in RCU_VARIANTS]
    a_pts += [(n, *STYLE[n], group(ARCH[f"{n}, N=10"])) for n in ("Mode 0c", "SB-SPS")]
    b_pts = [("RCU rule", black, "h", group(rcu("fresh", "default", 10, 7))),
             ("partition, pool 5", *STYLE["Partition"], group(ARCH["pool 5, M=7"])),
             ("Mode 0c (shared pool)", *STYLE["Mode 0c"], group(ARCH["Mode 0c, M=7"])),
             ("SB-SPS", *STYLE["SB-SPS"], group(ARCH["SB-SPS, M=7"]))]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 3.2), gridspec_kw={"width_ratios": [1.35, 1]})
    panel(a, a_pts, "(a) N = 10, M = 5 (λ$_0$ = 1, the critical load)", (0.60, 1.0), (0.55, 1.01))
    panel(b, b_pts, "(b) N = 10, M = 7 (spare spectrum)", (0.62, 1.0), (0.55, 1.01))
    a.set_ylabel("Safety delivery (PDR)")
    mk = lambda c, m, t, f=True: Line2D([], [], marker=m, color=c, mfc=c if f else "white", ls="none", ms=4.5, label=t)
    handles = [mk(black, RCU_VARIANTS[v][1], RCU_VARIANTS[v][0]) for v in RCU_VARIANTS] + \
              [mk(*STYLE[n], n) for n in ("Mode 0c", "SB-SPS")] + \
              [mk(*STYLE["Partition"], "partition, pool 5 (b)"),
               mk("#333333", "o", "filled: mean"), mk("#333333", "o", "hollow: WIRC (m0_pdr_p05_intra)", f=False)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.4, rect=(0, 0.13, 1, 1))
    out = pathlib.Path("figures"); out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig7E_rcu.{ext}", bbox_inches="tight", pad_inches=0.02,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig); print("  wrote figures/fig7E_rcu.pdf and .png")

# ------------------------------------------------------------------------------------------- tables
def ci_tex(r, nd=4):
    if r is None:
        return "--"
    lo, hi = max(r["lo"], 0.0), min(r["hi"], 1.0)
    return f"{r['mean']:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]" + ("$^{*}$" if r["clipped"] else "")

def verdict(r):
    if r is None:
        return "--"
    return "meets" if r["lo"] >= REQ else ("short" if r["hi"] < REQ else "straddles")

def write_table(name, header, body, caption, label, colspec):
    out = pathlib.Path("tables"); out.mkdir(exist_ok=True)
    tex = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\footnotesize",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"] + body + \
          ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n"); print(f"  wrote tables/{name}.tex")

def row7(op, name, recs):
    s, w, m1 = iv(recs, "m0_pdr_mean"), iv(recs, "wirc"), iv(recs, "m1_pdr_mean")
    return f"{op} & {name} & {ci_tex(s)} & {verdict(s)} & {ci_tex(w)} & {verdict(w)} & {ci_tex(m1)} \\\\"

def table_V():
    body = ["\\multicolumn{7}{l}{\\textit{(a) Operating points, archived traffic}} \\\\"]
    for op, rows in (("$N = 4$, $M = 5$", [("RCU rule", rcu("fresh", "default", 4, 5)), ("Mode 0c", ARCH["Mode 0c, N=4"]),
                                           ("SB-SPS", ARCH["SB-SPS, N=4"])]),
                     ("$N = 10$, $M = 5$", [("RCU rule", rcu("fresh", "default", 10, 5)), ("Mode 0c", ARCH["Mode 0c, N=10"]),
                                            ("SB-SPS", ARCH["SB-SPS, N=10"])]),
                     ("$N = 10$, $M = 7$", [("RCU rule", rcu("fresh", "default", 10, 7)), ("partition, pool 5", ARCH["pool 5, M=7"]),
                                            ("Mode 0c, shared pool", ARCH["Mode 0c, M=7"]), ("SB-SPS", ARCH["SB-SPS, M=7"])]),
                     ("$N = 20$, $M = 5$", [("RCU rule", rcu("fresh", "default", 20, 5)), ("SB-SPS", ARCH["SB-SPS, N=20"])])):
        for i, (name, labels) in enumerate(rows):
            body.append(row7(op if i == 0 else "", name, group(labels)))
    body += ["\\midrule", "\\multicolumn{7}{l}{\\textit{(b) The RCU rule at the critical load ($N = 10$, $M = 5$) under imperfections}} \\\\"]
    imp = [("archived", "fresh positions", rcu("fresh", "default", 10, 5), None),
           ("", "positions 10 intervals old", rcu("stale10", "default", 10, 5), None),
           ("", "advisory loss 0.3", rcu("loss0.3", "default", 10, 5), None),
           ("", "20\\% ignore the RCU", rcu("noncomp0.2", "default", 10, 5), None),
           ("", "50\\% ignore the RCU", rcu("noncomp0.5", "default", 10, 5), None),
           ("", "outage at interval 100: before", rcu("outage100", "default", 10, 5), "before"),
           ("", "\\quad first 20 intervals after", rcu("outage100", "default", 10, 5), "after_first_20"),
           ("", "\\quad all intervals after", rcu("outage100", "default", 10, 5), "after_all"),
           ("random arrivals", "fresh positions", rcu("fresh", "poisson", 10, 5), None),
           ("", "positions 10 intervals old", rcu("stale10", "poisson", 10, 5), None),
           ("", "advisory loss 0.3", rcu("loss0.3", "poisson", 10, 5), None)]
    for traffic, name, labels, part in imp:
        body.append(row7(traffic, name, group(labels, part=part)))
    write_table("T_rcu", "Traffic or point & Scheme or variant & Mean M0 PDR [95\\% CI] & Verdict & WIRC [95\\% CI] & Verdict & M1 PDR [95\\% CI]",
                body, "Run-time RCU assignment: (a) against the archived configurations, and (b) at the critical load under "
                "imperfections. Common window (intervals $\\geq 40$); 95\\% intervals over seeds (five; three for the archived "
                "$M = 7$ configurations); verdicts as in Table IV. Intermediate staleness and loss levels, and $M = 7$ under "
                "random arrivals, are in the archived results. $^{*}$ clipped at 1.", "tab:rcu", "lllllll")

def table_VI():
    """Table VIII: the critical load (N = 10, M = 5); N = 4 is reported in the text and in REPORT.txt."""
    body = []
    def r(scheme, traffic, recs):
        s, w, m1 = iv(recs, "m0_pdr_mean"), iv(recs, "wirc"), iv(recs, "m1_pdr_mean")
        wv, ap = iv(recs, "worst_vehicle_delivery"), iv(recs, "aoi_peak")
        f = lambda v, nd: "--" if v is None else f"{v['mean']:.{nd}f}"
        return f"{scheme} & {traffic} & {ci_tex(s)} & {ci_tex(w)} & {ci_tex(m1)} & {f(wv, 3)} & {f(ap, 2)} \\\\"
    for scheme in ("Mode 0c", "SB-SPS"):
        body.append(r(scheme, "archived", group(ARCH[f"{scheme}, N=10"])))
        body.append(r("", "seeded", group(unseen("seeded", scheme, 10))))
        body.append(r("", "random arrivals", group(unseen("poisson", scheme, 10))))
    body.append(r("RCU rule", "archived", group(rcu("fresh", "default", 10, 5))))
    body.append(r("", "random arrivals", group(rcu("fresh", "poisson", 10, 5))))
    write_table("T_unseen", "Scheme & Traffic & Mean M0 PDR [95\\% CI] & WIRC [95\\% CI] & M1 PDR [95\\% CI] & Worst vehicle & Peak AoI",
                body, "The archived policies at the critical load ($N = 10$, $M = 5$) on traffic realizations not seen in "
                "training. Common window; 95\\% intervals over five seeds; 100 realizations per kind (Section 6.7). Worst "
                "vehicle: the worst safety vehicle's delivery, averaged over episodes. Peak AoI: in generation intervals.",
                "tab:unseen", "lllllll")

CAPTION = """# Figure caption, round 2 (as in the revised manuscript)

**Fig. 8.** (`fig7E_rcu`) Safety against M1 delivery under run-time RCU assignment, (a) at the critical load, N = 10 with M = 5, and (b) with spare spectrum, N = 10 with M = 7. Filled markers: mean safety delivery; hollow markers: WIRC (m0_pdr_p05_intra); crosshairs: 95% intervals over seeds. "Ignore it": share of vehicles running SB-SPS instead; "after an outage": all intervals after the RCU fails. Common window (intervals ≥ 40); dashed line: the 0.95 reliability target.
"""

def main():
    print("Round-2 figure and tables from results/r2 and results/stage4b (common window)\n")
    fig7(); table_V(); table_VI()
    pathlib.Path("figures").mkdir(exist_ok=True); (pathlib.Path("figures") / "captions_r2.md").write_text(CAPTION)
    print("  wrote figures/captions_r2.md")
    if MISSING:
        print(f"\n⚠ {len(set(MISSING))} input(s) not found -- those values are absent:\n  " + "\n  ".join(sorted(set(MISSING))))
        sys.exit(1)
    print("\nAll inputs found.")

if __name__ == "__main__":
    main()
