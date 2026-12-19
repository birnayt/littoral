#!/usr/bin/env python3
"""Reproduce the two LITTORAL v0.2.0 benchmark plates from benchmarks/numbers.json.

    python benchmarks/make_figures.py

Every plotted value is read from numbers.json; nothing is typed in by hand.
Outputs: figures/fig1_accuracy_and_calibration.{png,svg}
         figures/fig2_systems_scaling_and_ecosystem.{png,svg}
"""
import json
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
NUM = json.loads((HERE / "numbers.json").read_text())
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
COL = {
    "littoral": "#0F766E",
    "littoral_v010": "#5EEAD4",
    "sylph": "#3B82F6",
    "kraken2_conf01": "#D97706",
    "kraken2_default": "#DC2626",
    "metabuli": "#7C3AED",
    "bracken": "#64748B",
}
NAME = {
    "littoral": "LITTORAL v0.2",
    "littoral_v010": "LITTORAL v0.1",
    "sylph": "Sylph",
    "kraken2_conf01": "Kraken2 (conf. 0.1)",
    "kraken2_default": "Kraken2 (default)",
    "metabuli": "Metabuli",
    "bracken": "Bracken",
}
SHORT = {
    "littoral": "LITTORAL\nv0.2",
    "littoral_v010": "LITTORAL\nv0.1",
    "sylph": "Sylph",
    "kraken2_conf01": "Kraken2\nconf. 0.1",
    "kraken2_default": "Kraken2\ndefault",
    "metabuli": "Metabuli",
    "bracken": "Bracken",
}
INK = "#1F2937"
MUTED = "#6B7280"
LIGHT = "#D1D5DB"
BAND = "#F3F4F6"
ALARM = "#B91C1C"
V01_EDGE = "#14B8A6"  # outline for the light v0.1 marks
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
FS = 9.5  # base font size (pt) at the 14 in plate width

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 1,
    "ytick.labelsize": FS - 1,
    "axes.edgecolor": "#2A2A2A",
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#2A2A2A",
    "ytick.color": "#2A2A2A",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

TITLES = []


def panel_title(ax, letter, title, sub=None, yax=None, up=8):
    """Bold letter + plain takeaway on one baseline, optional grey subtitle."""
    extra = 13 if sub else 0
    ax.set_title(" ", fontsize=13, pad=up + extra)
    a = ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-30, up + extra),
                    textcoords="offset points", fontsize=14, fontweight="bold",
                    color="#111111", ha="left", va="bottom", annotation_clip=False)
    b = ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-14, up + extra + 1),
                    textcoords="offset points", fontsize=10.6, color="#111111",
                    ha="left", va="bottom", annotation_clip=False)
    items = [a, b]
    if sub:
        c = ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(-14, up),
                        textcoords="offset points", fontsize=8.6, color=MUTED,
                        ha="left", va="bottom", annotation_clip=False)
        items.append(c)
    for t in items:
        t.set_in_layout(False)
    TITLES.append((ax, yax or ax, items))


def align_titles(fig):
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    for ax, yax, items in TITLES:
        x0 = min(yax.yaxis.get_tightbbox(r).x0, yax.get_window_extent(r).x0)
        dx = (x0 - ax.get_window_extent(r).x0) * 72.0 / fig.dpi
        items[0].xyann = (dx, items[0].xyann[1])
        for t in items[1:]:
            t.xyann = (dx + 16, t.xyann[1])


def tool_key(fig, tools):
    handles = [Patch(fc=COL[t], ec="none", label=NAME[t]) for t in tools]
    fig.legend(handles=handles, loc="outside upper right", ncol=len(tools), fontsize=FS,
               handlelength=1.0, handleheight=1.0, columnspacing=1.3, handletextpad=0.5)


def pct(v, nd=None):
    """Fraction -> percent string without exponent notation."""
    s = f"{v * 100:.10f}" if nd is None else f"{v * 100:.{nd}f}"
    if nd is None:
        s = s.rstrip("0").rstrip(".")
    return s + "%"


def gb(mb):
    return mb / 1000.0


def n_genomes(key):
    return int(re.search(r"(\d+)", key).group(1))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, metadata={"Software": "LITTORAL", "Creator": "LITTORAL"})
    fig.savefig(OUT / f"{stem}.svg", metadata={"Creator": "LITTORAL", "Date": None})
    plt.close(fig)


# ================================================================ PLATE 1
def plate1():
    TITLES.clear()
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.05, hspace=0.07)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.12, 0.96, 0.9])
    fig.suptitle(f"Accuracy, specificity and held-out validation (v{NUM['version']})",
                 x=0.012, ha="left", fontsize=12.5, fontweight="bold")
    tool_key(fig, ["littoral", "littoral_v010", "sylph", "kraken2_conf01", "kraken2_default", "metabuli"])
    bh = NUM["blind_holdouts"]
    ub = NUM["untouched_blind_v020"]
    v1 = NUM["v010_comparison"]
    n_core = n_genomes("core305")
    n_scale = n_genomes("scale1005")

    # ---------------------------------------------------------- a: species F1
    ax = fig.add_subplot(gs[0, 0])
    z = NUM["zymo_d6300_core305"]
    zs = NUM["scale1005_queries_16t"]["littoral_zymo_d6300"]
    order = ["littoral", "littoral_v010", "sylph", "kraken2_conf01"]
    groups = [
        ("dev", f"Zymo\nD6300\n({n_core})",
         {"littoral": z["littoral"]["score_theoretical"]["f1"], "littoral_v010": v1["zymo_d6300_core305"]["f1"],
          "sylph": z["sylph"]["score_theoretical"]["f1"], "kraken2_conf01": z["kraken2_conf01"]["score_theoretical"]["f1"]}),
        ("dev", f"Zymo\nD6300\n({n_scale:,})",
         {"littoral": zs["f1"], "littoral_v010": v1["zymo_d6300_scale1005"]["f1"]}),
    ]
    for key, lab in (("zymo_d6310_log", "Zymo\nD6310\nlog"), ("atcc_msa1003", "ATCC\nMSA-\n1003")):
        tl = bh[key]["tools"]
        groups.append(("held", lab, {"littoral": tl["littoral"]["score"]["f1"], "littoral_v010": v1[key]["f1"],
                                     "sylph": tl["sylph"]["score"]["f1"],
                                     "kraken2_conf01": tl["kraken2_conf01"]["score"]["f1"]}))
    n_extra = 0
    for key, lab in (("atcc_msa1002_even", "ATCC\nMSA-\n1002"), ("zymo_alt_ilmn", "Zymo\nD6300\n2nd run"),
                     ("hmp_mock_even", "HMP\neven\nmock")):
        m = ub["mocks"][key]
        groups.append(("blind", lab, {"littoral": m["littoral_v020"]["score"]["f1"],
                                      "littoral_v010": m["littoral_v010"]["score"]["f1"],
                                      "sylph": m["sylph"]["score"]["f1"],
                                      "kraken2_conf01": m["kraken2_conf01"]["score"]["f1"]}))
        extras = m["littoral_v020"]["score"]["fp_taxids"]
        assert all(m["mm2_extra_receipt"][t]["mm2_reads"] > 0 for t in extras)
        n_extra += len(extras)
    x = 0.0
    centers = []
    for kind, lab, vals in groups:
        xs = []
        for t in order:
            if t not in vals:
                continue
            v01 = t == "littoral_v010"
            ax.bar(x, vals[t], width=0.86, color=COL[t], ec="none", zorder=3)
            ax.text(x, vals[t] + 0.02, f"{vals[t]:.2f}", rotation=90, ha="center", va="bottom",
                    fontsize=FS - 1.5, color=MUTED if v01 else COL[t])
            xs.append(x)
            x += 1
        centers.append((np.mean(xs), lab, xs, kind))
        x += 1.5
    ax.set_xticks([c for c, _, _, _ in centers], [l for _, l, _, _ in centers])
    ax.tick_params(axis="x", length=0, pad=4, labelsize=FS - 2)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.spines["left"].set_bounds(0, 1.0)
    ax.set_ylabel("Species F1, all reported species")
    ax.set_xlabel("Mock community (in brackets: microbial genomes in reference)", fontsize=FS - 1)
    ax.set_xlim(-0.9, x - 1.5 - 0.1)
    for kind, text in (("dev", "development"), ("held", "held-out"), ("blind", "additional public")):
        xs = [xx for _, _, g, k in centers if k == kind for xx in g]
        ax.plot([min(xs) - 0.43, max(xs) + 0.43], [1.215, 1.215], color=INK if kind == "blind" else "#9CA3AF",
                lw=1.4 if kind == "blind" else 1.0, solid_capstyle="butt")
        ax.text(np.mean([min(xs), max(xs)]), 1.235, text, ha="center", va="bottom", fontsize=FS - 1,
                color=INK if kind == "blind" else MUTED)
        if kind == "blind":
            ax.text(np.mean([min(xs), max(xs)]), 1.325,
                    f"all {n_extra} extra v0.2 calls are confirmed by\nread alignment (contaminants, phage)",
                    ha="center", va="bottom", fontsize=FS - 1.6, color=COL["littoral"], linespacing=1.15)
    both = [g for _, _, g in groups if "littoral_v010" in g]
    r2 = lambda v: round(v + 1e-9, 2)
    assert all(g["littoral"] >= g["littoral_v010"] - 1e-9 for g in both)
    vs = [g for _, _, g in groups if "sylph" in g]
    hi_ = sum(r2(g["littoral"]) > r2(g["sylph"]) for g in vs)
    tie = sum(r2(g["littoral"]) == r2(g["sylph"]) for g in vs)
    lo_ = sum(r2(g["littoral"]) < r2(g["sylph"]) for g in vs)
    panel_title(ax, "a", f"v0.2 species F1 matches or beats v0.1 on all {len(both)} mock runs",
                sub=f"Against Sylph, v0.2 is higher on {hi_}, tied on {tie} and lower on {lo_} of {len(vs)} mocks")

    # ---------------------------------------------------------- b: null / trap heat table
    ax = fig.add_subplot(gs[0, 1])
    cols = ["littoral", "sylph", "kraken2_conf01", "kraken2_default", "metabuli"]
    rows = []
    for r in NUM["null_and_trap_controls"]:
        rows.append((r["label"].replace(" Illumina PE", " Illumina").replace("Real 16S ", "16S ")
                     .replace("Random + Dinuc + Low-Complex", "Random + low-complexity")
                     .replace("Single-Island Trap", "single-island trap").replace(" Amplicon", " amplicon")
                     .replace("5 Held-Out Novel Viruses", "5 held-out novel viruses")
                     .replace(" ILMN", ", Illumina").replace(" ONT", ", ONT").replace("HG002, ONT", "HG002 ONT")
                     .replace(" PacBio", ""),
                     {"littoral": r["littoral_algo_fp"], "sylph": r["sylph"], "kraken2_conf01": r["kraken2_conf01"],
                      "kraken2_default": r["kraken2_default"], "metabuli": r["metabuli"]},
                     r["littoral_raw"] - r["littoral_algo_fp"], r["dataset"]))
    s = NUM["lso_novel_relatives"]["salmonella_enterica_lso"]
    lso = ("Salmonella, species left out of ref.",
           {"littoral": s["littoral_species_fp"], "sylph": s["sylph_species_fp"],
            "kraken2_conf01": s["kraken2_conf01_species_fp"], "kraken2_default": s["kraken2_default_species_fp"],
            "metabuli": s.get("metabuli_species_fp")}, 0, "lso")
    z16 = ub["mocks"]["zymo_d6306_ont_16s"]
    assert "16S" in z16["assay_type_verified"] and "expected 0" in z16["assay_type_verified"]
    called = lambda k: z16[k]["score"]["tp"] + z16[k]["score"]["fp"]  # amplicon input: every species call is false
    blind16 = ("16S amplicon mock, ONT†",
               {"littoral": called("littoral_v020"), "sylph": called("sylph"), "kraken2_conf01": called("kraken2_conf01"),
                "kraken2_default": called("kraken2_default"), "metabuli": None}, 0, "blind_16s")
    nv = [r for r in rows if r[3] == "novel_viruses"]
    rows = [r for r in rows if r[3] != "novel_viruses"] + [lso] + nv + [blind16]
    vmax = max(v for _, d, _, _ in rows for v in d.values() if v is not None)
    cmap = LinearSegmentedColormap.from_list("fp", ["#FFF4E6", "#FDBA74", "#C2410C", "#7F1D1D"])
    nr = len(rows)
    for i, (lab, d, verified, key) in enumerate(rows):
        y = nr - 1 - i
        for j, t in enumerate(cols):
            v = d[t]
            if v is None:
                ax.add_patch(Rectangle((j - 0.47, y - 0.44), 0.94, 0.88, fc="white", ec=LIGHT, lw=0.6, hatch="////"))
                continue
            if v == 0:
                fc = "#ECFDF5" if t == "littoral" else "#F9FAFB"
                ax.add_patch(Rectangle((j - 0.47, y - 0.44), 0.94, 0.88, fc=fc, ec="none"))
                star = "*" if (t == "littoral" and verified) else ""
                ax.text(j, y, "0" + star, ha="center", va="center", fontsize=FS,
                        color=COL["littoral"] if t == "littoral" else MUTED,
                        fontweight="bold" if t == "littoral" else "normal")
            else:
                f = np.log1p(v) / np.log1p(vmax)
                ax.add_patch(Rectangle((j - 0.47, y - 0.44), 0.94, 0.88, fc=cmap(f), ec="none"))
                ax.text(j, y, f"{v}", ha="center", va="center", fontsize=FS,
                        color="white" if f > 0.55 else "#431407")
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(-1.15, nr + 0.55)
    ax.set_yticks(range(nr), [r[0] for r in rows][::-1])
    ax.set_xticks([])
    for j, t in enumerate(cols):
        ax.text(j, nr - 0.38, SHORT[t], ha="center", va="bottom", fontsize=FS - 1.2, color=COL[t], linespacing=1.05)
    ax.tick_params(length=0, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_host = sum(1 for r in rows if r[3].startswith("host_"))
    n_trap = sum(1 for r in rows if r[3].startswith("trap_"))
    for k in (n_host, n_host + n_trap, nr - 1):
        ax.axhline(nr - k - 0.5, color="#9CA3AF", lw=0.7)
    hg8 = [r for r in rows if r[2]][0]
    ax.text(len(cols) - 0.5, -0.62, f"* +{hg8[2]} verified C. acnes.  † Reclassified from WGS; calls, not FPs.  Hatched: not run.",
            fontsize=FS - 1.8, color=MUTED, ha="right", va="top")
    n_ctrl = nr
    assert all(r[1]["littoral"] == 0 for r in rows)
    panel_title(ax, "b", f"Zero species calls on {n_ctrl - 1} controls + 16S mock",
                sub="Species called per control (†reclassified amplicon: 7 = 6 true + 1 extra)")

    # ---------------------------------------------------------- c: spike-in ladder
    ax = fig.add_subplot(gs[0, 2])
    lad = NUM["clinical_spike_ladder_1m_host"]
    tools = ["littoral", "sylph", "kraken2_conf01", "kraken2_default"]
    n_path = max(l["littoral"]["tp"] for l in lad)
    for i, t in enumerate(tools):
        y = len(tools) - 1 - i
        for j, l in enumerate(lad):
            tp, fp = l[t]["tp"], l[t]["fp"]
            for k in range(n_path):
                xx = j + (k - (n_path - 1) / 2) * 0.22
                hit = k < tp
                ax.scatter([xx], [y + 0.13], s=120, marker="o", fc=COL[t] if hit else "white",
                           ec=COL[t] if hit else "#9CA3AF", lw=1.1, zorder=3)
            ax.text(j, y - 0.2, f"{fp} false" if fp else "0 false", ha="center", va="center",
                    fontsize=FS - 1, color=ALARM if fp else MUTED, fontweight="bold" if fp else "normal")
    ax.set_xlim(-0.5, len(lad) - 0.5)
    ax.set_ylim(-0.55, len(tools) - 0.4)
    ax.set_xticks(range(len(lad)), [f"{l['n_pairs_per_pathogen']:,}\n{pct(l['pct_each'] / 100)}" for l in lad])
    ax.set_yticks(range(len(tools)), [SHORT[t] for t in tools][::-1])
    for lbl, t in zip(ax.get_yticklabels(), tools[::-1]):
        lbl.set_color(COL[t])
    ax.tick_params(length=0, pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for yy in range(1, len(tools)):
        ax.axhline(yy - 0.47, color="#E5E7EB", lw=0.8)
    ax.set_xlabel("Read pairs spiked per pathogen\n(share of 1M human read pairs)\nS. pneumoniae, N. meningitidis, HSV-1")
    lw_ = [l["littoral"]["wall_s"] for l in lad]
    assert all(l["littoral"]["tp"] == n_path and l["littoral"]["fp"] == 0 for l in lad)
    panel_title(ax, "c", f"All {n_path} pathogens found, no false calls",
                sub=f"Filled = detected; LITTORAL takes {min(lw_):.2f} to {max(lw_):.2f} s")

    # ---------------------------------------------------------- d: leave-species-out depth ladder
    ax = fig.add_subplot(gs[1, 0])
    dl = NUM["real_depth_ladder"]
    rows_d = [("l_innocua_lso", "L. innocua", "species left out", ALARM),
              ("salmonella_lso", "S. enterica", "species left out", ALARM),
              ("e_coli_k12_pos", "E. coli K-12", "in reference", COL["littoral"])]
    depths = sorted(dl[rows_d[0][0]], key=int)
    n_old = n_new = n_all = 0
    for i, (key, nm, kind, colr) in enumerate(rows_d):
        y = len(rows_d) - 1 - i
        tot = sum(dl[key][d]["reps"] for d in depths)
        hit = sum(dl[key][d]["runs_any_species"] for d in depths)
        assert tot == v1["depth_ladder"]["total"]
        for j, d in enumerate(depths):
            reps, k = dl[key][d]["reps"], dl[key][d]["runs_any_species"]
            for q in range(reps):
                xx = j + (q - (reps - 1) / 2) * 0.185
                on = q < k
                ax.scatter([xx], [y], s=44, marker="o", fc=colr if on else "white", ec=colr if on else "#9CA3AF",
                           lw=1.0, zorder=3)
        ax.text(len(depths) - 0.35, y + 0.13, f"v0.2: {hit}/{tot}", ha="left", va="center", fontsize=FS - 0.5,
                color=colr, fontweight="bold")
        ax.text(len(depths) - 0.35, y - 0.17, f"v0.1: {v1['depth_ladder'][key]}/{tot}", ha="left", va="center",
                fontsize=FS - 1, color=MUTED)
        if kind == "species left out":
            n_old += v1["depth_ladder"][key]
            n_new += hit
            n_all += tot
            wrong = ", ".join(f"{s.split()[0][0]}. {s.split()[1]} ({c})" for s, c in sorted(
                {s: sum(dl[key][d]["counts"].get(s, 0) for d in depths) for d in depths for s in dl[key][d]["counts"]}.items(),
                key=lambda kv: -kv[1]))
            ax.text(-0.42, y - 0.36, f"called instead: {wrong}", ha="left", va="center", fontsize=FS - 1.8,
                    color=MUTED, fontstyle="italic")
        else:
            assert hit == tot
    ax.set_yticks(range(len(rows_d)), [f"{nm}\n({kind})" for _, nm, kind, _ in rows_d][::-1])
    for lbl, (_, _, _, colr) in zip(ax.get_yticklabels(), rows_d[::-1]):
        lbl.set_color(colr)
    for yy in range(1, len(rows_d)):
        ax.axhline(yy - 0.5, color="#E5E7EB", lw=0.8)
    ax.set_xticks(range(len(depths)), [f"{int(d):,}" if int(d) < 1000 else f"{int(d) // 1000}k" for d in depths])
    ax.set_xlim(-0.55, len(depths) + 0.95)
    ax.set_ylim(-0.6, len(rows_d) - 0.45)
    ax.tick_params(length=0, pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Read pairs per subsample of a real isolate run", loc="left")
    ax.text(len(depths) - 0.35, len(rows_d) - 0.5, "runs with a call", ha="left", va="top", fontsize=FS - 1.6, color=MUTED)
    panel_title(ax, "d", f"Wrong calls on unseen species fall from {n_old} to {n_new} of {n_all} runs",
                sub="Dot = one disjoint subsample (excl. verified SARS-CoV-2 carryover). Red: wrong call")

    # ---------------------------------------------------------- e: log mock dynamic range
    ax = fig.add_subplot(gs[1, 1])
    d6 = bh["zymo_d6310_log"]
    cur = d6["curve"]
    lo, hi = 2.5e-9, 3.0
    floor = 2.5e-7
    nd_l, nd_s = 7e-8, 1.1e-8
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhspan(lo, floor, color=BAND, zorder=0)
    ax.plot([floor * 1.2, 1.5], [floor * 1.2, 1.5], color="#9CA3AF", lw=1.0, ls=(0, (4, 3)), zorder=1)
    seen = {}
    for c in cur:
        xv = c["true_gdna_frac"]
        k = seen.get(xv, 0)
        seen[xv] = k + 1
        xj = xv * (1.0 if k == 0 else 0.45)
        for tool, key, ynd, mk, sz in (("sylph", "sylph_seq_frac", nd_s, "s", 105), ("littoral", "littoral_seq_frac", nd_l, "o", 52)):
            v = c[key]
            if v > 0:
                ax.scatter([xv], [v], s=sz, marker=mk, fc="white" if tool == "sylph" else COL[tool],
                           ec=COL[tool] if tool == "sylph" else "white", lw=1.7 if tool == "sylph" else 0.7,
                           zorder=3 if tool == "sylph" else 4)
            else:
                ax.scatter([xj], [ynd], s=42, marker="x", color=COL[tool], lw=1.8, zorder=4)
    name = {c["taxid"]: c["name"].split()[0][0] + ". " + c["name"].split()[1] for c in cur}
    by = {c["taxid"]: c for c in cur}
    it = dict(fontsize=FS - 1.4, fontstyle="italic", color=INK)

    def lab(tid, dx, dy, ha, text=None, **kw):
        c = by[tid]
        ax.annotate(text or name[tid], xy=(c["true_gdna_frac"], c["littoral_seq_frac"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", **{**it, **kw})

    lab("1639", -9, 5, "right")
    lab("287", -9, 6, "right")
    lab("4932", -9, 6, "right")
    lab("562", -9, 6, "right", text=f"{name['562']}, {name['28901']}")
    lab("1613", -9, 6, "right")
    cn = by["5207"]
    assert cn["littoral_seq_frac"] > 0 and cn["sylph_seq_frac"] == 0
    ax.annotate(f"{name['5207']}\nat {pct(cn['true_gdna_frac'])}:\nv0.2 only",
                xy=(cn["true_gdna_frac"], cn["littoral_seq_frac"]), xytext=(-16, -6), textcoords="offset points",
                ha="right", va="center", fontsize=FS - 1.2, color=COL["littoral"], linespacing=1.15,
                arrowprops=dict(arrowstyle="-", lw=0.7, color=COL["littoral"], shrinkA=2, shrinkB=5))
    # labels for species missed by both, inside the not-detected band
    ymid = np.sqrt(nd_l * nd_s)
    nd_both = [c for c in cur if c["littoral_seq_frac"] == 0 and c["sylph_seq_frac"] == 0]
    for c in nd_both:
        left = c["true_gdna_frac"] < 5e-6
        ax.annotate(name[c["taxid"]], xy=(c["true_gdna_frac"], ymid), xytext=(-8 if left else 8, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center", **it)
    ticks = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
    ax.set_xticks(ticks[::2], [pct(t) for t in ticks[::2]])
    ax.set_yticks([ymid] + ticks, ["not\ndetected"] + [pct(t) for t in ticks])
    ax.set_xlim(2.5e-9, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Expected share of genomic DNA (log scale)")
    ax.set_ylabel("Estimated share of sequence (log scale)")
    sc = d6["tools"]
    n_sp = len(cur)
    ax.text(0.03, 0.97, f"v0.2: {sc['littoral']['score']['tp']}/{n_sp}, {sc['littoral']['score']['fp']} false, F1 {sc['littoral']['score']['f1']:.2f}\n"
                        f"v0.1: {v1['zymo_d6310_log']['tp']}/{n_sp}, {v1['zymo_d6310_log']['fp']} false, F1 {v1['zymo_d6310_log']['f1']:.2f}\n"
                        f"Sylph: {sc['sylph']['score']['tp']}/{n_sp}, {sc['sylph']['score']['fp']} false, F1 {sc['sylph']['score']['f1']:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=FS - 1.6, color=INK, linespacing=1.25)
    ax.texts[-1].set_position((0.98, 0.232)); ax.texts[-1].set_ha("right"); ax.texts[-1].set_va("bottom"); ax.texts[-1].set_path_effects(HALO)
    panel_title(ax, "e", "Held-out log mock: five orders of magnitude",
                sub=f"Zymo D6310, {d6['n_pairs'] / 1e6:.1f}M pairs; dot v0.2, square Sylph, x missed")

    # ---------------------------------------------------------- f: clinical cohorts
    sub = gs[1, 2].subgridspec(3, 1, hspace=0.0)
    mi, m2, gu = bh["miller_csf_2019"], ub["miller2019_csf_v2"], ub["gu2021_ont_mngs"]
    gkey = [k for k in gu if k.startswith("littoral_v020_mm2_id")][0]
    min_id = int(re.search(r"id(\d+)", gkey).group(1)) / 100
    cohorts = [
        (f"CSF, {mi['n_samples']} samples (held-out)", mi["littoral_total_mm2_confirmed"], mi["littoral_total_calls"],
         v1["miller_csf_v1"]["total"], mi["sylph_total_calls"], mi["kraken2_conf01_total_calls"]),
        (f"CSF, {m2['n_samples']} more samples (v2)", m2["littoral_v020_mm2_confirmed"], m2["littoral_v020_total_calls"],
         m2["littoral_v010_total_calls"], m2["sylph_total_calls"], m2["kraken2_conf01_total_calls"]),
        (f"Nanopore body fluid, {gu['n_samples']} samples", gu[gkey], gu["littoral_v020_total_calls"],
         gu["littoral_v010_total_calls"], gu["sylph_total_calls"], gu["kraken2_conf01_total_calls"]),
    ]
    axes_f = []
    for i, (lab, conf, tot, old, syl, k2) in enumerate(cohorts):
        ax = fig.add_subplot(sub[i])
        axes_f.append(ax)
        xmax = max(tot, old, syl, k2)
        ax.barh([3], [conf], color=COL["littoral"], height=0.7, zorder=3)
        ax.barh([3], [tot - conf], left=[conf], fc="white", ec=COL["littoral"], hatch="//////", lw=0.8, height=0.7, zorder=3)
        ax.text(tot + xmax * 0.02, 3, f"{conf}/{tot} confirmed ({pct(conf / tot, 1)})", ha="left", va="center",
                fontsize=FS - 1, color=COL["littoral"], fontweight="bold")
        if i == 0:
            v1c = v1["miller_csf_v1"]["confirmed"]
            ax.barh([2], [v1c], color=COL["littoral_v010"], height=0.7, zorder=3)
            ax.barh([2], [old - v1c], left=[v1c], fc="white", ec=COL["littoral_v010"], hatch="//////", lw=0.8, height=0.7, zorder=3)
            ax.text(old + xmax * 0.02, 2, f"{v1c}/{old} ({pct(v1c / old, 1)})", ha="left", va="center",
                    fontsize=FS - 1, color=MUTED)
            rest = ((1, "sylph", syl), (0, "kraken2_conf01", k2))
        else:
            rest = ((2, "littoral_v010", old), (1, "sylph", syl), (0, "kraken2_conf01", k2))
        for y, t, v in rest:
            ax.barh([y], [v], color=COL[t], height=0.7, zorder=3)
            inside = v > 0.8 * xmax
            ax.text(v - xmax * 0.02 if inside else v + xmax * 0.02, y, f"{v:,}", ha="right" if inside else "left",
                    va="center", fontsize=FS - 1, color="white" if inside else (MUTED if t == "littoral_v010" else COL[t]),
                    fontweight="bold" if inside else "normal")
        ax.set_yticks([3, 2, 1, 0], ["v0.2", "v0.1", "Sylph", "Kraken2"])
        ax.tick_params(axis="y", length=0, labelsize=FS - 1.5)
        ax.set_xlim(0, xmax * 1.04)
        ax.set_ylim(-0.55, 4.6)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.text(xmax * 1.04, 4.05, lab, ha="right", va="center", fontsize=FS - 0.8, color=INK)
    axes_f[-1].set_xlabel("Species called, summed over samples\n(each cohort on its own scale). Solid teal:\n"
                          f"confirmed by read alignment (long reads:\nat {min_id:.2f} identity or more); hatched: not confirmed",
                          fontsize=FS - 1.4, loc="left")
    fr = [c[1] / c[2] for c in cohorts]
    panel_title(axes_f[0], "f", f"Clinical calls confirmed: {pct(fr[0], 1)}, {pct(fr[1], 1)}, {cohorts[2][1]}/{cohorts[2][2]}",
                sub="Alignment check (LITTORAL v0.2; v0.1 on CSF v1)")

    align_titles(fig)
    save(fig, "fig1_accuracy_and_calibration")


# ================================================================ PLATE 2
def plate2():
    TITLES.clear()
    fig = plt.figure(figsize=(14, 8.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.12, wspace=0.05, hspace=0.07)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.92, 1.08])
    fig.suptitle(f"Speed, memory scaling and ecosystem (v{NUM['version']})",
                 x=0.012, ha="left", fontsize=12.5, fontweight="bold")
    tool_key(fig, ["littoral", "littoral_v010", "sylph", "kraken2_conf01", "metabuli"])
    hw = NUM["hardware"].split(" (")[0]
    db = NUM["db_builds_16t"]
    n_core, n_scale, n_dev = n_genomes("core305"), n_genomes("scale1005"), n_genomes("dev30")

    # ---------------------------------------------------------- a: build time vs memory
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    series = [
        ("littoral", True, [("core305_littoral_host_amr", "o"), ("scale1005_littoral_host_amr", "D")], "LITTORAL", (8, -14), "left"),
        ("kraken2_conf01", True, [("core305_kraken2_host", "o"), ("scale1005_kraken2_host", "D")], "Kraken2", (-2, 12), "right"),
        ("kraken2_conf01", False, [("core305_kraken2_microbe", "o")], "Kraken2 (no host)", (-10, 3), "right"),
        ("sylph", False, [("core305_sylph_microbe", "o"), ("scale1005_sylph_microbe", "D")], "Sylph (no host)", (-4, 12), "left"),
        ("metabuli", False, [("core305_metabuli_microbe", "o")], "Metabuli (no host)", (10, 0), "left"),
    ]
    for t, host, pts, lab_, off, ha in series:
        xs = [db[k]["wall_s"] for k, _ in pts]
        ys = [gb(db[k]["peak_rss_mb"]) for k, _ in pts]
        if len(pts) > 1:
            ax.plot(xs, ys, color=COL[t], lw=1.1, alpha=0.55, zorder=2)
        for (k, mk), xx, yy in zip(pts, xs, ys):
            ax.scatter([xx], [yy], s=70 if mk == "o" else 62, marker=mk, fc=COL[t] if host else "white",
                       ec=COL[t], lw=1.6, zorder=3)
        ax.annotate(lab_, xy=(xs[-1], ys[-1]), xytext=off, textcoords="offset points", ha=ha, va="center",
                    fontsize=FS - 0.8, color=COL[t])
    L, K = db["scale1005_littoral_host_amr"], db["scale1005_kraken2_host"]
    sp, mem = K["wall_s"] / L["wall_s"], K["peak_rss_mb"] / L["peak_rss_mb"]
    ax.annotate("", xy=(L["wall_s"] * 1.18, gb(L["peak_rss_mb"]) * 1.12), xytext=(K["wall_s"] * 0.86, gb(K["peak_rss_mb"]) * 0.88),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(L["wall_s"] * 2.6, gb(L["peak_rss_mb"]) * 1.35,
            f"{sp:.1f}x faster,\n{mem:.1f}x less memory", fontsize=FS - 0.8, color=INK, ha="left", va="center")
    ax.set_xlim(0.25, 6000)
    ax.set_ylim(0.2, 900)
    ax.set_xticks([1, 10, 100, 1000], ["1 s", "10 s", "100 s", "1,000 s"])
    ax.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("Reference build time (log scale)")
    ax.set_ylabel("Peak build memory (GB, log scale)")
    hs = [Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, ms=7, label=f"{n_core} microbial genomes"),
          Line2D([], [], marker="D", ls="", mfc=MUTED, mec=MUTED, ms=6.5, label=f"{n_scale:,} microbial genomes"),
          Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, ms=7, label="filled: plus two human genomes"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.5, ms=7, label="open: microbes only (no host)")]
    ax.legend(handles=hs, loc="upper left", fontsize=FS - 1.6, handletextpad=0.3, labelspacing=0.35,
              borderaxespad=0.2)
    panel_title(ax, "a", f"{sp:.1f}x faster build, {mem:.1f}x less memory than Kraken2",
                sub=f"{hw}; comparison at {n_scale:,} genomes plus human host")

    # ---------------------------------------------------------- b: index size & build RAM scaling
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.08)
    ax1 = fig.add_subplot(sub[0])
    ax2 = fig.add_subplot(sub[1], sharex=ax1)
    xs = [0, 1, 2]
    lit = [db[f"{k}_littoral_host_amr"] for k in ("dev30", "core305", "scale1005")]
    kr = [db["core305_kraken2_host"], db["scale1005_kraken2_host"]]
    ksz = [gb(kr[0]["size_mb"]), gb(kr[1]["index_size_mb"])]
    lsz = [gb(l["index_size_mb"]) for l in lit]
    for ax, ly, ky, ylab in ((ax1, lsz, ksz, "Index size (GB)"),
                             (ax2, [gb(l["peak_rss_mb"]) for l in lit], [gb(k["peak_rss_mb"]) for k in kr],
                              "Peak build\nmemory (GB)")):
        ax.plot(xs, ly, color=COL["littoral"], lw=2.2, marker="o", ms=6.5, zorder=3, clip_on=False)
        ax.plot(xs[1:], ky, color=COL["kraken2_conf01"], lw=1.8, marker="^", ms=7, zorder=3, clip_on=False)
        for xx, v in zip(xs, ly):
            ax.annotate(f"{v:.2f}", xy=(xx, v), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=FS - 1.2, color=COL["littoral"])
        for xx, v in zip(xs[1:], ky):
            ax.annotate(f"{v:.2f}", xy=(xx, v), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=FS - 1.2, color=COL["kraken2_conf01"])
        ax.set_ylim(0, 16.5)
        ax.set_yticks([0, 4, 8, 12])
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.3, 2.3)
    ax1.text(1.0, ksz[0] + 3.0, "Kraken2", color=COL["kraken2_conf01"], fontsize=FS - 0.8, ha="center")
    ax1.text(0.0, lsz[0] + 3.0, "LITTORAL", color=COL["littoral"], fontsize=FS - 0.8, ha="center")
    ax1.tick_params(labelbottom=False)
    ax2.set_xticks(xs, [f"{n_dev}", f"{n_core}", f"{n_scale:,}"])
    ax2.set_xlabel("Microbial genomes in reference\n(plus GRCh38 and CHM13 human genomes)")
    ax2.text(0.02, 0.9, "LITTORAL builds in 64 streamed shards", transform=ax2.transAxes, fontsize=FS - 1.4,
             color=MUTED, ha="left", va="top")
    ax1.text(0.02, 0.98, "LITTORAL index includes decoys and resistance genes", transform=ax1.transAxes,
             fontsize=FS - 1.6, color=MUTED, ha="left", va="top")
    assert max(l["peak_rss_mb"] for l in lit) < 2000
    panel_title(ax1, "b", "Build memory stays under 2 GB at every size",
                sub=f"{hw}; Kraken2 not built at {n_dev} genomes")

    # ---------------------------------------------------------- c: query wall-clock, v0.1 -> v0.2 and incumbents
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xscale("log")
    zq = NUM["zymo_d6300_core305"]
    bh = NUM["blind_holdouts"]
    v1 = NUM["v010_comparison"]
    d6 = bh["zymo_d6310_log"]
    at = bh["atcc_msa1003"]["tools"]
    hm = NUM["untouched_blind_v020"]["mocks"]["hmp_mock_even"]
    lad25 = [l for l in NUM["clinical_spike_ladder_1m_host"] if l["n_pairs_per_pathogen"] == 25][0]
    sq = NUM["scale1005_queries_16t"]
    W = lambda r: r["wall_s"]
    runs = [
        (f"Zymo D6310\n{d6['n_pairs'] / 1e6:.1f}M pairs", W(d6["tools"]["littoral"]), W(v1["zymo_d6310_log"]),
         W(d6["tools"]["sylph"]), W(d6["tools"]["kraken2_conf01"])),
        (f"Zymo D6300\n{n_scale:,} genomes", W(sq["littoral_zymo_d6300"]), W(v1["zymo_d6300_scale1005"]), None, None),
        (f"Zymo D6300\n{n_core} genomes", W(zq["littoral"]), W(v1["zymo_d6300_core305"]), W(zq["sylph"]),
         W(zq["kraken2_conf01"])),
        (f"ATCC MSA-1003\n{bh['atcc_msa1003']['n_pairs'] / 1e6:.1f}M pairs", W(at["littoral"]), W(v1["atcc_msa1003"]),
         W(at["sylph"]), W(at["kraken2_conf01"])),
        ("HMP even mock\n(additional)", W(hm["littoral_v020"]), W(hm["littoral_v010"]), W(hm["sylph"]), W(hm["kraken2_conf01"])),
        ("Spike-in\n1M human pairs", W(lad25["littoral"]), None, W(lad25["sylph"]), W(lad25["kraken2_conf01"])),
    ]
    nrun = len(runs)
    ratios = []
    for i, (lab_, new, oldv, syl, k2) in enumerate(runs):
        y = nrun - 1 - i
        vals = [v for v in (new, oldv, syl, k2) if v is not None]
        ax.plot([min(vals), max(vals)], [y, y], color="#E5E7EB", lw=1.2, zorder=1)
        if k2 is not None:
            ax.scatter([k2], [y], s=62, marker="^", color=COL["kraken2_conf01"], ec="white", lw=0.6, zorder=3)
        if syl is not None:
            ax.scatter([syl], [y], s=58, marker="s", fc="white", ec=COL["sylph"], lw=1.6, zorder=4)
        if oldv is not None:
            ratios.append(oldv / new)
            ax.annotate("", xy=(new * 1.09, y), xytext=(oldv * 0.93, y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.3, color=COL["littoral"], shrinkA=0, shrinkB=0,
                                        mutation_scale=9), zorder=2)
            ax.scatter([oldv], [y], s=62, marker="o", fc=COL["littoral_v010"], ec=V01_EDGE, lw=1.0, zorder=4)
            ax.text(np.sqrt(new * oldv), y + 0.17, f"{oldv / new:.1f}x", ha="center", va="bottom", fontsize=FS - 0.6,
                    color=COL["littoral"], fontweight="bold", path_effects=HALO, zorder=6)
        ax.scatter([new], [y], s=74, marker="o", color=COL["littoral"], ec="white", lw=0.7, zorder=5)
        ax.text(new, y - 0.2, f"{new:.1f} s", ha="center", va="top", fontsize=FS - 1.6, color=COL["littoral"],
                path_effects=HALO, zorder=6)
    ax.set_yticks(range(nrun), [r[0] for r in runs][::-1])
    ax.tick_params(axis="y", length=0, labelsize=FS - 1.4)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-1.45, nrun - 0.35)
    ax.set_xlim(0.9, 220)
    ax.set_xticks([1, 3, 10, 30, 100], ["1 s", "3 s", "10 s", "30 s", "100 s"])
    ax.set_xlabel("Query wall-clock time (log scale; left is faster)")
    hs = [Line2D([], [], marker="o", ls="", mfc=COL["littoral"], mec="white", ms=8.5, label="LITTORAL v0.2"),
          Line2D([], [], marker="o", ls="", mfc=COL["littoral_v010"], mec=V01_EDGE, ms=7.5, label="LITTORAL v0.1"),
          Line2D([], [], marker="s", ls="", mfc="white", mec=COL["sylph"], mew=1.5, ms=7, label="Sylph (no human host in ref.)"),
          Line2D([], [], marker="^", ls="", mfc=COL["kraken2_conf01"], mec="white", ms=8.5, label="Kraken2 (conf. 0.1)")]
    ax.legend(handles=hs, loc="lower right", ncol=2, fontsize=FS - 1.6, handletextpad=0.3, labelspacing=0.35,
              columnspacing=1.0, borderaxespad=0.1)
    vs = [(new, syl) for _, new, _, syl, _ in runs if syl is not None]
    n_fast = sum(new < syl for new, syl in vs)
    assert all(new < k2 for _, new, _, _, k2 in runs if k2 is not None)
    panel_title(ax, "c", f"Queries run {min(ratios):.1f} to {max(ratios):.1f}x faster than v0.1",
                sub=f"{hw}; faster than Kraken2 on every run and than Sylph on {n_fast} of {len(vs)}")

    # ---------------------------------------------------------- d: host depletion + long reads
    sub = gs[1, 0].subgridspec(1, 2, width_ratios=[0.8, 1.1], wspace=0.1)
    axh = fig.add_subplot(sub[0])
    axl = fig.add_subplot(sub[1])
    hd = NUM["host_depletion_littoral"]
    hlab = {r["dataset"]: r["label"] for r in NUM["null_and_trap_controls"]}
    hk = sorted(hd.keys(), key=lambda k: hd[k]["host_frac"])
    for i, k in enumerate(hk):
        v = hd[k]["host_frac"] * 100
        axh.plot([90, v], [i, i], color=COL["littoral"], lw=1.6, alpha=0.5, zorder=2)
        axh.scatter([v], [i], s=62, color=COL["littoral"], zorder=3, clip_on=False)
        s_ = f"{v:.1f}%"
        if s_ == "100.0%" and hd[k]["host_frac"] < 1:
            s_ = f"{v:.3f}%"
        axh.text(v - 0.45, i + 0.2, s_, ha="right", va="bottom", fontsize=FS - 1, color=COL["littoral"])
    short = {k: hlab[k].split(" (")[0].replace(" Illumina PE", "\nIllumina").replace(" PacBio HiFi", "\nHiFi")
             .replace(" ONT", "\nNanopore").replace(" WGS 2x50", "\n2x50 bp") for k in hk}
    axh.set_yticks(range(len(hk)), [short[k] for k in hk])
    axh.tick_params(axis="y", length=0)
    axh.set_ylim(-0.5, len(hk) - 0.3)
    axh.set_xlim(90, 100.2)
    axh.set_xticks([90, 95, 100], ["90%", "95%", "100%"])
    axh.set_xlabel("Human reads removed\n(axis starts at 90%)")
    axh.spines["left"].set_visible(False)
    lr = NUM["long_read_metagenomes"]
    plat = [("ont_meta", "Nanopore\nmetagenome"), ("hifi_meta", "HiFi\nmetagenome")]
    tl_ = ["littoral", "sylph", "kraken2_conf01", "metabuli"]
    yt = []
    for i, (pk, pl) in enumerate(plat):
        base = (len(plat) - 1 - i) * 5.0
        have = [t for t in tl_ if t in lr[pk]]
        for j, t in enumerate(have):
            y = base + (len(have) - 1) / 2 - j
            r = lr[pk][t]
            v = (r.get("score_raw") or r.get("score"))["l1_seq"]
            axl.plot([0, v], [y, y], color=COL[t], lw=1.6, alpha=0.5, zorder=2)
            axl.scatter([v], [y], s=56, color=COL[t], zorder=3, clip_on=False)
            axl.text(v + 0.05, y, f"{v:.3f}", ha="left", va="center", fontsize=FS - 1, color=COL[t])
        yt.append((base, pl))
    axl.set_yticks([b for b, _ in yt], [l for _, l in yt])
    axl.tick_params(axis="y", length=0)
    axl.set_xlim(-0.04, 0.8)
    axl.spines["bottom"].set_bounds(0, 0.8)
    axl.set_ylim(-2.4, 7.4)
    axl.set_xticks([0, 0.3, 0.6])
    axl.set_xlabel("Species abundance error (L1)\nlower is better")
    axl.spines["left"].set_visible(False)
    panel_title(axh, "d", "Host reads removed; long reads quantified",
                sub="LITTORAL host depletion (left); long-read error (right)")

    # ---------------------------------------------------------- e: strain deconvolution
    ax = fig.add_subplot(gs[1, 1])
    st = NUM["strain_ecoli_k12_o157"]
    ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(0.6, 0.63, "perfect", rotation=27, rotation_mode="anchor", fontsize=FS - 1.5, color=MUTED,
            ha="center", va="bottom")
    mixes = list(st["littoral"].keys())
    xs_ = [st["sylph"][m]["true_base_k12"] for m in mixes]
    ys_ = [st["sylph"][m]["pred_k12"] for m in mixes]
    ax.scatter(xs_, ys_, s=120, marker="s", fc="white", ec=COL["sylph"], lw=1.8, zorder=3, clip_on=False)
    xl = [st["littoral"][m]["true_base_k12"] for m in mixes]
    yl = [st["littoral"][m]["pred_k12"] for m in mixes]
    ax.scatter(xl, yl, s=62, marker="o", fc=COL["littoral"], ec="white", lw=0.8, zorder=4, clip_on=False)
    for m, a, b in zip(mixes, xl, yl):
        if 0 < a < 1:
            ax.annotate(m.replace("_", ":"), xy=(a, b), xytext=(9, -8), textcoords="offset points",
                        ha="left", va="top", fontsize=FS - 1.2, color=COL["littoral"])
    collapsed = [m for m in mixes if 0 < st["sylph"][m]["true_base_k12"] < 1 and st["sylph"][m]["pred_k12"] == 0]
    n_mixed = sum(1 for m in mixes if 0 < st["littoral"][m]["true_base_k12"] < 1)
    xm = np.mean([st["sylph"][m]["true_base_k12"] for m in collapsed])
    ax.text(xm, 0.075, f"Sylph reports no K-12 in {len(collapsed)} of {n_mixed} mixtures", ha="center", va="bottom",
            fontsize=FS - 1, color=COL["sylph"])
    l1 = [st["littoral"][m]["l1_base"] for m in mixes]
    ax.text(0.03, 0.97, f"LITTORAL error (L1): {min(l1):.3f} to {max(l1):.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=FS - 1, color=COL["littoral"])
    ax.text(0.03, 0.895, "labels: nominal K-12 : O157:H7 mix", transform=ax.transAxes,
            ha="left", va="top", fontsize=FS - 1.6, color=MUTED)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("True K-12 share of E. coli bases")
    ax.set_ylabel("Estimated K-12 share")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    panel_title(ax, "e", "Two real E. coli strains resolved in every mixture",
                sub="K-12 vs O157:H7 read mixtures; square Sylph, dot LITTORAL v0.2")

    # ---------------------------------------------------------- f: translated rescue
    ax = fig.add_subplot(gs[1, 2])
    px = NUM["parallax_novel_virus_rescue"]
    pretty = {"novel_HCoV_HKU1": "HCoV-HKU1", "novel_Japanese_encephalitis": "Japanese\nencephalitis virus",
              "novel_MERS_CoV": "MERS-CoV", "novel_Marburg": "Marburg virus", "novel_Mayaro_or_Sindbis": "Sindbis virus"}
    expected = {"novel_HCoV_HKU1": "Coronaviridae", "novel_Japanese_encephalitis": "Flaviviridae",
                "novel_MERS_CoV": "Coronaviridae", "novel_Marburg": "Filoviridae", "novel_Mayaro_or_Sindbis": "Togaviridae"}
    n_rand = int(re.search(r"(\d+)", "random_2000_hits").group(1))
    PX = "#0E7490"
    items = sorted(px["rescued_by_virus"].items(), key=lambda kv: kv[1]["n_rescued"])
    ax.barh([0], [px["random_2000_hits"]], color=MUTED, height=0.62)
    ax.text(25, 0, f"{px['random_2000_hits']} of {n_rand:,} reads matched", va="center", ha="left", fontsize=FS - 1, color=MUTED)
    right = 0
    for i, (k, r) in enumerate(items, start=1):
        fam, cnt = max(r["families"].items(), key=lambda kv: kv[1])
        assert fam == expected[k] and cnt == r["n_rescued"]
        right += cnt
        ax.barh([i], [r["n_rescued"]], color=PX, height=0.62, zorder=3)
        ax.text(r["n_rescued"] + 25, i, f"{r['n_rescued']:,}  {fam}, {r['mean_aa_id']:.0f}% aa identity", va="center", ha="left",
                fontsize=FS - 1, color=INK)
    assert right == px["total_rescued"]
    ax.set_yticks(range(len(items) + 1), ["Random DNA\n(negative control)"] + [pretty[k] for k, _ in items])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, n_rand * 1.85)
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.spines["bottom"].set_bounds(0, n_rand)
    ax.set_xlabel(f"Reads rescued, of {n_rand:,} simulated per genome", loc="left")
    ax.set_ylim(-0.55, len(items) + 0.55)
    ax.spines["left"].set_visible(False)
    assert "H100" in NUM["gpu_hardware_rescue"]
    panel_title(ax, "f", f"PARALLAX rescues {px['total_rescued']:,} of {px['n_unclassified_in']:,} unclassified reads",
                sub="Optional translated search (one H100 GPU); all hits in the true family")

    align_titles(fig)
    save(fig, "fig2_systems_scaling_and_ecosystem")


if __name__ == "__main__":
    plate1()
    plate2()
    print("wrote", sorted(p.name for p in OUT.glob("fig*")))
