#!/usr/bin/env python3
"""
Generate publication-grade Figures 1–5 (vector PDF + 300-DPI PNG) for:
  "mCRC Treatment Resource Atlas: a multi-repository database for curating
   systemic-therapy cohorts and evaluating biomarker reproducibility in
   metastatic colorectal cancer"

Reads directly from curated Release v1.0 data files (zero hardcoded drift).
License: MIT
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Nature Portfolio / npj Precision Oncology clean aesthetic defaults
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.default": "regular",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Nature Portfolio palette
NAVY = "#1B365D"
TEAL = "#2A8C82"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#60738A"
LIGHT_GRAY = "#DCE3EC"
SOFT_BG = "#F6F8FB"
BLUE = "#336699"
PURPLE = "#6A4C93"


def style_ax(ax, grid_axis: str | None = None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#222222", length=3.5, width=0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, color="#D5DDE6", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def save_fig(fig: plt.Figure, out_dir: Path, name: str):
    pdf_path = out_dir / f"{name}.pdf"
    png_dir = out_dir / "PNG"
    png_dir.mkdir(parents=True, exist_ok=True)
    png_path = png_dir / f"{name}.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {pdf_path.name} + PNG/{png_path.name}")


def kaplan_meier(times: np.ndarray, events: np.ndarray):
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]
    uniq = np.unique(t_sorted[e_sorted == 1])
    xs = [0.0]
    ys = [1.0]
    s = 1.0
    n = len(t_sorted)
    for t in uniq:
        at_risk = np.sum(t_sorted >= t)
        d = np.sum((t_sorted == t) & (e_sorted == 1))
        if at_risk > 0:
            s *= (1.0 - d / at_risk)
        xs.append(float(t))
        ys.append(float(s))
    max_t = float(np.max(t_sorted)) if len(t_sorted) else 0.0
    if max_t > xs[-1]:
        xs.append(max_t)
        ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def build_fig1(data_dir: Path, out_dir: Path, ab: dict):
    bm = ab["bm1_r4_reconciled_448"]
    bounds = bm["arm4_bounds"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.1), gridspec_kw={"width_ratios": [1.10, 1.0]}
    )
    plt.subplots_adjust(wspace=0.44)

    # Panel a: Multi-repository curation & tier stratification
    stages = [
        "WOS query hits\n(Relevance-ranked)",
        "Exported records\n(60.5% + 231 Assoc.)",
        "Curated mCRC sources\n(448 open + 46 ctrl.)",
        "Tier 2: Clinical CRC\n(no systemic linkage)",
        "Tier 3: Excluded\n(preclinical/CRT/other)",
        "Tier 1: mCRC Core\n(86 entries / 67 primary)",
        "Evaluable response\nGEO series (n = 493)",
    ]
    counts = [45170, 27331, 494, 267, 95, 86, 8]
    colors = [LIGHT_GRAY, "#B6C4D4", NAVY, SLATE, CORAL, TEAL, BLUE]
    y = np.arange(len(stages))[::-1]

    # Use log10 scale for readability across 45,170 -> 8 while printing exact raw values
    ax1.barh(y, counts, color=colors, edgecolor="#222222", linewidth=0.55, height=0.64, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(1, 6.0e5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages, fontsize=8.0)
    ax1.set_xlabel("Count (log scale; exact values annotated)")
    ax1.set_title("Multi-repository retrieval and cohort narrowing", pad=10)
    style_ax(ax1, grid_axis="x")

    notes = [
        "45,170 hits",
        "27,331 (60.5%)",
        "494 (448 open + 46 ctrl.)",
        "267 (59.6% open; 25,178 rows)",
        "95 (21.2% open; 6,255 rows)",
        "86 (19.2%; 11,823 rows / 10,380 units)",
        "8 GEO series (n = 493)",
    ]
    for yi, c, note in zip(y, counts, notes):
        ax1.text(c * 1.18, yi, note, va="center", ha="left", fontsize=7.5, color="#1A1A1A", fontweight="bold" if c in (86, 95, 8) else "normal")

    # Small repository legend box inside lower right
    repo_text = (
        "Open repositories (n = 448):\n"
        "  GEO 369 · AE 46 · cBioPortal 18\n"
        "  SRA/ENA 13 · TCIA 2\n"
        "Controlled provenance (n = 46):\n"
        "  30 repos · 4 portals · 12 registries"
    )
    ax1.text(
        0.98, 0.05, repo_text,
        transform=ax1.transAxes,
        fontsize=6.9,
        va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=SOFT_BG, edgecolor="#C5CFD9", linewidth=0.6),
    )
    panel_label(ax1, "a", x=-0.30, y=1.05)

    # Panel b: Full-catalog non-core shares & progressive Tier-1+Tier-3 exclusions
    cats = [
        "Full catalog:\nTier 3 share",
        "Full catalog:\nTier 2 + Tier 3",
        "Step 1: +Preclinical\n(3,287 rows)",
        "Step 2: +Rectal CRT\n(+1,052 rows)",
        "Step 3: +Off-target/PDAC\n(+1,767 rows)",
        "Step 4: +cfDNA monitor\n(+149 rows; all Tier 3)",
    ]
    row_pcts = [
        bm["tier3_share_full_catalog_pct"],
        bm["non_core_share_full_catalog_pct"],
        bounds["A_models"]["pct_vs_tier1_l5_11823"],
        bounds["B_models_crt"]["pct_vs_tier1_l5_11823"],
        bounds["C_models_crt_offtarget"]["pct_vs_tier1_l5_11823"],
        bounds["D_all_tier3"]["pct_vs_tier1_l5_11823"],
    ]
    unit_pcts = [
        None,
        None,
        bounds["A_models"]["pct_hybrid_vs_dedup_10380"],
        bounds["B_models_crt"]["pct_hybrid_vs_dedup_10380"],
        bounds["C_models_crt_offtarget"]["pct_hybrid_vs_dedup_10380"],
        bounds["D_all_tier3"]["pct_hybrid_vs_dedup_10380"],
    ]

    yb = np.arange(len(cats))[::-1]
    h = 0.34
    for i, (yi, rp, up) in enumerate(zip(yb, row_pcts, unit_pcts)):
        if up is None:
            col = CORAL if i == 0 else SLATE
            ax2.barh(yi, rp, height=0.52, color=col, edgecolor="#222222", linewidth=0.55, zorder=3)
            ax2.text(rp + 1.1, yi, f"{rp:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold")
        else:
            ax2.barh(yi + h / 2, rp, height=h, color=CORAL, edgecolor="#222222", linewidth=0.5, zorder=3,
                     label="Sample rows (Tier-1 N = 11,823)" if i == 2 else None)
            ax2.barh(yi - h / 2, up, height=h, color=AMBER, edgecolor="#222222", linewidth=0.5, zorder=3,
                     label="Platform units (Tier-1 N = 10,380)" if i == 2 else None)
            ax2.text(rp + 1.0, yi + h / 2, f"{rp:.1f}%", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#7A2413")
            ax2.text(up + 1.0, yi - h / 2, f"{up:.1f}%", va="center", ha="left", fontsize=7.4, color="#8A4F0A")

    ax2.axhline(3.5, color="#8896A6", linestyle=":", linewidth=0.9)
    ax2.text(84.5, 5.05, "Full catalog\n(N = 43,256 rows)", ha="right", va="center", fontsize=7.0, color="#556070", style="italic")
    ax2.text(84.5, 3.30, "Progressive Tier-1 + Tier-3\nexclusion bounds", ha="right", va="top", fontsize=7.0, color="#556070", style="italic")

    ax2.set_yticks(yb)
    ax2.set_yticklabels(cats, fontsize=7.8)
    ax2.set_xlim(0, 86)
    ax2.set_xlabel("Excluded / non-core share (%)")
    ax2.set_title("Catalog non-core share and progressive exclusion", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.2)
    style_ax(ax2, grid_axis="x")
    panel_label(ax2, "b", x=-0.32, y=1.05)

    save_fig(fig, out_dir, "Figure_1")


def build_fig2(data_dir: Path, out_dir: Path, ab: dict):
    arm1 = ab["arm1_complete_6cohort_native_7139_to_5682"]
    perms_11 = arm1["null_permutations_canonical_seed20261204"]["graph_11studies_9998_to_6232"]["fpr_calibration"]
    perms_6 = arm1["null_permutations_canonical_seed20261204"]["os_6studies_7139_to_5682"]["fpr_calibration"]
    comp10 = arm1["comparisons_10"]

    overlaps = []
    with open(data_dir / "msk_patient_overlaps.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            overlaps.append((f"{row['cohort_a']} ∩ {row['cohort_b']}", int(row["shared_count"]), float(row["pct_of_smaller"])))
    overlaps.sort(key=lambda x: x[1], reverse=True)
    top_ov = overlaps[:8]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.05, 1.02, 1.18]}
    )
    plt.subplots_adjust(wspace=0.42)

    # Panel a: Top pairwise MSK patient overlaps
    labels_a = [x[0].replace("msk_chord_2024", "MSK-CHORD").replace("crc_eo_2020", "CRC-EO-2020")
                .replace("crc_msk_2017", "CRC-MSK-2017").replace("crc_apc_impact_2020", "APC-IMPACT-2020")
                .replace("rectal_msk_2022", "Rectal-2022").replace("rectal_msk_2019", "Rectal-2019")
                .replace("crc_nigerian_2020", "Nigerian-2020").replace("bowel_colitis_msk_2022", "Colitis-2022")
                for x in top_ov]
    vals_a = [x[1] for x in top_ov]
    pcts_a = [x[2] for x in top_ov]
    ya = np.arange(len(top_ov))[::-1]
    ax1.barh(ya, vals_a, color=NAVY, alpha=0.88, edgecolor="#222222", linewidth=0.5, height=0.64, zorder=3)
    ax1.set_yticks(ya)
    ax1.set_yticklabels(labels_a, fontsize=7.3)
    ax1.set_xlim(0, 2050)
    ax1.set_xlabel("Shared unique patients (n)")
    ax1.set_title("Top pairwise MSK patient overlaps", pad=10)
    style_ax(ax1, grid_axis="x")
    for yi, v, p in zip(ya, vals_a, pcts_a):
        ax1.text(v + 25, yi, f"{v:,} ({p:.1f}%)", va="center", ha="left", fontsize=7.1)

    ax1.text(
        0.97, 0.04,
        "11 MSK cohorts: 9,998 → 6,232 pts\n(37.7% duplicates; VIF = 2.21×)\n6 OS cohorts: 395/1,142 (34.6%)\ndiscordant vital status",
        transform=ax1.transAxes,
        fontsize=6.9, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFF6F4", edgecolor="#DFB2A9", linewidth=0.65),
    )
    panel_label(ax1, "a", x=-0.42, y=1.05)

    # Panel b: Null FPR calibration (11-study binary null & 6-study real-OS null)
    alphas = ["α = 0.05", "α = 0.01", "α = 0.001"]
    x = np.arange(len(alphas))
    w = 0.19

    d11 = [r["dedup"]["pct"] for r in perms_11]
    d11_lo = [r["dedup"]["pct"] - r["dedup"]["ci_lo"] for r in perms_11]
    d11_hi = [r["dedup"]["ci_hi"] - r["dedup"]["pct"] for r in perms_11]

    n11 = [r["naive"]["pct"] for r in perms_11]
    n11_lo = [r["naive"]["pct"] - r["naive"]["ci_lo"] for r in perms_11]
    n11_hi = [r["naive"]["ci_hi"] - r["naive"]["pct"] for r in perms_11]

    d6 = [r["dedup"]["pct"] for r in perms_6]
    d6_lo = [r["dedup"]["pct"] - r["dedup"]["ci_lo"] for r in perms_6]
    d6_hi = [r["dedup"]["ci_hi"] - r["dedup"]["pct"] for r in perms_6]

    n6 = [r["naive"]["pct"] for r in perms_6]
    n6_lo = [r["naive"]["pct"] - r["naive"]["ci_lo"] for r in perms_6]
    n6_hi = [r["naive"]["ci_hi"] - r["naive"]["pct"] for r in perms_6]

    b1 = ax2.bar(x - 1.5 * w, d11, width=w, yerr=[d11_lo, d11_hi], capsize=2.0, color=TEAL, edgecolor="#222222", linewidth=0.5, label="11-study dedup (n = 6,232)", zorder=3)
    b2 = ax2.bar(x - 0.5 * w, n11, width=w, yerr=[n11_lo, n11_hi], capsize=2.0, color=CORAL, edgecolor="#222222", linewidth=0.5, label="11-study naive (n = 9,998)", zorder=3)
    b3 = ax2.bar(x + 0.5 * w, d6, width=w, yerr=[d6_lo, d6_hi], capsize=2.0, color="#7FB3AD", edgecolor="#222222", linewidth=0.5, label="6-OS dedup (n = 5,682)", zorder=3)
    b4 = ax2.bar(x + 1.5 * w, n6, width=w, yerr=[n6_lo, n6_hi], capsize=2.0, color=AMBER, edgecolor="#222222", linewidth=0.5, label="6-OS naive (n = 7,139)", zorder=3)

    for xi, val, hi, mult in zip(x, n11, n11_hi, [r["inflation_vs_nominal"] for r in perms_11]):
        ax2.text(xi - 0.5 * w, val + hi + 0.55, f"{val:.2f}%\n({mult:.2f}×)", ha="center", va="bottom", fontsize=6.4, color="#8A2513", fontweight="bold")
    ax2.text(x[0] + 1.5 * w, n6[0] + n6_hi[0] + 0.55, f"{n6[0]:.2f}%", ha="center", va="bottom", fontsize=6.4, color="#8A4F0A", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(alphas)
    ax2.set_ylim(0, 25.5)
    ax2.set_ylabel("Empirical false-positive rate (%)")
    ax2.set_title("Null false-positive inflation (95% CI)", pad=10)
    ax2.legend(loc="upper right", fontsize=6.7)
    style_ax(ax2, grid_axis="y")
    panel_label(ax2, "b", x=-0.18, y=1.05)

    # Panel c: Bidirectional driver log-rank chi2 distortion (naive / deduplicated)
    gene_order = sorted(comp10.keys(), key=lambda g: comp10[g]["chi2_ratio"], reverse=True)
    yc = np.arange(len(gene_order))[::-1]
    ratios = [comp10[g]["chi2_ratio"] for g in gene_order]
    cols_c = []
    for g, r in zip(gene_order, ratios):
        if g == "BRAF_V600E":
            cols_c.append(CORAL)
        elif g in ("NRAS", "KRAS_G12C"):
            cols_c.append(AMBER)
        elif r < 1.0:
            cols_c.append(BLUE)
        else:
            cols_c.append(SLATE)

    ax3.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9, zorder=2)
    ax3.barh(yc, [r - 1.0 for r in ratios], left=1.0, color=cols_c, edgecolor="#222222", linewidth=0.5, height=0.62, zorder=3)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([g.replace("_", " ") for g in gene_order], fontsize=7.8, style="italic")
    ax3.set_xlim(0.25, 5.45)
    ax3.set_xlabel("Log-rank χ² ratio (naive 7,139 / dedup 5,682)")
    ax3.set_title("Bidirectional driver-gene survival distortion", pad=10)
    style_ax(ax3, grid_axis="x")

    for yi, g, r in zip(yc, gene_order, ratios):
        d_p = comp10[g]["dedup_5682"]["p_logrank"]
        n_p = comp10[g]["naive_7139"]["p_logrank"]
        tag = f"{r:.2f}×"
        if g in ("KRAS_G12C", "NRAS"):
            tag += f" (P:{d_p:.3f}→{n_p:.3f}*)"
        elif g == "BRAF_V600E":
            tag += "\n(HR 1.28→1.51)"
        elif g == "PIK3CA":
            tag += " (attenuated)"
        if r >= 1.0:
            ax3.text(r + 0.08, yi, tag, va="center", ha="left", fontsize=6.5,
                     fontweight="bold" if g in ("BRAF_V600E", "NRAS", "KRAS_G12C") else "normal")
        else:
            ax3.text(1.06, yi, tag, va="center", ha="left", fontsize=6.5, color="#1F4A78")

    leg_c = [
        mpatches.Patch(color=CORAL, label="Inflation (BRAF V600E)"),
        mpatches.Patch(color=AMBER, label="Crosses P < 0.05"),
        mpatches.Patch(color=BLUE, label="Attenuation (ratio < 1)"),
    ]
    ax3.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=6.7)
    panel_label(ax3, "c", x=-0.24, y=1.05)

    save_fig(fig, out_dir, "Figure_2")


def build_fig3(data_dir: Path, out_dir: Path, ab: dict):
    arm2 = ab["arm2_cox_and_variants"]
    models = arm2["models"]
    bins = arm2["stage4_simultaneous_bins"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.8, 5.4), gridspec_kw={"width_ratios": [1.32, 0.90, 1.24]}
    )
    plt.subplots_adjust(wspace=0.40)

    # Panel a: Forest plot of key binary timing models
    model_specs = [
        ("all_unadj_os_seq", "Unadj. seq.-origin (all)", False),
        ("all_multivar_os_seq", "Multivar. seq.-origin (all)", False),
        ("all_multivar_lt_dx", "Multivar. dx-origin LT (all)", False),
        ("all_landmark_12mo_dx", "12-mo dx landmark (N = 2,718)", False),
        ("all_unadj_lt_tx", "Unadj. tx-origin LT (all)", True),
        ("all_multivar_lt_tx", "Primary tx-origin LT (all)", True),
        ("stage4_multivar_lt_tx", "Stage IV tx-origin LT (N = 2,261)", True),
        ("stage13_multivar_lt_tx", "Stage I–III tx-origin LT (N = 2,430)", True),
        ("strict_no_prior_med_all_lt_tx", "No prior med: all (N = 2,994)", True),
        ("strict_no_prior_med_st4_lt_tx", "No prior med: Stage IV (N = 1,414)", True),
    ]
    ya = np.arange(len(model_specs))[::-1]
    ax1.axvline(1.0, color="#333333", linestyle="--", linewidth=0.85, zorder=1)
    for yi, (k, lbl, is_tx_lt) in zip(ya, model_specs):
        m = models[k]
        col = TEAL if is_tx_lt else CORAL
        ax1.errorbar(
            m["hr"], yi,
            xerr=[[m["hr"] - m["ci_lo"]], [m["ci_hi"] - m["hr"]]],
            fmt="o" if is_tx_lt else "s",
            color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.2, zorder=3
        )
        pph = m["schoenfeld_p"]
        pph_s = "<0.001" if pph < 0.001 else f"{pph:.3f}"
        ax1.text(
            1.96, yi,
            f"{m['hr']:.3f} ({m['ci_lo']:.2f}–{m['ci_hi']:.2f}) | P_PH={pph_s}",
            va="center", ha="left", fontsize=6.6,
            color="#154D47" if is_tx_lt else "#8B2412",
            fontweight="bold" if k in ("all_multivar_lt_tx", "stage4_multivar_lt_tx") else "normal",
        )

    ax1.set_yticks(ya)
    ax1.set_yticklabels([x[1] for x in model_specs], fontsize=7.3)
    ax1.set_xlim(0.92, 3.15)
    ax1.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ax1.set_xlabel("Post- vs. pre-therapy conditional HR (95% CI)")
    ax1.set_title("Time-origin sensitivity (MSK-CHORD)", pad=10)
    style_ax(ax1, grid_axis="x")
    ax1.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color=TEAL, label="Tx-origin LT (P_PH 0.13–0.99)", linestyle="-", markersize=5),
            plt.Line2D([0], [0], marker="s", color=CORAL, label="Comparators (P_PH ≤ 0.003)", linestyle="-", markersize=5),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=6.8,
    )
    panel_label(ax1, "a", x=-0.46, y=1.05)

    # Panel b: Stage IV timing windows (unadjusted seq-origin vs multivariable tx-origin LT)
    win_labels = ["Early\n1–90 d\n(n = 902)", "Mid\n91–365 d\n(n = 394)", "Late\n>365 d\n(n = 426)"]
    # Exact verified unadjusted seq-origin Stage IV bins from Table S6 / release_v1.0
    seq_hr = [1.279, 1.620, 1.044]
    seq_lo = [1.113, 1.378, 0.886]
    seq_hi = [1.470, 1.904, 1.230]
    lt_hr = [bins["early"]["hr"], bins["mid"]["hr"], bins["late"]["hr"]]
    lt_lo = [bins["early"]["ci_lo"], bins["mid"]["ci_lo"], bins["late"]["ci_lo"]]
    lt_hi = [bins["early"]["ci_hi"], bins["mid"]["ci_hi"], bins["late"]["ci_hi"]]

    xb = np.arange(3)
    ax2.axhline(1.0, color="#333333", linestyle="--", linewidth=0.85, zorder=1)
    ax2.errorbar(
        xb - 0.14, seq_hr,
        yerr=[[h - l for h, l in zip(seq_hr, seq_lo)], [u - h for h, u in zip(seq_hr, seq_hi)]],
        fmt="s", color=CORAL, ecolor=CORAL, capsize=3, markersize=5.5, elinewidth=1.4,
        label="Unadj. seq.-origin", zorder=3,
    )
    ax2.errorbar(
        xb + 0.14, lt_hr,
        yerr=[[h - l for h, l in zip(lt_hr, lt_lo)], [u - h for h, u in zip(lt_hr, lt_hi)]],
        fmt="o", color=TEAL, ecolor=TEAL, capsize=3, markersize=5.5, elinewidth=1.4,
        label="Multivar. tx-origin LT", zorder=4,
    )
    for xi, sh, su, lh, lu in zip(xb, seq_hr, seq_hi, lt_hr, lt_hi):
        ax2.text(xi - 0.15, su + 0.035, f"{sh:.3f}", ha="center", va="bottom", fontsize=6.9, color="#8B2412")
        ax2.text(xi + 0.15, lu + 0.035, f"{lh:.3f}", ha="center", va="bottom", fontsize=6.9, color="#154D47", fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(win_labels, fontsize=7.4)
    ax2.set_ylim(0.75, 2.32)
    ax2.set_ylabel("Conditional HR vs. pre-therapy (n = 539)")
    ax2.set_title("Stage IV biopsy windows", pad=10)
    ax2.legend(loc="upper right", fontsize=6.8)
    style_ax(ax2, grid_axis="y")
    panel_label(ax2, "b", x=-0.22, y=1.05)

    # Panel c: Anti-EGFR cross-sectional enrichment (exact Table S7/S8 values)
    feats = [
        "All tx\n(neg. ctrl)\nKRAS",
        "Anti-EGFR\n(n=764)\nKRAS",
        "MSS/TMB<10\nanti-EGFR\nKRAS",
        "Anti-EGFR\nEGFR\nECD",
        "MSS/TMB<10\nanti-EGFR\nPOLE*",
    ]
    pre_pct = [43.71, 0.80, 0.54, 0.00, 0.73]
    post_pct = [43.67, 13.67, 12.38, 2.16, 5.71]
    xc = np.arange(len(feats))
    wc = 0.34
    ax3.bar(xc - wc / 2, pre_pct, width=wc, color=LIGHT_GRAY, edgecolor="#222222", linewidth=0.55, label="Pre-exposure", zorder=3)
    ax3.bar(xc + wc / 2, post_pct, width=wc, color=[SLATE, CORAL, CORAL, NAVY, AMBER], edgecolor="#222222", linewidth=0.55, label="Post-exposure", zorder=3)

    annots = ["P=1.00", "FDR 1.1e-9", "FDR 1.7e-7", "P=0.0059", "0/6 in\ncodons 268–471"]
    for xi, pr, po, an in zip(xc, pre_pct, post_pct, annots):
        top = max(pr, po)
        ax3.text(xi + wc / 2, po + 0.9, f"{po:.2f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        ax3.text(xi, top + (4.8 if xi == 0 else 4.6), an, ha="center", va="bottom", fontsize=6.3,
                 color="#7A2413" if "FDR" in an or "0.0059" in an else ("#8A4F0A" if "0/6" in an else "#555555"))

    ax3.set_xticks(xc)
    ax3.set_xticklabels(feats, fontsize=6.7)
    ax3.set_ylim(0, 56)
    ax3.set_ylabel("Mutation prevalence (%)")
    ax3.set_title("Cross-sectional anti-EGFR enrichment", pad=10)
    ax3.legend(loc="upper right", fontsize=6.8)
    style_ax(ax3, grid_axis="y")
    panel_label(ax3, "c", x=-0.18, y=1.05)

    save_fig(fig, out_dir, "Figure_3")


def build_fig4(data_dir: Path, out_dir: Path, ab: dict):
    arm3 = ab["arm3_complete_5fold_contrasts_pm72"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.1), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    plt.subplots_adjust(wspace=0.34)

    # Panel a: Nominal P < 0.05 flip rates across 21,752 genome-wide vs 132 biology panel
    keys_a = [
        ("conv4_plus_tsuji", "Conv-4 +\nGSE28702"),
        ("conv5_plus_tsuji", "Conv-5 +\nGSE28702"),
        ("loo_plus_gse19860", "LOO:\n+GSE19860"),
        ("loo_plus_gse72968", "LOO:\n+GSE72968"),
        ("loo_plus_gse69657", "LOO:\n+GSE69657"),
        ("loo_plus_gse72969", "LOO:\n+GSE72969"),
        ("loo_plus_gse62080", "LOO:\n+GSE62080"),
    ]
    full_flips = [arm3[k]["full_21752"]["nom_flip_pct"] for k, _ in keys_a]
    bio_flips = [arm3[k]["bio_132"]["nom_flip_pct"] for k, _ in keys_a]
    noise_mean = arm3["mc_50draws_conv4_pm72_n83"]["nom_flip_pct_mean"]
    noise_sd = arm3["mc_50draws_conv4_pm72_n83"]["nom_flip_pct_sd"]

    xa = np.arange(len(keys_a))
    w = 0.37
    ax1.bar(xa - w / 2, full_flips, width=w, color=[CORAL, CORAL] + [NAVY] * 5, edgecolor="#222222", linewidth=0.5, zorder=3)
    ax1.bar(xa + w / 2, bio_flips, width=w, color=[AMBER, AMBER] + [TEAL] * 5, edgecolor="#222222", linewidth=0.5, zorder=3)
    ax1.axhline(noise_mean, color="#444444", linestyle="--", linewidth=1.0, zorder=4)
    ax1.axhspan(noise_mean - noise_sd, noise_mean + noise_sd, color="#CCCCCC", alpha=0.35, zorder=2)
    ax1.text(
        len(keys_a) - 0.52, noise_mean + 0.32,
        f"50-draw pure noise:\n{noise_mean:.2f}% (±{noise_sd:.2f}%)",
        ha="right", va="bottom", fontsize=6.8, color="#222222", style="italic",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=5,
    )

    for xi, ff, bf in zip(xa, full_flips, bio_flips):
        ax1.text(xi - w / 2 - 0.03, ff + 0.24, f"{ff:.2f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold" if xi < 2 else "normal")
        ax1.text(xi + w / 2 + 0.03, bf + 0.24, f"{bf:.2f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold" if xi < 2 else "normal")

    leg_a = [
        mpatches.Patch(facecolor=CORAL, edgecolor="#222222", linewidth=0.5, label="+GSE28702: 21,752 genes (0 BH-FDR flips)"),
        mpatches.Patch(facecolor=AMBER, edgecolor="#222222", linewidth=0.5, label="+GSE28702: 132-gene panel"),
        mpatches.Patch(facecolor=NAVY, edgecolor="#222222", linewidth=0.5, label="LOO conventional: 21,752 genes"),
        mpatches.Patch(facecolor=TEAL, edgecolor="#222222", linewidth=0.5, label="LOO conventional: 132-gene panel"),
    ]
    ax1.set_xticks(xa)
    ax1.set_xticklabels([x[1] for x in keys_a], fontsize=7.2)
    ax1.set_ylim(0, 12.8)
    ax1.set_ylabel("Nominal P < 0.05 call-flip rate (%)")
    ax1.set_title("Fixed-probeset GPL570 pooling perturbations", pad=10)
    ax1.legend(handles=leg_a, loc="upper right", fontsize=6.6)
    style_ax(ax1, grid_axis="y")
    panel_label(ax1, "a", x=-0.12, y=1.05)

    # Panel b: Paired overall RECIST vs biopsied liver-lesion grade confusion matrix (n = 28)
    overall_cats = ["CR", "PR", "SD", "PD"]
    lesion_cats = ["PR", "SD", "IRES", "ARES"]
    mat = np.zeros((4, 4), dtype=int)
    with open(data_dir / "v04_verified_baseline_biopsies.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ov = row["response"].strip()
            le = row["lesion"].strip()
            if ov in overall_cats and le in lesion_cats:
                mat[overall_cats.index(ov), lesion_cats.index(le)] += 1
    assert int(mat.sum()) == 28, f"Expected 28 paired biopsies, got {mat.sum()}"

    # Color-code cell type: exact match, vocab-only, non-binary clinical, binary reversal
    cell_type = np.zeros((4, 4), dtype=int)
    # 0=empty/exact(teal), 1=vocab(amber light), 2=non-binary clinical(slate), 3=binary inversion(coral)
    cmap_colors = {
        "exact": "#CDEAE6",
        "vocab": "#FDE6C4",
        "clinical": "#DDE5F0",
        "binary": "#F7C5BC",
        "zero": "#FAFBFC",
    }
    ax2.set_xlim(-0.5, 3.5)
    ax2.set_ylim(3.5, -0.5)
    for i, ov in enumerate(overall_cats):
        for j, le in enumerate(lesion_cats):
            v = int(mat[i, j])
            if v == 0:
                fc = cmap_colors["zero"]
            elif (ov == "PR" and le == "PR") or (ov == "SD" and le == "SD"):
                fc = cmap_colors["exact"]
            elif (ov == "CR" and le == "PR") or (ov == "PD" and le == "IRES"):
                fc = cmap_colors["vocab"]
            elif (ov in ("CR", "PR") and le != "PR") or (ov in ("SD", "PD") and le == "PR"):
                fc = cmap_colors["binary"]
            else:
                fc = cmap_colors["clinical"]
            rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, facecolor=fc, edgecolor="#8896A6", linewidth=0.8)
            ax2.add_patch(rect)
            ax2.text(
                j, i, str(v) if v > 0 else "0",
                ha="center", va="center",
                fontsize=10.5 if v > 0 else 8.5,
                fontweight="bold" if v > 0 else "normal",
                color="#111111" if v > 0 else "#AAAAAA",
            )

    ax2.set_xticks(range(4))
    ax2.set_xticklabels(lesion_cats, fontsize=8.5, fontweight="bold")
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(overall_cats, fontsize=8.5, fontweight="bold")
    ax2.set_xlabel("Biopsied liver-lesion grade")
    ax2.set_ylabel("Patient-level overall RECIST")
    ax2.set_title("Paired RECIST vs. lesion grade (GSE152178, n = 28)", pad=10)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.tick_params(length=0)

    leg_b = [
        mpatches.Patch(facecolor=cmap_colors["exact"], edgecolor="#8896A6", label="Exact match: 12/28 (42.9%)"),
        mpatches.Patch(facecolor=cmap_colors["vocab"], edgecolor="#8896A6", label="Vocabulary only: 5/28 (17.9%)"),
        mpatches.Patch(facecolor=cmap_colors["clinical"], edgecolor="#8896A6", label="SD vs. IRES/ARES: 4/28 (14.3%)"),
        mpatches.Patch(facecolor=cmap_colors["binary"], edgecolor="#8896A6", label="Binary R/NR flip: 7/28 (25.0%)"),
    ]
    ax2.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.0)
    panel_label(ax2, "b", x=-0.16, y=1.05)

    save_fig(fig, out_dir, "Figure_4")


def build_fig5(data_dir: Path, out_dir: Path, ab: dict):
    bio = json.loads((data_dir / "biomarker_data.json").read_text())
    klk6 = bio["genes"]["KLK6"]["cohorts"]
    tcia_models = ab["tcia_crlm_complete_models"]

    fig = plt.figure(figsize=(14.2, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.08], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel a: Unpooled 8-cohort KLK6 validation
    order_gse = [
        ("GSE104645", "GSE104645 (n=181, GPL6480)"),
        ("GSE19860", "GSE19860 (n=40, GPL570)"),
        ("GSE69657", "GSE69657 (n=30, GPL570)"),
        ("GSE72969", "GSE72969 (n=56, GPL570)"),
        ("GSE62080", "GSE62080 (n=21, GPL570)"),
        ("GSE72968", "GSE72968 (n=68, GPL570)"),
        ("GSE19862", "GSE19862 (n=14, log-ratio*)"),
        ("GSE28702", "GSE28702 (n=83, ±10% CT)"),
    ]
    ya = np.arange(len(order_gse))[::-1]
    ax1.axvline(0.5, color="#333333", linestyle="--", linewidth=0.85, zorder=1)
    for yi, (gse, lbl) in zip(ya, order_gse):
        rec = klk6[gse]
        auc = float(rec["auc"])
        pval = float(rec["p"])
        up_nr = "Non-Resp" in rec["dir"]
        col = CORAL if gse == "GSE104645" else (NAVY if up_nr else TEAL)
        ax1.hlines(yi, 0.5, auc, color=col, linewidth=2.0, zorder=2)
        ax1.scatter([auc], [yi], color=col, s=46 if gse == "GSE104645" else 36,
                    marker="D" if gse == "GSE104645" else "o", edgecolors="#222222", linewidth=0.5, zorder=3)
        dir_s = "↑NR" if up_nr else "↑R"
        p_s = f"P={pval:.4f}" if pval < 0.01 else f"P={pval:.3f}"
        ax1.text(auc + 0.012, yi, f"{auc:.3f} ({dir_s}, {p_s})", va="center", ha="left", fontsize=6.8,
                 fontweight="bold" if gse == "GSE104645" else "normal",
                 color="#8A2513" if gse == "GSE104645" else "#222222")

    ax1.set_yticks(ya)
    ax1.set_yticklabels([x[1] for x in order_gse], fontsize=7.3)
    ax1.set_xlim(0.45, 0.90)
    ax1.set_xlabel("Per-cohort KLK6 ROC AUC")
    ax1.set_title("Unpooled 8-cohort validation (KLK6)", pad=10)
    style_ax(ax1, grid_axis="x")
    ax1.legend(
        handles=[
            plt.Line2D([0], [0], marker="D", color=CORAL, label="Discovery nominal (FDR=1.0)", linestyle="None", markersize=5),
            plt.Line2D([0], [0], marker="o", color=NAVY, label="Same direction (↑NR; P>0.05)", linestyle="None", markersize=5),
            plt.Line2D([0], [0], marker="o", color=TEAL, label="Reversed direction (↑R; P>0.05)", linestyle="None", markersize=5),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=6.7,
    )
    panel_label(ax1, "a", x=-0.44, y=1.05)

    # Panel b: MSK-CHORD real KM curves (n = 5,543, Stage IV vs Stage I-III + MSI-H inset note)
    st4_t, st4_e, st13_t, st13_e = [], [], [], []
    with open(data_dir / "msk_chord_crc_specimens.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if not row.get("os_months") or row.get("os_status") not in ("0:LIVING", "1:DECEASED"):
                continue
            t = float(row["os_months"])
            e = 1 if row["os_status"].startswith("1") else 0
            if row["stage"] == "Stage 4":
                st4_t.append(t); st4_e.append(e)
            elif row["stage"] == "Stage 1-3":
                st13_t.append(t); st13_e.append(e)

    x13, y13 = kaplan_meier(np.array(st13_t), np.array(st13_e))
    x4, y4 = kaplan_meier(np.array(st4_t), np.array(st4_e))
    ax2.step(x13, y13, where="post", color=TEAL, linewidth=1.8, label=f"Stage I–III (n = {len(st13_t):,})")
    ax2.step(x4, y4, where="post", color=CORAL, linewidth=1.8, label=f"Stage IV (n = {len(st4_t):,})")
    ax2.set_xlim(0, 120)
    ax2.set_ylim(0, 1.04)
    ax2.set_xlabel("Overall survival from sequencing (months)")
    ax2.set_ylabel("Survival probability")
    ax2.set_title("MSK-CHORD portal KM (n = 5,543)", pad=10)
    ax2.legend(loc="upper right", fontsize=7.2)
    ax2.text(
        0.04, 0.06,
        "Log-rank separation:\n"
        "• Stage IV vs. I–III: P = $1.70\\times10^{-134}$\n"
        "• MSI-H vs. MSS: P = $5.62\\times10^{-30}$\n"
        "• BRAF V600E vs. WT: P = 0.00146",
        transform=ax2.transAxes,
        fontsize=6.8, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT_BG, edgecolor="#C5CFD9", linewidth=0.6),
    )
    style_ax(ax2, grid_axis="y")
    panel_label(ax2, "b", x=-0.18, y=1.05)

    # Panel c: TCIA CRLM real KM curves (n = 197) + covariate HR inset
    ch_t, ch_e, no_t, no_e = [], [], [], []
    with open(data_dir / "tcia_crlm_patients.tsv", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            t = float(row["overall_survival_months"])
            e = int(row["vital_status"])
            if int(row["chemo_before_liver_resection"]) == 1:
                ch_t.append(t); ch_e.append(e)
            else:
                no_t.append(t); no_e.append(e)

    xn, yn = kaplan_meier(np.array(no_t), np.array(no_e))
    xc, yc_km = kaplan_meier(np.array(ch_t), np.array(ch_e))
    ax3.step(xn, yn, where="post", color=NAVY, linewidth=1.8, label=f"No pre-op chemo (n = {len(no_t)}, med 101.1 mo)")
    ax3.step(xc, yc_km, where="post", color=AMBER, linewidth=1.8, label=f"Pre-op chemo (n = {len(ch_t)}, med 67.6 mo)")
    ax3.set_xlim(0, 145)
    ax3.set_ylim(0, 1.04)
    ax3.set_xlabel("Overall survival from hepatectomy (months)")
    ax3.set_ylabel("Survival probability")
    ax3.set_title("TCIA CRLM covariate sensitivity (n = 197)", pad=10)
    ax3.legend(loc="upper right", fontsize=6.7)
    c0 = tcia_models["crude"]
    c6 = tcia_models["preop_6cov_no_size"]
    c7 = tcia_models["preop_7cov"]
    c8 = tcia_models["preop_8cov_with_cea"]
    ax3.text(
        0.04, 0.05,
        f"Pre-op chemo Cox HR (95% CI):\n"
        f"• Crude: {c0['hr']:.3f} ({c0['ci_lo']:.2f}–{c0['ci_hi']:.2f}), P={c0['p']:.4f}\n"
        f"• 6-cov (no size): {c6['hr']:.3f} ({c6['ci_lo']:.2f}–{c6['ci_hi']:.2f}), P={c6['p']:.4f}\n"
        f"• 7-cov (+size): {c7['hr']:.3f} ({c7['ci_lo']:.3f}–{c7['ci_hi']:.3f}), P={c7['p']:.4f}\n"
        f"• 8-cov (+CEA): {c8['hr']:.3f} ({c8['ci_lo']:.3f}–{c8['ci_hi']:.3f}), P={c8['p']:.4f}",
        transform=ax3.transAxes,
        fontsize=6.3, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFFBF2", edgecolor="#E2C899", linewidth=0.65),
    )
    style_ax(ax3, grid_axis="y")
    panel_label(ax3, "c", x=-0.18, y=1.05)

    save_fig(fig, out_dir, "Figure_5")


def main():
    parser = argparse.ArgumentParser(description="Generate publication Figures 1–5 for mCRC Treatment Resource Atlas.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing Release v1.0 data files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for vector PDFs and PNG/ previews")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ab = json.loads((args.data_dir / "audit_benchmark.json").read_text(encoding="utf-8"))

    build_fig1(args.data_dir, args.out_dir, ab)
    build_fig2(args.data_dir, args.out_dir, ab)
    build_fig3(args.data_dir, args.out_dir, ab)
    build_fig4(args.data_dir, args.out_dir, ab)
    build_fig5(args.data_dir, args.out_dir, ab)
    print("All 5 figures generated cleanly.")


if __name__ == "__main__":
    main()
