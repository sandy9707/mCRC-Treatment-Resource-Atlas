#!/usr/bin/env python3
"""
Cross-series and within-series expression similarity deduplication audit
deduplication across all 8 evaluable GEO mCRC response cohorts (n = 493 profiles).

Checks:
  1. All 7 Affymetrix GPL570 cohorts (n = 312 evaluable profiles; 21 cohort pairs):
     - Full 54,675-probe within-cohort probe-wise z-score Pearson r
     - Fixed pm72 (21,752 genes) within-cohort gene-wise z-score Pearson r
     - Raw log2 probe-level Pearson r & Spearman rho (for top candidates)
  2. All 8 cohorts incl. Agilent GPL6480 GSE104645 (n = 493; 28 cohort pairs):
     - Shared HGNC gene universe within-cohort gene-wise z-score Pearson r
  3. Within-cohort duplicate scan check (same-GSE sample pairs with z-score r > 0.90)

Saves deterministic JSON summary to the configured output path (--out).
"""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

import os
ROOT = Path(os.environ.get("MCRC_ATLAS_DATA_ROOT", ".")).resolve()
V07 = ROOT / "sections/21_2026-12-04_审计偏倚实证与v0.7升级/public-site-v0.7"
MAT_DIR = Path(os.environ.get("MCRC_GEO_MAT_DIR", str(ROOT / "omics_inputs/geo_matrices")))
OUT_JSON = ROOT / "data/expression_dedup_audit.json"

GPL570 = ["GSE72968", "GSE72969", "GSE28702", "GSE19860", "GSE19862", "GSE62080", "GSE69657"]
LINEAR_MAS5 = {"GSE28702", "GSE19860", "GSE69657"}

# Probe -> gene maps from existing deg tables
pm72 = {r["gene"]: r["probe"] for r in csv.DictReader((V07 / "deg/GSE72968_deg_roc.tsv").open(), delimiter="\t")}
pm104 = {r["gene"]: r["probe"] for r in csv.DictReader((V07 / "deg/GSE104645_deg_roc.tsv").open(), delimiter="\t")}
genes_pm72 = sorted(pm72.keys())
shared_genes_8 = sorted(set(pm72.keys()) & set(pm104.keys()))


def parse_series_matrix(gse: str):
    """Parse GEO series matrix returning sample metadata, GSM IDs, probe IDs, and float matrix."""
    gsms = []
    titles = []
    chars = []
    probes = []
    rows = []
    with gzip.open(MAT_DIR / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip().strip('"') for x in line.rstrip("\n\r").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.rstrip("\n\r").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip().strip('"') for x in line.rstrip("\n\r").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                hdr = [x.strip().strip('"') for x in f.readline().rstrip("\n\r").split("\t")]
                if not gsms:
                    gsms = hdr[1:]
                for ml in f:
                    if ml.startswith("!series_matrix_table_end"):
                        break
                    pts = ml.rstrip("\n\r").split("\t")
                    pid = pts[0].strip().strip('"')
                    vals = [float(x) if x not in ("", "NA", "null", "NULL", "NaN") else np.nan for x in pts[1:]]
                    probes.append(pid)
                    rows.append(vals)
                break
    mat = np.array(rows, dtype=np.float64)
    ns = len(gsms)
    # Exact evaluable label rule matching Release v1.0 pipeline
    y = np.full(ns, -1, dtype=int)
    char_joined = []
    for j in range(ns):
        joined = " | ".join(c[j] for c in chars if j < len(c))
        char_joined.append(joined)
        jl = joined.lower()
        if gse in ("GSE72968", "GSE72969"):
            y[j] = 1 if "response status: R" in joined else (0 if "response status: NR" in joined else -1)
        elif gse == "GSE28702":
            y[j] = 0 if "mfolfox6: non-responder" in jl else (1 if "mfolfox6: responder" in jl else -1)
        elif gse == "GSE19860":
            y[j] = 0 if "FL_Non_responder" in joined else (1 if "FL_Responder" in joined else -1)
        elif gse == "GSE19862":
            y[j] = 0 if "bv_non-responder" in jl or "bv_non_responder" in jl else (1 if "bv_responder" in jl else -1)
        elif gse == "GSE69657":
            y[j] = 0 if "chemoresponse: noresponder" in jl else (1 if "chemoresponse: responder" in jl else -1)
        elif gse == "GSE62080":
            y[j] = 0 if "FOLFIRI R" in joined else (1 if "FOLFIRI S" in joined else -1)
        elif gse == "GSE104645":
            # Okita et al. RECIST Complete/Partial response = R (1), Stable/Progressive disease = NR (0), NE excluded
            if "complete response" in jl or "partial response" in jl:
                y[j] = 1
            elif "stable disease" in jl or "progressive disease" in jl:
                y[j] = 0
    keep = y >= 0
    return {
        "gse": gse,
        "all_n": ns,
        "eval_n": int(np.sum(keep)),
        "gsms": [gsms[j] for j in range(ns) if keep[j]],
        "titles": [titles[j] if j < len(titles) else "" for j in range(ns) if keep[j]],
        "chars": [char_joined[j] for j in range(ns) if keep[j]],
        "y": y[keep],
        "probes": probes,
        "mat_raw": mat[:, keep],
    }


def zscore_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise (gene/probe-wise) within-cohort z-score; impute rare NaNs to 0 after centering."""
    mu = np.nanmean(mat, axis=1, keepdims=True)
    sd = np.nanstd(mat, axis=1, ddof=0, keepdims=True)
    sd = np.where((sd == 0) | np.isnan(sd), 1.0, sd)
    z = (mat - mu) / sd
    z = np.where(np.isnan(z), 0.0, z)
    return z


def corr_matrix_cols(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Fast exact Pearson correlation between columns of A (p x nA) and columns of B (p x nB)."""
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    An = np.linalg.norm(Ac, axis=0, keepdims=True)
    Bn = np.linalg.norm(Bc, axis=0, keepdims=True)
    An = np.where(An == 0, 1.0, An)
    Bn = np.where(Bn == 0, 1.0, Bn)
    return (Ac / An).T @ (Bc / Bn)


print("Loading all 8 GEO series matrices...")
data = {}
for gse in GPL570 + ["GSE104645"]:
    d = parse_series_matrix(gse)
    print(f"  {gse}: raw={d['all_n']} -> eval={d['eval_n']} (R={int(np.sum(d['y']==1))}, NR={int(np.sum(d['y']==0))}), probes={len(d['probes'])}")
    data[gse] = d

assert sum(d["eval_n"] for d in data.values()) == 493, f"Expected 493 evaluable profiles, got {sum(d['eval_n'] for d in data.values())}"

# ------------------------------------------------------------------------------
# 1. All 7 GPL570 cohorts: shared full probe universe (54,675) AND pm72 (21,752)
# ------------------------------------------------------------------------------
shared_gpl570_probes = sorted(set.intersection(*(set(data[g]["probes"]) for g in GPL570)))
print(f"\nShared GPL570 probes across all 7 cohorts: {len(shared_gpl570_probes)}")

gpl570_probe_rawlog = {}
gpl570_probe_z = {}
gpl570_pm72_z = {}
for gse in GPL570:
    pidx = {p: i for i, p in enumerate(data[gse]["probes"])}
    idx_all = [pidx[p] for p in shared_gpl570_probes]
    idx_72 = [pidx[pm72[g]] for g in genes_pm72]
    m_all = data[gse]["mat_raw"][idx_all, :].copy()
    m_72 = data[gse]["mat_raw"][idx_72, :].copy()
    if gse in LINEAR_MAS5:
        m_all = np.log2(np.maximum(m_all, 0.0) + 1.0)
        m_72 = np.log2(np.maximum(m_72, 0.0) + 1.0)
    gpl570_probe_rawlog[gse] = np.where(np.isnan(m_all), np.nanmedian(m_all), m_all)
    gpl570_probe_z[gse] = zscore_rows(m_all)
    gpl570_pm72_z[gse] = zscore_rows(m_72)

# Cross-cohort pair statistics for GPL570 (21 cohort pairs)
def run_pairwise_audit(cohorts, mat_map, label, raw_map=None):
    all_cross_r = []
    pair_summaries = []
    top_cross_pairs = []
    within_high = []
    for i, g1 in enumerate(cohorts):
        # Within-cohort check
        cw = corr_matrix_cols(mat_map[g1], mat_map[g1])
        iu, ju = np.triu_indices(cw.shape[0], k=1)
        wvals = cw[iu, ju]
        for k in np.where(wvals > 0.85)[0]:
            a, b = int(iu[k]), int(ju[k])
            within_high.append({
                "gse": g1,
                "gsm1": data[g1]["gsms"][a],
                "gsm2": data[g1]["gsms"][b],
                "title1": data[g1]["titles"][a],
                "title2": data[g1]["titles"][b],
                "y1": int(data[g1]["y"][a]),
                "y2": int(data[g1]["y"][b]),
                "z_pearson_r": round(float(wvals[k]), 5),
                "raw_pearson_r": round(float(np.corrcoef(raw_map[g1][:, a], raw_map[g1][:, b])[0, 1]), 5) if raw_map else None,
            })
        for j in range(i + 1, len(cohorts)):
            g2 = cohorts[j]
            cm = corr_matrix_cols(mat_map[g1], mat_map[g2])
            flat = cm.ravel()
            all_cross_r.append(flat)
            n_gt90 = int(np.sum(flat > 0.90))
            n_gt80 = int(np.sum(flat > 0.80))
            n_gt70 = int(np.sum(flat > 0.70))
            idx_max = int(np.argmax(flat))
            r_idx, c_idx = divmod(idx_max, cm.shape[1])
            max_r = float(flat[idx_max])
            raw_r_max = None
            spear_max = None
            if raw_map is not None:
                raw_r_max = round(float(np.corrcoef(raw_map[g1][:, r_idx], raw_map[g2][:, c_idx])[0, 1]), 5)
                spear_max = round(float(spearmanr(raw_map[g1][:, r_idx], raw_map[g2][:, c_idx]).statistic), 5)
            pair_summaries.append({
                "pair": f"{g1}_vs_{g2}",
                "n_sample_pairs": int(flat.size),
                "median_r": round(float(np.median(flat)), 5),
                "p95_r": round(float(np.percentile(flat, 95)), 5),
                "p99_r": round(float(np.percentile(flat, 99)), 5),
                "max_r": round(max_r, 5),
                "n_gt_0_70": n_gt70,
                "n_gt_0_80": n_gt80,
                "n_gt_0_90": n_gt90,
                "top_pair": {
                    "gsm1": data[g1]["gsms"][r_idx],
                    "gsm2": data[g2]["gsms"][c_idx],
                    "title1": data[g1]["titles"][r_idx],
                    "title2": data[g2]["titles"][c_idx],
                    "y1": int(data[g1]["y"][r_idx]),
                    "y2": int(data[g2]["y"][c_idx]),
                    "z_pearson_r": round(max_r, 5),
                    "raw_log2_pearson_r": raw_r_max,
                    "raw_spearman_rho": spear_max,
                },
            })
            # Collect top pairs > 0.50 (or top 5 per cohort pair)
            order = np.argsort(flat)[::-1][:5]
            for idx_k in order:
                ri, ci = divmod(int(idx_k), cm.shape[1])
                rv = float(flat[idx_k])
                top_cross_pairs.append({
                    "gse1": g1, "gse2": g2,
                    "gsm1": data[g1]["gsms"][ri], "gsm2": data[g2]["gsms"][ci],
                    "title1": data[g1]["titles"][ri], "title2": data[g2]["titles"][ci],
                    "y1": int(data[g1]["y"][ri]), "y2": int(data[g2]["y"][ci]),
                    "z_pearson_r": round(rv, 5),
                    "raw_log2_pearson_r": round(float(np.corrcoef(raw_map[g1][:, ri], raw_map[g2][:, ci])[0, 1]), 5) if raw_map else None,
                    "raw_spearman_rho": round(float(spearmanr(raw_map[g1][:, ri], raw_map[g2][:, ci]).statistic), 5) if raw_map else None,
                })
    all_vec = np.concatenate(all_cross_r)
    top_cross_pairs.sort(key=lambda x: x["z_pearson_r"], reverse=True)
    within_high.sort(key=lambda x: x["z_pearson_r"], reverse=True)
    summary = {
        "label": label,
        "n_cohorts": len(cohorts),
        "n_samples": int(sum(data[g]["eval_n"] for g in cohorts)),
        "n_cohort_pairs": len(pair_summaries),
        "n_cross_sample_pairs": int(all_vec.size),
        "quantiles": {
            "min": round(float(np.min(all_vec)), 5),
            "p50": round(float(np.median(all_vec)), 5),
            "p95": round(float(np.percentile(all_vec, 95)), 5),
            "p99": round(float(np.percentile(all_vec, 99)), 5),
            "p99_9": round(float(np.percentile(all_vec, 99.9)), 5),
            "max": round(float(np.max(all_vec)), 5),
        },
        "counts_above_threshold": {
            "r_gt_0_70": int(np.sum(all_vec > 0.70)),
            "r_gt_0_80": int(np.sum(all_vec > 0.80)),
            "r_gt_0_85": int(np.sum(all_vec > 0.85)),
            "r_gt_0_90": int(np.sum(all_vec > 0.90)),
            "r_gt_0_95": int(np.sum(all_vec > 0.95)),
        },
        "top_25_cross_cohort_pairs": top_cross_pairs[:25],
        "within_cohort_pairs_gt_0_85": within_high[:30],
        "within_cohort_count_gt_0_90": int(sum(1 for x in within_high if x["z_pearson_r"] > 0.90)),
        "cohort_pair_summaries": pair_summaries,
    }
    return summary

res_54k = run_pairwise_audit(GPL570, gpl570_probe_z, "GPL570_7cohorts_54675probes_within_cohort_zscore", raw_map=gpl570_probe_rawlog)
res_pm72 = run_pairwise_audit(GPL570, gpl570_pm72_z, "GPL570_7cohorts_21752genes_pm72_within_cohort_zscore", raw_map=gpl570_probe_rawlog)

# ------------------------------------------------------------------------------
# 2. All 8 cohorts (incl. Agilent GPL6480 GSE104645) across shared HGNC genes
# ------------------------------------------------------------------------------
print(f"Shared HGNC genes across all 8 cohorts (GPL570 + Agilent GPL6480): {len(shared_genes_8)}")
all8_z = {}
for gse in GPL570:
    pidx = {p: i for i, p in enumerate(data[gse]["probes"])}
    idx_s = [pidx[pm72[g]] for g in shared_genes_8]
    m = data[gse]["mat_raw"][idx_s, :].copy()
    if gse in LINEAR_MAS5:
        m = np.log2(np.maximum(m, 0.0) + 1.0)
    all8_z[gse] = zscore_rows(m)

pidx104 = {p: i for i, p in enumerate(data["GSE104645"]["probes"])}
idx_104 = [pidx104[pm104[g]] for g in shared_genes_8]
all8_z["GSE104645"] = zscore_rows(data["GSE104645"]["mat_raw"][idx_104, :].copy())

res_all8 = run_pairwise_audit(GPL570 + ["GSE104645"], all8_z, f"All_8cohorts_{len(shared_genes_8)}genes_within_cohort_zscore")

# Also check raw log2 probe-level Pearson r across all 7 GPL570 cohorts (to catch exact identical raw vectors!)
raw_top = []
raw_max_overall = -1.0
raw_gt_99 = 0
raw_gt_98 = 0
raw_gt_95 = 0
for i, g1 in enumerate(GPL570):
    for j in range(i + 1, len(GPL570)):
        g2 = GPL570[j]
        cm = corr_matrix_cols(gpl570_probe_rawlog[g1], gpl570_probe_rawlog[g2])
        flat = cm.ravel()
        raw_max_overall = max(raw_max_overall, float(np.max(flat)))
        raw_gt_99 += int(np.sum(flat > 0.99))
        raw_gt_98 += int(np.sum(flat > 0.98))
        raw_gt_95 += int(np.sum(flat > 0.95))
        for idx_k in np.argsort(flat)[::-1][:3]:
            ri, ci = divmod(int(idx_k), cm.shape[1])
            raw_top.append({
                "gse1": g1, "gse2": g2,
                "gsm1": data[g1]["gsms"][ri], "gsm2": data[g2]["gsms"][ci],
                "title1": data[g1]["titles"][ri], "title2": data[g2]["titles"][ci],
                "raw_log2_pearson_r": round(float(flat[idx_k]), 5),
                "z_54k_pearson_r": round(float(np.corrcoef(gpl570_probe_z[g1][:, ri], gpl570_probe_z[g2][:, ci])[0, 1]), 5),
            })
raw_top.sort(key=lambda x: x["raw_log2_pearson_r"], reverse=True)

out = {
    "audit": "8-Cohort Cross-Series Expression Similarity Deduplication (Release v1.0)",
    "gpl570_54675probes_zscore": res_54k,
    "gpl570_21752genes_pm72_zscore": res_pm72,
    "all_8cohorts_shared_genes_zscore": res_all8,
    "gpl570_raw_log2_probe_pearson_check": {
        "n_probes": len(shared_gpl570_probes),
        "max_raw_r": round(raw_max_overall, 5),
        "count_gt_0_95": raw_gt_95,
        "count_gt_0_98": raw_gt_98,
        "count_gt_0_99": raw_gt_99,
        "top_15_raw_pairs": raw_top[:15],
    },
}
OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\n=== SUMMARY ===")
for blk in [res_54k, res_pm72, res_all8]:
    print(f"\n[{blk['label']}]")
    print(f"  samples={blk['n_samples']}, cohort_pairs={blk['n_cohort_pairs']}, cross_pairs={blk['n_cross_sample_pairs']}")
    print(f"  quantiles={blk['quantiles']}")
    print(f"  counts_above={blk['counts_above_threshold']}")
    print(f"  within_cohort_gt_0.90={blk['within_cohort_count_gt_0_90']}")
    print("  top 10 cross-cohort pairs:")
    for p in blk["top_25_cross_cohort_pairs"][:10]:
        print(f"    {p['gse1']}:{p['gsm1']} ({p['title1'][:25]}) vs {p['gse2']}:{p['gsm2']} ({p['title2'][:25]}) | z_r={p['z_pearson_r']} | raw_r={p['raw_log2_pearson_r']} | y={p['y1']}/{p['y2']}")

print(f"\n[Raw log2 54,675-probe Pearson r across 7 GPL570 cohorts]")
print(f"  max={raw_max_overall:.5f} | >0.95: {raw_gt_95} | >0.98: {raw_gt_98} | >0.99: {raw_gt_99}")
for p in raw_top[:10]:
    print(f"    {p['gse1']}:{p['gsm1']} vs {p['gse2']}:{p['gsm2']} | raw_r={p['raw_log2_pearson_r']} | z_54k_r={p['z_54k_pearson_r']}")
