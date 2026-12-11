# mCRC Treatment Resource Atlas

Official code and curated release data for:

> **mCRC Treatment Resource Atlas: a multi-repository database for curating systemic-therapy cohorts and evaluating biomarker reproducibility in metastatic colorectal cancer**  
> Tai Huang, Chenlong Li, Chengnuo Wang, Zhuoyang Li, and Peifeng He\*

- **Interactive Web Portal (registration-free):** <https://mcrcdb.zhishanc204.eu.org/>
- **Versioned Static Release Archive (v1.0, full files incl. `data.json` & per-cohort full-genome `deg/*.tsv`):** <https://mcrcdb.zhishanc204.eu.org/releases/v1.0/>

## Overview

The **mCRC Treatment Resource Atlas** curates 494 metastatic colorectal cancer (mCRC)-linked data sources across five public repositories (448 open entries spanning GEO, ArrayExpress/BioStudies, cBioPortal, SRA/ENA, and TCIA) and 46 provenance-linked controlled resources, alongside four quantitative biomarker reproducibility benchmarks:

1. **Cross-study patient duplication** across 11 Memorial Sloan Kettering (MSK) colorectal cohorts (9,998 rows resolving to 6,232 patients, VIF = 2.2104×) and 6 overall-survival cohorts (7,139 rows to 5,682 patients).
2. **Biopsy-to-therapy timing sensitivity and anti-EGFR genomic enrichment** across 4,691 treated MSK-CHORD patients using reconstructed treatment-origin symmetric left-truncated Cox models, 12-month diagnosis landmark sensitivity, and variant-level *EGFR* ECD / *POLE* exonuclease mapping.
3. **Cross-cohort transcriptomic instability and paired overall-versus-lesion grading discordance** across 8 evaluable GEO response cohorts (*n* = 493 profiles, fixed GPL570 probeset mapping, 5-fold leave-one-out and pure-noise controls, 8-cohort cross-series expression-similarity deduplication) and Gambaro GSE152178 (*n* = 28 paired baseline liver biopsies).
4. **Non-metastatic contamination and catalog reliability** across 43,256 enumerated sample rows and a 90-entry stratified blinded model-assisted catalog audit (seed `20261204`).

## Repository Structure

```text
.
├── README.md
├── LICENSE                       # MIT License (code)
├── LICENSE-DATA                  # CC-BY-4.0 notice (curated metadata)
├── requirements.txt
├── scripts/
│   ├── run_benchmarks_v1.0.py    # Deterministic four-bias benchmark suite (seed 20261204)
│   ├── run_expression_dedup.py   # 8-cohort cross-series expression-similarity deduplication
│   └── generate_figures.py       # Reproduces publication Figures 1–5 (300-DPI PNG + vector PDF)
└── data/
    ├── all_cohorts.tsv           # 448 open catalog entries (Tiers 1–3)
    ├── controlled_registry.tsv   # 46 provenance-linked controlled/specialized sources
    ├── audit_benchmark.json      # Reconciled four-bias benchmark summary (Release v1.0)
    ├── biomarker_data.json       # 8-cohort (n = 493) 326-gene portal expression summaries & AUCs
    ├── expression_dedup_audit.json
    ├── catalog_stratified_audit_summary.json
    ├── geo_gsm_overlaps.tsv
    ├── geo_tier1_samples.tsv
    ├── msk_chord_crc_specimens.tsv
    ├── msk_patient_overlaps.tsv
    ├── tcia_crlm_patients.tsv
    ├── v04_external_samples.tsv
    ├── v04_u3_fields.tsv
    ├── v04_verified_baseline_biopsies.tsv
    ├── MANIFEST_v1.0.json
    └── RELEASE_NOTES_v1.0.md
```

Full static portal JSON (`data.json`) and genome-wide per-cohort differential-expression / ROC tables (`deg/{GSE}_deg_roc.tsv`, 8 cohorts) are hosted in the versioned release archive at <https://mcrcdb.zhishanc204.eu.org/releases/v1.0/>. Controlled sources (*n* = 46) remain host-governed without redistribution.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Regenerate all five publication figures (vector PDF + 300-DPI PNG) from data/
python3 scripts/generate_figures.py --data-dir data --out-dir figures
```

## License

- **Source code (`scripts/`):** MIT License (see `LICENSE`).
- **Curated metadata tables (`data/`):** Creative Commons Attribution 4.0 International (CC-BY-4.0; see `LICENSE-DATA`). Original underlying repository records remain subject to their respective host terms (GEO, ArrayExpress/BioStudies, cBioPortal, SRA/ENA, TCIA).

## Acknowledgements

This work was supported by the National Natural Science Foundation of China (Grant No. 72474125) and the Shanxi Key Laboratory Project (Shanxi Key Laboratory of AI-Enhanced Clinical Decision Support; Grant No. 202504010931026). The funders had no role in study design, data collection, data analysis, data interpretation, or writing of the manuscript.

## Contact

Peifeng He (Corresponding Author): `hepeifeng2006@126.com`  
School of Management & Shanxi Key Laboratory of AI-Enhanced Clinical Decision Support, Shanxi Medical University, Taiyuan, China.
