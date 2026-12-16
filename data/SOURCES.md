# Data sources — Case 02

Every dataset used in this repository must appear in this file **before** it
is referenced in a figure, quality report, model card, or benchmark table.
Only public open datasets, published literature, and explicitly labelled
synthetic corruptions derived from open data are used. **No plant or
proprietary data are held or used here.**

| Dataset | Source URL | License / terms | Access date | Citation | Checksum (SHA-256) | Bytes | Used for |
|---|---|---|---|---|---|---:|---|
| UCI Steel Plates Faults (`D01`, `steel_plates_faults.zip`) | https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip (catalog: https://archive.ics.uci.edu/dataset/198/steel+plates+faults) | CC BY 4.0 | 2026-11-27 | Buscema, M., Terzi, S., & Tastle, W. (2010). *Steel Plates Faults* [Dataset]. UCI ML Repository. DOI: `10.24432/C5J88N` | `cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919` | 100,890 | 38-rule schema & physical luminosity audit (1,941 raw / 1,939 curated plates), R09 mill-campaign leakage CV, and 5-stage before/after fault benchmark |
| MatBench `matbench_steels` (`D04`, `matbench_steels.json.gz`) | https://github.com/materialsproject/matbench/blob/main/benchmarks/matbench_v0.1_Atomic_Affine_QRF/inputs/matbench_steels.json.gz | Public benchmark (Dunn et al., 2020) | 2026-11-27 | Dunn, A. et al. (2020). *Benchmarking materials property prediction methods: the Matbench test set*. npj Comput. Mater. 6, 138. DOI: `10.1038/s41524-020-00406-3` | `473bc4957b2ea5e6465aef84bc29bb48ac34db27d69ea4ec5f508745c6fae252` | 8,836 | 12-rule alloy stoichiometry & yield-strength audit (312 compositions, catching 6 raw fraction-sum deviations) and 5-fold before/after regression gate |
| MatBench `steels_splits` (`D04-splits`, `steels_splits.json`) | https://github.com/materialsproject/matbench/blob/main/benchmarks/matbench_v0.1_Atomic_Affine_QRF/inputs/steels_splits.json | Public benchmark (Dunn et al., 2020) | 2026-11-27 | Dunn, A. et al. (2020), official 5-fold splits (`random_state=18012019`, `shuffle=true`) | `ef3bc6cf09ec08a23a8d0a6f1e04c0e2108296644d5e522abd8900f55e2b1a4f` | 42,676 | Leakage-safe official 5-fold evaluation splits for `D04` |
| UCI Steel Industry Energy Consumption (`D09`, `steel_industry_energy_consumption.zip`) | https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip (catalog: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption) | CC BY 4.0 | 2026-11-27 | Sathishkumar, V. E., Shin, C., & Cho, Y. (2021). *Efficient energy consumption prediction model*. Building Research & Information | `d82d28b33780ff1582507fcf08ae764ff648af459d58234370c551e62aadeaef` | 481,973 | 14-rule 15-min plant telemetry & AC power-factor physics audit (35,040 rows), chronological vs. random temporal leakage study, and before/after energy regression gate |
| NEU-DET Surface Defect Database (`D02`) - NOT USED | none: no verified URL | Unknown; not verified | n/a | Song, K., & Yan, Y. (2013). Applied Surface Science, 285, 858-864 | none (no data obtained) | none | Empty metadata schema `neu_det_manifest_v1` only. Untested against real data. No repository result depends on it |
| Synthetic Corruptions (derived from `D01`, `D04`, `D09`) | Generated deterministically in-memory from `D01`, `D04`, `D09` via `steelgate.corruption` (seeded PRNG) | Synthetic derivatives of open datasets above | 2026-11-27 | Explicitly **synthetic** — simulates mixed units (`in`/`cm`/`um`, `ksi`/`GPa`, `Wh`/`MWh`), missing values, physical/stoichiometric violations, label noise, and duplicate batches | Derived from pinned SHA-256 digests above | — | Corrupt-copy rejection proofs (`QualityGateRejectionError`) and before/after recovery benchmarks on clean untouched test splits |

## Integrity & Provenance Rules

- Raw datasets in `data/raw/` are gitignored; `steelgate reproduce` verifies all four pinned SHA-256 digests and exact byte counts before execution and aborts on any mismatch.
- Every synthetic dataset or synthetic corruption experiment is explicitly labelled **synthetic** in this manifest, in `results/metrics.json`, in `docs/quality_report.html`, and in all figure captions.
- API keys, `.env` secrets, raw image mirrors, and publisher PDFs are never committed.
