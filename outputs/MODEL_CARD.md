# Model Card: KAPIT (v1.0)

**KAPIT** is a label-free computational environmental research framework that learns normal seasonal agricultural dynamics, quantifies post-disturbance recovery deviations, and detects early-warning signals of drought-induced destabilization in rice agroecosystems.

* **Author:** RJ Boy S. Batigas
* **Reference Basin:** Davao del Norte / Santo Tomas, Mindanao, Philippines (`[125.55, 7.45, 125.72, 7.62]`, 10×10 grid, 100 cells)
* **Time Span:** 2019-01-01 to 2025-12-31 (183 biweekly 14-day bins)
* **Repository:** https://github.com/rjboysuarezbatigas-dot/KAPIT
* **Live Dashboard:** https://kapit-davao.streamlit.app/
* **License:** MIT

---

## 1. Model Architecture & Methodology

KAPIT decouples monitoring into a zero-label pipeline executed across three Google Colab notebooks (`notebooks/01_ingest_preprocess.ipynb`–`03_ssl_tcn_and_eval.ipynb`):

1. **Cloud Ingestion & STL Deseasonalization**
   * **Inputs:** Sentinel-2 (NDVI, EVI, NDMI; cloud-masked via SCL flags), CHIRPS (rainfall), and ERA5-Land (soil moisture, 2 m air temperature) harmonized server-side in Google Earth Engine into biweekly (14-day) composites.
   * **Missing Data Handling:** Satellite missing pixels (`17.18%` Sentinel-2 missing rate; `0.00%` climate missing rate) are explicitly preserved with a companion boolean mask (`s2_missing` / `M_s2`) rather than silently imputed.
   * **Deseasonalization:** Robust STL (`period=26`) extracts irregular residuals ($R_t$) prior to dynamical-systems scoring so regular planting/harvesting cycles are not mistaken for destabilization.
2. **Critical Slowing Down (CSD) Engine**
   * Computes rolling lag-1 autocorrelation ($\rho_1$), rolling variance ($\sigma^2$), and AR(1) recovery persistence ($\lambda$) over window $W=12$ on deseasonalized NDVI residuals.
   * Welch PSD spectral reddening is excluded from the primary composite score and kept strictly as a secondary diagnostic due to short, cloud-gapped biweekly series.
3. **Self-Supervised Masked TCN Autoencoder**
   * Compact PyTorch Masked Temporal Convolutional Network (TCN) autoencoder (`seed=42`, `30%` masking, `35` epochs) trained strictly on chronological training windows (`2019-01-01` to `2023-12-26`; 12,000 train windows) to output latent trajectories ($z_t$) and reconstruction errors ($e_t$).
4. **Composite Scoring & Alert Tiers**
   * Equal-weighted z-score composite ($K_t = \frac{1}{5}\sum z(\cdot)$) combining Channel A (ridge-regularized Mahalanobis distance $D_M(z_t)$), Channel B (standardized $\rho_1, \sigma^2, \lambda$), and Channel C (Local Moran's I queen-contiguity spatial clustering $G_t$).
   * Train-only empirical percentile alert thresholds on basin-mean $K_t$: **Normal**, **Environmental Anomaly** ($\ge$ 95th pct: `0.4602`), and **Potential Destabilization** ($\ge$ 99th pct: `0.5633`). *(Never termed a "confirmed tipping point".)*

---

## 2. Training & Evaluation Splits (Zero-Label Guarantee)

* **Strict Zero-Label Training:** No drought labels, ENSO flags, or yield anomalies enter preprocessing, STL decomposition, TCN training, loss weighting, or reference ($\mu, \Sigma$) estimation.
* **Chronological Split:**
  * Train: 131 biweekly bins (`2019-01-01` to `2023-12-26`)
  * Test: 52 biweekly bins (`2024-01-09` to `2025-12-23`), evaluated offline against the independent 2024 El Niño dry-spell window (`2024-02-01` to `2024-06-30`, 11/52 bins).
* **Null Control Verification:**
  * Synthetic AR(1) sanity check: true $\lambda = 0.75$, estimated mean $\lambda = 0.748$.
  * Phase-randomized surrogates (`B=1,000`, Phipson–Smyth correction) on rolling AR(1) $\lambda$ peak localization: `max real = 1.9388` vs. surrogate mean `0.8415` ($p_{\text{corr}} = 0.0010$).

---

## 3. Quantitative Performance Summary

### Temporal Benchmark & Ablations (Held-Out 2024–2025 Test Split)
| Model / Ablation | PR-AUC (95% Bootstrap CI) | ROC-AUC (95% Bootstrap CI) | Block Bootstrap PR-AUC CI ($L=6, B=2,000$) |
| :--- | :--- | :--- | :--- |
| Isolation Forest (Baseline) | `0.6882` `[0.409, 0.912]` | `0.7539` `[0.503, 0.960]` | `[0.034, 0.939]` |
| PCA Recon Error (Baseline) | `0.3264` `[0.138, 0.580]` | `0.5521` `[0.350, 0.749]` | `[0.036, 0.632]` |
| **E1: SSL Only ($D_M$)** | **`0.9596`** `[0.866, 1.000]` | **`0.9845`** `[0.943, 1.000]` | `[0.682, 1.000]` |
| E2: CSD Only | `0.7318` `[0.479, 0.953]` | `0.9157` `[0.822, 0.984]` | `[0.185, 1.000]` |
| E3: SSL + CSD | `0.9255` `[0.744, 1.000]` | **`0.9845`** `[0.947, 1.000]` | `[0.547, 1.000]` |
| E4: Full KAPIT (+Moran's I) | `0.9073` `[0.709, 1.000]` | `0.9823` `[0.943, 1.000]` | `[0.525, 1.000]` |

*Top held-out 2024 El Niño peak dates flagged by train-only thresholds:* `2024-04-16` ($K_t = 0.5840$) and `2024-04-30` ($K_t = 0.6918$).

### Spatial & Window-Size Sensitivity Highlights
* **Spatio-Temporal Holdout (Train: 60 West cells $\times$ 2019–2023; Test: 40 East cells $\times$ 2024–2025):** E3 (`SSL + CSD`) reached `0.7868 / 0.8936` (PR-AUC / ROC-AUC), outperforming standalone E1 (`0.7275 / 0.7805`) and E2 (`0.4301 / 0.7472`) on unseen geography.
* **CSD Window Sensitivity (2024–2025 CSD-only):** $W=8$: `0.5727 / 0.8071`; $W=12$: `0.7318 / 0.9157`; $W=16$: `0.9751 / 0.9933`.

### Multi-Window Drought Audit
| Window | Split / Role | Mean $K_t$ | Max $K_t$ | Mean Rain | Mean Soil Moist | Mean NDVI Resid | Mean NDMI Resid |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2020 Dry Season (Jan–May) | In-Sample Diagnostic ($N=10$) | `0.4098` | `0.5677` | `55.78` | `0.3487` | `-0.0581` | `-0.0328` |
| 2022–2023 Normal/Wet | Negative Control Train ($N=26$) | `-0.0337` | `0.2892` | `123.75` | `0.4423` | `-0.0093` | `-0.0034` |
| 2024 El Niño Dry Spell | Held-Out Test Event ($N=11$) | `0.4110` | `0.6918` | `71.21` | `0.3646` | `-0.0205` | `-0.0432` |
| 2025 Post-Event Baseline | Held-Out Neg. Control ($N=26$) | `-0.1124` | `0.0711` | `122.95` | `0.4470` | `-0.0079` | `0.0009` |

---

## 4. Intended Use & Limitations

* **Intended Use:** Early-warning research, agroecosystem resilience monitoring, and retrospective drought evaluation in tropical rice basins.
* **Out-of-Scope Use:** Not an operational crop-insurance trigger or causal attribution engine; highest alert tier indicates **Potential Destabilization** requiring independent agronomic verification.
* **Known Limitations:** Tropical cloud cover causes intermittent Sentinel-2 gaps (17.18% missingness); biweekly 7-year series limit low-variance spectral reddening estimation; spatial transferability reflects a single reference basin (Davao del Norte) and should be re-validated before generalizing to other agro-climatic zones.

---

## 5. Archived Artifacts & Reproducibility

* **GitHub (Lightweight code, metrics, figures, dashboard):** `notebooks/`, `app/kapit_app.py`, `outputs/*.csv`, `outputs/*.png`, `requirements.txt`.
* **Zenodo / Heavy Artifacts (External Archive):** `kapit_v1_davao_biweekly_raw.parquet`, `kapit_v1_davao_biweekly_stl.parquet`, `kapit_v1_davao_tensors.npz`, `kapit_v1_davao_csd_w12.npz`, `kapit_v1_davao_null_and_baselines.npz`, `kapit_v1_davao_tcn_latents.npz`, `kapit_v1_davao_composite_scores.npz`, and `tcn_mask30_seed42.pt`.
