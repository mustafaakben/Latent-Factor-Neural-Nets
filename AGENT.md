# AGENT Playbook

This repo benchmarks **SWORD-Net v2++**, an orthogonal-latent learner for tabular data, against strong classical baselines on a mix of real and synthetic datasets. Everything lives in `main.py`; running the benchmark script will train/score all models, dump summaries, and emit a CSV of detailed results.

## TL;DR

- **Entry point:** `python main.py`
- **Outputs:** human-readable logs + `benchmark_results/results_all.csv`
- **Targets:** 6 datasets × scenarios (clean/noisy classification, clean regression)
- **Models:** logistic/SVM/MLP/forest/boosting/XGBoost/LightGBM + SWORD-Net v2++
- **Hardware:** CPU-only works; CUDA accelerates PyTorch and optionally gradient boosting

## Repo Layout

| Path | Purpose |
| --- | --- |
| `main.py` | Full experimental pipeline: data prep, baselines, SWORD architecture, training loops, reporting.
| `requirements.txt` | Minimal dependency list (CPU+GPU variants noted). Install with `pip install -r requirements.txt`.
| `benchmark_results/` | Created on demand; houses `results_all.csv` after a run.

## Environment & Dependencies

- Python ≥3.9 recommended.
- Core libs: PyTorch, scikit-learn, numpy, pandas. Optional: xgboost, lightgbm. The script will attempt to `pip install` xgboost/lightgbm automatically if missing; pre-install them for reproducibility or offline runs.
- GPU support: set up CUDA-compatible PyTorch. `xgboost[gpu]` and `lightgbm[gpu]` unlock tree-boosting acceleration but fall back to CPU when unavailable.
- Suppresses warnings via `PYTHONWARNINGS=ignore`; adjust if you need full diagnostics.

## Running Benchmarks

```bash
python main.py            # full sweep (can take several minutes)
FAST_MODE=True python main.py  # quicker smoke test via env var or in-code toggle
```

What happens:
1. Seeds RNGs (numpy/torch/cuda) for reproducibility and prints the chosen device/seed.
2. Generates datasets (BreastCancer, Wine, Digits, Diabetes, SynHard150, MoonsNoise50, RegLowSNR) plus scenario-specific label flips.
3. Fits each baseline with sensible preprocessing (standardization for linear models/MLPs; raw features for tree ensembles). Early stopping callbacks keep LightGBM quiet.
4. Trains SWORD-Net v2++ with noise-aware loss blending, latent/feature hard-concrete gates, whitening diagnostics, and (for regression) a frozen Ridge shortcut.
5. Logs per-model metrics (acc/AUC/F1/balanced acc for classification, RMSE/MAE/R² for regression) and training times.
6. Saves the aggregated DataFrame (`results_all.csv`) and prints pivot summaries for quick inspection.

### Typical runtime knobs

- `FAST_MODE` (boolean near the top of `main.py`): halves estimators/epochs and uses lighter early-stopping patience.
- `N_REPEATS`: controls how many random train/val/test splits per dataset.
- GPU enablement is automatic if `torch.cuda.is_available()`; otherwise CPU mode is used everywhere.

## Understanding SWORD-Net v2++

- **Feature gating:** Hard-concrete gate learns sparse feature masks before the encoder.
- **Latent encoder:** Two-layer MLP pushes inputs into a latent space with dataset-adaptive `K_MAX`.
- **Whitening:** EMA-tracked mean/covariance with diagonal shrinkage; latents get whitened via Cholesky solve.
- **Latent gating & decoder:** Second gate enforces sparsity in the latent channels; decoder is penalized with group lasso for column-wise pruning.
- **Heads:** Classification adds a random Fourier feature (RFF) expansion before the linear head; regression disables RFF and injects the Ridge shortcut for “never worse than linear” behavior.
- **Loss cocktail:** Task loss (CE/GCE or Huber) + reconstruction, group lasso, entropy, Fisher within/between metrics, cross-correlation penalty on whitened latents, and a cardinality penalty nudging expected active units toward `K*`.
- **Diagnostics:** Training logs include whitening off-diagonal magnitudes and estimated effective latent count (`k_eff`).

## Extending / Customizing

- **Datasets:** Edit `build_datasets()` to add new data sources or scenarios (e.g., different noise rates or regression targets). Be mindful of input scaling expectations when comparing baselines.
- **Hyperparameters:** Global defaults live in `BASE_CFG`. Copy/modify values (epochs, penalties, RFF dim, etc.) or make dataset-specific overrides inside the training helpers.
- **Baselines:** `clf_models_registry` / `reg_models_registry` return dictionaries; add entries there to auto-include new models in the loop.
- **Logging:** All prints go to stdout. Redirect to a file (`python main.py | tee run.log`) for archival.

## Troubleshooting

- **Missing optional libs:** If the auto-installer fails (e.g., offline environment), install `xgboost` and `lightgbm` manually or set `xgb_ok = lgbm_ok = False` to skip them.
- **CUDA memory:** Large synthetic datasets can push GPU memory; drop `BATCH_SIZE` in `BASE_CFG` or enable `FAST_MODE`.
- **Long runtimes:** Reduce `N_REPEATS`, trim datasets, or temporarily comment out heavy models (e.g., XGBoost) in the registries.
- **Results file absent:** Ensure the script finishes; `benchmark_results/` is created only at the end of `run_benchmark()`.

## Next Steps

- Inspect `benchmark_results/results_all.csv` in your analytics stack of choice.
- Try ablations (e.g., toggle `USE_RFF_HEAD`, adjust `LAMBDA_K`) to study sensitivity.
- Integrate the SWORD encoder/decoder modules into downstream pipelines once satisfied with benchmark performance.

