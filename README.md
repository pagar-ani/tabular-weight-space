# tabular-weight-space

Empirical boundary test of ROME-style Rank-1 model editing on a narrow tabular router (`8 -> 64 -> 32 -> LayerNorm -> 8` autoencoder + 4-cluster full-covariance GMM with a `0.85` specialist confidence threshold).

## Why Test This

ROME-style Rank-1 edits work inside `4,096+`-dim LLM feed-forward layers because high dimensionality gives individual associations near-orthogonal keys. Inside a small `32`-dim LayerNorm tabular bottleneck (`n = 5,862 >> d = 32`), neighboring segments sit crowded on a shared hypersphere.

In our production router (`5,862` training rows; `8,902` out-of-sample listings), `268` borderline listings (`MedAPE = 21.26%`) stall below `0.85` GMM confidence and drop to fallback (`Cluster -1`) instead of routing to `Cluster 0` (`MedAPE = 18.65%`). We tested whether a single Rank-1 outer-product edit (`W + u k^T`) to the `256` bottleneck weights (`8 x 32`) can pull those borderline posteriors above `0.85` without disturbing confident predictions.

## Production Benchmark Results (`n = 8,902`)

Weights and marketplace records remain private; [rank1_gmm_edit.py](rank1_gmm_edit.py) releases the exact `L-BFGS-B` solver, analytical gradients, and a runnable synthetic reproduction.

| Method | Layer Edited | Borderline Rescued (`Cluster 0`) | Borderline `MedAPE` | Confident Healthy Churn (`> 1%`) |
|---|---|---:|---:|---:|
| Baseline (`0.85` GMM gate) | None | `0 / 268` | `21.26%` | `0.00%` |
| Naive centroid Rank-1 | `bottleneck` (`8 x 32`) | `268 / 268` | `18.65%` | `41.57%` (`45.82%` flips) |
| Solver Rank-1 (`lf=7.0, lz=0.4`) | `bottleneck` (`8 x 32`) | `201 / 268` | `19.05%` | **`1.39%`** (`1.46%` flips) |
| Solver Rank-1 (`lf=10.0, lz=0.5`, `sigma_2/sigma_1 = 1.71e-08`) | `bottleneck` (`8 x 32`) | **`202 / 268`** | **`18.91%`** | `1.68%` (`2.00%` flips) |
| Solver Rank-1 past margin cliff (`lf=15.0`) | `bottleneck` (`8 x 32`) | `8 / 268` | `21.26%` | `0.43%` |
| Post-GELU hidden Rank-1 (`lf=2.0`) | `enc_dense2` (`32 x 64`) | `17 / 268` | — | `2.20%` (`84/138` in-train overfit) |
| Explicit confidence gate (`max_prob < 0.85`) | Inference rule (`0` weights changed) | `268 / 268` | `18.65%` | **`0.00%`** |

![Churn vs Rescue Pareto Frontier](pareto_churn_vs_rescue.png)

## Three Limits Found

1. **Heuristic centroid Rank-1 breaks confident predictions (`41.57%` churn):** `LayerNorm` pins `32`-dim inputs onto a tight hypersphere, so a naive outer product shifts almost half of healthy rows across cluster boundaries.
2. **Covariance-aligned `L-BFGS-B` exposes a hard `~1.4%–1.7%` linear floor:** Jointly optimizing `(u, k)` against the GMM's full precision matrices (`Sigma_k^-1`) and a confident-margin barrier cuts healthy churn ~25x down to `1.39%–1.68%` for `201–202 / 268` rescues (`sigma_2 / sigma_1 = 1.71e-08`). Tightening the penalty past `lf = 15.0` snaps rescues down to `8 / 268` because the true GMM boundary is curved, not planar.
3. **Editing one layer earlier (`32 x 64` post-GELU) fails to generalize:** Even though `enc_dense2` doubles the input dimension (`64`) and sits before `LayerNorm`, Rank-1 there overfit training quirks (`84 / 138` in-train vs. `17 / 268` out-of-sample).

## Reproduce on Synthetic Data

No proprietary weights or files are needed to verify the optimization, gradient checks, SVD rank check, and Pareto curve:

```bash
pip install -r requirements.txt
python rank1_gmm_edit.py --plot
```

Expected output verifies exact GMM probability parity (`max |diff| < 1e-6`), central finite-difference gradient checks (`rel_err = 8.63e-10` on Exp 1A and `1.54e-08` on Exp 1B, assert threshold `< 1e-5`), strict SVD rank-1 verification (`max sigma_2/sigma_1 = 1.15e-16`, assert `< 1e-8`), the full `L-BFGS-B` sweep (`106/140` at `4.08%` down to `53/140` at `1.62%` flips vs. `140/140` at `62.63%` naive), and regenerates `pareto_churn_vs_rescue.png`.

Exact counts above were captured on `scikit-learn 1.9.1`. Because `GaussianMixture`'s EM fit is sensitive to BLAS backend (OpenBLAS vs. Apple Accelerate vs. MKL) and library version, a different platform may shift `1–2` borderline samples across cluster boundaries even with fixed seeds; churn and rescue percentages should still hold within ~1–2 percentage points.

## License & Scope

Code in this repository is licensed under the [MIT License](LICENSE). Architecture and optimization method are disclosed here; proprietary autoencoder weights, GMM parameters, and marketplace data are omitted. For `0.00%` collateral churn on narrow tabular routers, an explicit confidence rule beats Rank-1 weight surgery.
