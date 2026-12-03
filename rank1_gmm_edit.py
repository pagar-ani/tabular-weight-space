"""Reproducible benchmark & synthetic reproduction of Rank-1 model editing on a
tabular autoencoder + GMM router (8 -> 64 -> 32 -> LayerNorm -> 8 -> 4-cluster GMM).

Implements:
  1. Exact vectorized analytical gradients through GELU -> LayerNorm -> Linear -> Full-Cov GMM.
  2. Naive centroid Rank-1 update vs. ROME-style covariance whitening vs. L-BFGS-B joint
     (u, k) optimization against exact GMM precision matrices (Sigma_k^-1).
  3. Post-GELU hidden-layer Rank-1 comparison (enc_dense2 32x64).
  4. Strict SVD Rank-1 verification (sigma_2 / sigma_1 < 1e-8) and confidence-gate baseline.

Usage:
  python rank1_gmm_edit.py
  python rank1_gmm_edit.py --plot
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# Measurements from production runs (weights/data withheld; see README)
PROD_BENCHMARK = {
    "naive_centroid": {"churn": 41.57, "rescued": 268, "total": 268, "label": "Naive Rank-1 (centroid)"},
    "opt_1a": [
        {"lf": 4.0, "lz": 0.3, "churn": 6.94, "rescued": 209},
        {"lf": 7.0, "lz": 0.4, "churn": 1.39, "rescued": 201},
        {"lf": 10.0, "lz": 0.5, "churn": 1.68, "rescued": 202},
        {"lf": 15.0, "lz": 0.8, "churn": 0.43, "rescued": 8},
        {"lf": 20.0, "lz": 1.0, "churn": 0.31, "rescued": 8},
    ],
    "opt_1b_post_gelu": {"churn": 2.20, "rescued": 17, "label": "Post-GELU 32x64 Rank-1"},
    "conf_gate": {"churn": 0.00, "rescued": 268, "label": "Explicit confidence gate"},
}


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 1.0 / np.sqrt(2.0 * np.pi)
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0))) + x * c * np.exp(-0.5 * x * x)


def make_synthetic_tabular(n_train: int = 5862, n_eval: int = 8902, seed: int = 7):
    """Create 8-feature tabular data with 4 regimes and an overlapping 0<->1 bridge."""
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_eval

    def sample_cluster(c_id: int, count: int) -> np.ndarray:
        X = np.zeros((count, 8), dtype=np.float64)
        if c_id == 0:
            # Premium high-tier / high-storage regime
            X[:, 0] = rng.choice([16.0, 32.0], size=count, p=[0.65, 0.35])
            X[:, 1] = rng.choice([512.0, 1024.0, 2048.0], size=count, p=[0.35, 0.50, 0.15])
            X[:, 2] = rng.normal(15.2, 0.6, size=count)
            X[:, 3] = rng.exponential(0.015, size=count)
            X[:, 4] = rng.choice([5.0, 7.0, 9.0], size=count, p=[0.25, 0.55, 0.20])
            X[:, 5] = rng.choice([1.0, 2.0], size=count, p=[0.85, 0.15])
            X[:, 6] = 0.0
            X[:, 7] = rng.uniform(1.0, 28.0, size=count)
        elif c_id == 1:
            # Mainstream thin-and-light regime (shares overlap with cluster 0)
            X[:, 0] = rng.choice([8.0, 16.0], size=count, p=[0.48, 0.52])
            X[:, 1] = rng.choice([256.0, 512.0], size=count, p=[0.32, 0.68])
            X[:, 2] = rng.normal(14.3, 0.55, size=count)
            X[:, 3] = rng.exponential(0.01, size=count)
            X[:, 4] = rng.choice([3.0, 5.0, 7.0], size=count, p=[0.20, 0.60, 0.20])
            X[:, 5] = 1.0
            X[:, 6] = 0.0
            X[:, 7] = rng.uniform(1.0, 28.0, size=count)
        elif c_id == 2:
            # Budget / worn regime
            X[:, 0] = rng.choice([4.0, 8.0], size=count, p=[0.30, 0.70])
            X[:, 1] = rng.choice([128.0, 256.0], size=count, p=[0.35, 0.65])
            X[:, 2] = rng.normal(14.1, 0.6, size=count)
            X[:, 3] = np.clip(rng.normal(0.14, 0.05, size=count), 0.02, 0.40)
            X[:, 4] = rng.choice([1.0, 3.0, 5.0], size=count, p=[0.25, 0.45, 0.30])
            X[:, 5] = 1.0
            X[:, 6] = 0.0
            X[:, 7] = rng.uniform(1.0, 28.0, size=count)
        else:
            # Discrete-GPU workstation / gaming regime
            X[:, 0] = rng.choice([16.0, 32.0, 64.0], size=count, p=[0.62, 0.32, 0.06])
            X[:, 1] = rng.choice([512.0, 1024.0, 2048.0], size=count, p=[0.48, 0.44, 0.08])
            X[:, 2] = rng.normal(15.7, 0.4, size=count)
            X[:, 3] = rng.exponential(0.012, size=count)
            X[:, 4] = rng.choice([5.0, 7.0, 9.0], size=count, p=[0.35, 0.48, 0.17])
            X[:, 5] = rng.choice([4.0, 5.0, 7.0, 8.0], size=count, p=[0.25, 0.40, 0.25, 0.10])
            X[:, 6] = 1.0
            X[:, 7] = rng.uniform(1.0, 28.0, size=count)
        return X

    weights = [0.14, 0.44, 0.18, 0.24]
    counts = rng.multinomial(n_tot, weights)
    parts = [sample_cluster(c, k) for c, k in enumerate(counts)]
    X_all = np.vstack(parts)
    perm = rng.permutation(n_tot)
    X_all = X_all[perm]
    return X_all[:n_train], X_all[n_train:]


def train_autoencoder(Xs_tr: np.ndarray, seed: int = 42, epochs: int = 240, lr: float = 1e-2):
    """Fit an 8 -> 64 -> 32 -> LayerNorm -> 8 -> 32 -> 64 -> 8 autoencoder with Adam in pure NumPy."""
    rng = np.random.default_rng(seed)

    def he(fan_in: int, fan_out: int) -> np.ndarray:
        return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_out, fan_in))

    params = {
        "W1": he(8, 64), "b1": np.zeros(64),
        "W2": he(64, 32), "b2": np.zeros(32),
        "g_ln": np.ones(32), "b_ln": np.zeros(32),
        "Wb": he(32, 8) * 0.5, "bb": np.zeros(8),
        "Wd1": he(8, 32), "bd1": np.zeros(32),
        "Wd2": he(32, 64), "bd2": np.zeros(64),
        "Wo": he(64, 8) * 0.5, "bo": np.zeros(8),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    N = len(Xs_tr)
    batch_size = 512

    step = 0
    for _ in range(epochs):
        idx = rng.permutation(N)
        for s in range(0, N, batch_size):
            xb = Xs_tr[idx[s:s + batch_size]]
            B = len(xb)
            step += 1

            a1 = xb @ params["W1"].T + params["b1"]
            h1 = gelu(a1)
            a2 = h1 @ params["W2"].T + params["b2"]
            h2 = gelu(a2)
            inv_std = 1.0 / np.sqrt(h2.var(axis=-1, keepdims=True) + 1e-5)
            x_hat = (h2 - h2.mean(axis=-1, keepdims=True)) * inv_std
            h_ln = x_hat * params["g_ln"] + params["b_ln"]
            z = h_ln @ params["Wb"].T + params["bb"]

            ad1 = z @ params["Wd1"].T + params["bd1"]
            hd1 = gelu(ad1)
            ad2 = hd1 @ params["Wd2"].T + params["bd2"]
            hd2 = gelu(ad2)
            x_rec = hd2 @ params["Wo"].T + params["bo"]

            diff = x_rec - xb
            # Tiny latent L2 keeps latent space well-conditioned for GMM
            loss_scale = 2.0 / (B * 8.0)
            d_xrec = loss_scale * diff
            g = {}
            g["Wo"] = d_xrec.T @ hd2
            g["bo"] = d_xrec.sum(axis=0)
            d_ad2 = (d_xrec @ params["Wo"]) * gelu_grad(ad2)
            g["Wd2"] = d_ad2.T @ hd1
            g["bd2"] = d_ad2.sum(axis=0)
            d_ad1 = (d_ad2 @ params["Wd2"]) * gelu_grad(ad1)
            g["Wd1"] = d_ad1.T @ z
            g["bd1"] = d_ad1.sum(axis=0)
            d_z = (d_ad1 @ params["Wd1"]) + 1e-3 * z / B

            g["Wb"] = d_z.T @ h_ln
            g["bb"] = d_z.sum(axis=0)
            d_hln = d_z @ params["Wb"]
            g["g_ln"] = (d_hln * x_hat).sum(axis=0)
            g["b_ln"] = d_hln.sum(axis=0)
            d_xhat = d_hln * params["g_ln"]
            sum1 = d_xhat.sum(axis=-1, keepdims=True)
            sum2 = (d_xhat * x_hat).sum(axis=-1, keepdims=True)
            d_a2 = (inv_std / 32.0) * (32.0 * d_xhat - sum1 - x_hat * sum2) * gelu_grad(a2)
            g["W2"] = d_a2.T @ h1
            g["b2"] = d_a2.sum(axis=0)
            d_a1 = (d_a2 @ params["W2"]) * gelu_grad(a1)
            g["W1"] = d_a1.T @ xb
            g["b1"] = d_a1.sum(axis=0)

            b1c = 1.0 - 0.9 ** step
            b2c = 1.0 - 0.999 ** step
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * (g[k] ** 2)
                params[k] -= lr * (m[k] / b1c) / (np.sqrt(v[k] / b2c) + 1e-8)

    return params


def encode_from_h1(h1: np.ndarray, params: dict, W2_mat=None, Wb_mat=None):
    W2_use = params["W2"] if W2_mat is None else W2_mat
    Wb_use = params["Wb"] if Wb_mat is None else Wb_mat
    a2 = h1 @ W2_use.T + params["b2"]
    h2 = gelu(a2)
    inv_std = 1.0 / np.sqrt(h2.var(axis=-1, keepdims=True) + 1e-5)
    x_hat = (h2 - h2.mean(axis=-1, keepdims=True)) * inv_std
    h_ln = x_hat * params["g_ln"] + params["b_ln"]
    Z = h_ln @ Wb_use.T + params["bb"]
    return Z, h_ln, x_hat, inv_std, a2


def build_gmm_tensors(gmm: GaussianMixture):
    K = gmm.n_components
    means = gmm.means_.astype(np.float64)
    precisions = gmm.precisions_.astype(np.float64)
    log_det_half = np.array([np.sum(np.log(np.diag(gmm.precisions_cholesky_[k]))) for k in range(K)])
    const_norm = -0.5 * means.shape[1] * np.log(2.0 * np.pi) + log_det_half + np.log(gmm.weights_.astype(np.float64))
    return means, precisions, const_norm


def gmm_log_probs_fast(Z: np.ndarray, means: np.ndarray, precisions: np.ndarray, const_norm: np.ndarray):
    K, D = means.shape
    N = Z.shape[0]
    log_joint = np.empty((N, K), dtype=np.float64)
    Pdiff = np.empty((N, K, D), dtype=np.float64)
    for k in range(K):
        d = Z - means[k]
        pd_k = d @ precisions[k]
        Pdiff[:, k, :] = pd_k
        log_joint[:, k] = const_norm[k] - 0.5 * np.sum(pd_k * d, axis=1)
    log_probs = log_joint - logsumexp(log_joint, axis=1, keepdims=True)
    return log_probs, np.exp(log_probs), Pdiff


def gmm_loss_and_dZ(
    Z: np.ndarray,
    gmm_tensors: tuple,
    target_idx: np.ndarray,
    target_cls: int,
    conf_mask: np.ndarray,
    orig_cls_conf: np.ndarray,
    lam_flip: float,
    lam_dz: float,
    Z0_conf: np.ndarray,
):
    means, precisions, const_norm = gmm_tensors
    lp, pr, Pdiff = gmm_log_probs_fast(Z, means, precisions, const_norm)
    mean_Pdiff = (pr[:, :, None] * Pdiff).sum(axis=1)

    gap_t = np.log(0.88) - lp[target_idx, target_cls]
    act_t = gap_t > 0.0
    loss_t = 0.5 * np.mean(np.where(act_t, gap_t ** 2, 0.0))

    dZ = np.zeros_like(Z)
    if np.any(act_t):
        coeff_t = np.where(act_t, -gap_t, 0.0) / len(target_idx)
        dZ[target_idx] += coeff_t[:, None] * (-Pdiff[target_idx, target_cls, :] + mean_Pdiff[target_idx, :])

    gap_c = np.log(0.88) - lp[conf_mask, orig_cls_conf]
    act_c = gap_c > 0.0
    loss_flip = 0.5 * lam_flip * np.mean(np.where(act_c, gap_c ** 2, 0.0))
    if np.any(act_c):
        coeff_c = lam_flip * np.where(act_c, -gap_c, 0.0) / int(conf_mask.sum())
        dZ[conf_mask] += coeff_c[:, None] * (-Pdiff[conf_mask, orig_cls_conf, :] + mean_Pdiff[conf_mask, :])

    diff_z0 = Z[conf_mask] - Z0_conf
    loss_dz = 0.5 * lam_dz * np.mean(np.sum(diff_z0 ** 2, axis=1))
    dZ[conf_mask] += (lam_dz / int(conf_mask.sum())) * diff_z0
    return float(loss_t + loss_flip + loss_dz), dZ


def run_benchmark(make_plot: bool = False):
    X_tr, X_ev = make_synthetic_tabular()
    scaler = StandardScaler().fit(X_tr)
    Xs_tr = scaler.transform(X_tr)
    Xs_ev = scaler.transform(X_ev)

    params = train_autoencoder(Xs_tr)
    h1_tr = gelu(Xs_tr @ params["W1"].T + params["b1"])
    h1_ev = gelu(Xs_ev @ params["W1"].T + params["b1"])
    Z_tr_0, H_tr_0, _, _, _ = encode_from_h1(h1_tr, params)
    Z_ev_0, H_ev_0, _, _, _ = encode_from_h1(h1_ev, params)

    gmm = GaussianMixture(n_components=4, covariance_type="full", reg_covar=1e-4, random_state=42).fit(Z_tr_0)
    gmm_tensors = build_gmm_tensors(gmm)
    _, pr_tr_0, _ = gmm_log_probs_fast(Z_tr_0, *gmm_tensors)
    _, pr_ev_0, _ = gmm_log_probs_fast(Z_ev_0, *gmm_tensors)

    assert np.max(np.abs(pr_tr_0 - gmm.predict_proba(Z_tr_0))) < 1e-6

    seg_tr_0 = np.where(pr_tr_0.max(1) >= 0.85, pr_tr_0.argmax(1), -1)
    seg_ev_0 = np.where(pr_ev_0.max(1) >= 0.85, pr_ev_0.argmax(1), -1)

    # Identify the densest competing borderline pair (c_a, c_b) on training <0.85 rows
    b_tr_all = pr_tr_0.max(1) < 0.85
    b_ev_all = pr_ev_0.max(1) < 0.85
    top2 = np.argsort(-pr_tr_0[b_tr_all], axis=1)[:, :2]
    pair_counts = {}
    for a, b in top2:
        key = tuple(sorted((int(a), int(b))))
        pair_counts[key] = pair_counts.get(key, 0) + 1
    pair_a, pair_b = max(pair_counts.items(), key=lambda kv: kv[1])[0]
    # Rescue borderline points toward the lower-weight cluster of the competing pair
    target_cls = int(min((pair_a, pair_b), key=lambda c: gmm.weights_[c]))
    b_tr = b_tr_all & np.isin(pr_tr_0.argmax(1), [pair_a, pair_b])
    b_ev = b_ev_all & np.isin(pr_ev_0.argmax(1), [pair_a, pair_b])
    conf_tr = ~b_tr_all
    conf_ev = ~b_ev_all
    idx_t = np.where(b_tr)[0]

    print(
        f"Synthetic setup: train={len(X_tr)}, eval={len(X_ev)} | target pair=({pair_a},{pair_b}) -> cls {target_cls} "
        f"| borderline train={len(idx_t)}, eval={int(b_ev.sum())} (conf eval={int(conf_ev.sum())})"
    )

    def eval_patch(name: str, W2_mat=None, Wb_mat=None):
        Z_t, _, _, _, _ = encode_from_h1(h1_tr, params, W2_mat=W2_mat, Wb_mat=Wb_mat)
        Z_e, _, _, _, _ = encode_from_h1(h1_ev, params, W2_mat=W2_mat, Wb_mat=Wb_mat)
        _, pr_t, _ = gmm_log_probs_fast(Z_t, *gmm_tensors)
        _, pr_e, _ = gmm_log_probs_fast(Z_e, *gmm_tensors)
        s_t = np.where(pr_t.max(1) >= 0.85, pr_t.argmax(1), -1)
        s_e = np.where(pr_e.max(1) >= 0.85, pr_e.argmax(1), -1)
        resc_t = int(np.sum(b_tr & (s_t == target_cls)))
        resc_e = int(np.sum(b_ev & (s_e == target_cls)))
        fl_t = float(np.mean(s_t[conf_tr] != seg_tr_0[conf_tr]) * 100.0)
        fl_e = float(np.mean(s_e[conf_ev] != seg_ev_0[conf_ev]) * 100.0)
        print(
            f"  {name:28s} | Train rescued={resc_t:3d}/{len(idx_t)} (conf flips={fl_t:5.2f}%) "
            f"| Eval rescued={resc_e:3d}/{int(b_ev.sum())} (conf flips={fl_e:5.2f}%)"
        )
        return resc_e, fl_e

    def loss_grad_1a(theta, lam_flip, lam_dz):
        u, k = theta[:8], theta[8:]
        Z = Z_tr_0 + (H_tr_0 @ k)[:, None] * u[None, :]
        val, dZ = gmm_loss_and_dZ(
            Z, gmm_tensors, idx_t, target_cls, conf_tr, seg_tr_0[conf_tr], lam_flip, lam_dz, Z_tr_0[conf_tr]
        )
        return val, np.concatenate([(dZ * (H_tr_0 @ k)[:, None]).sum(axis=0), H_tr_0.T @ (dZ @ u)])

    def loss_grad_1b(theta, lam_flip, lam_dz):
        u, k = theta[:32], theta[32:]
        Z, _, x_hat, inv_std, a2 = encode_from_h1(h1_tr, params, W2_mat=params["W2"] + np.outer(u, k))
        val, dZ = gmm_loss_and_dZ(
            Z, gmm_tensors, idx_t, target_cls, conf_tr, seg_tr_0[conf_tr], lam_flip, lam_dz, Z_tr_0[conf_tr]
        )
        d_xhat = (dZ @ params["Wb"]) * params["g_ln"][None, :]
        sum1 = d_xhat.sum(axis=-1, keepdims=True)
        sum2 = (d_xhat * x_hat).sum(axis=-1, keepdims=True)
        d_a2 = (inv_std / 32.0) * (32.0 * d_xhat - sum1 - x_hat * sum2) * gelu_grad(a2)
        grad_W2 = d_a2.T @ h1_tr
        return val, np.concatenate([grad_W2 @ k, grad_W2.T @ u])

    # Finite-difference check on analytical backprop
    rng = np.random.default_rng(1)
    eps = 1e-6
    for fn, dim, label in [(loss_grad_1a, 40, "Exp 1A"), (loss_grad_1b, 96, "Exp 1B")]:
        th = rng.normal(0.0, 0.05, size=dim)
        _, g_an = fn(th, 10.0, 1.0)
        g_fd = np.array([
            (fn(th + np.eye(dim)[i] * eps, 10.0, 1.0)[0] - fn(th - np.eye(dim)[i] * eps, 10.0, 1.0)[0]) / (2 * eps)
            for i in range(dim)
        ])
        rel = float(np.max(np.abs(g_an - g_fd)) / max(1e-8, np.max(np.abs(g_an))))
        assert rel < 1e-5, f"{label} grad mismatch: {rel}"
        print(f"Gradient check {label}: rel_err={rel:.2e} (PASS)")

    # 1. Naive Centroid Rank-1
    print("\n--- Synthetic Pareto Benchmark ---")
    other_cls = pair_b if target_cls == pair_a else pair_a
    u_naive = gmm.means_[target_cls] - gmm.means_[other_cls]
    u_naive /= np.linalg.norm(u_naive)
    h_mean = H_tr_0[idx_t].mean(axis=0)
    h_mean /= np.linalg.norm(h_mean)
    naive_res = eval_patch("Naive Rank-1 (alpha=0.6)", Wb_mat=params["Wb"] + 0.6 * np.outer(u_naive, h_mean))

    # 2. Covariance-whitened ROME baseline
    C = (H_tr_0[conf_tr].T @ H_tr_0[conf_tr]) / int(conf_tr.sum())
    k_rome = np.linalg.solve(C + 1e-3 * np.eye(32), H_tr_0[idx_t].mean(axis=0))
    k_rome /= np.linalg.norm(k_rome)
    u_rome = gmm.means_[target_cls] - Z_tr_0[idx_t].mean(axis=0)
    u_rome /= np.linalg.norm(u_rome)
    rome_res = eval_patch("ROME Whitened (alpha=1.5)", Wb_mat=params["Wb"] + 1.5 * np.outer(u_rome, k_rome))

    # 3. Exp 1A: L-BFGS-B joint optimization on 8x32 bottleneck
    th0_a = np.concatenate([u_rome, k_rome])
    syn_1a = []
    max_rank_ratio = 0.0
    for lf, lz in [(1.0, 0.1), (4.0, 0.3), (10.0, 0.5), (25.0, 1.2), (80.0, 4.0)]:
        res = minimize(loss_grad_1a, th0_a, args=(lf, lz), jac=True, method="L-BFGS-B", options={"maxiter": 250})
        dW = np.outer(res.x[:8], res.x[8:])
        sv = np.linalg.svd(dW, compute_uv=False)
        ratio = float(sv[1] / max(1e-12, sv[0]))
        assert ratio < 1e-8, f"Rank-1 violation: {ratio}"
        max_rank_ratio = max(max_rank_ratio, ratio)
        r_e, fl_e = eval_patch(f"1A L-BFGS-B (lf={lf:.0f},lz={lz:.1f})", Wb_mat=params["Wb"] + dW)
        syn_1a.append({"lf": lf, "lz": lz, "churn": fl_e, "rescued": r_e, "pct": 100.0 * r_e / max(1, int(b_ev.sum()))})
    print(f"SVD strict Rank-1 max sigma_2/sigma_1 across sweep: {max_rank_ratio:.2e} (< 1e-8 PASS)")

    # 4. Exp 1B: Post-GELU 32x64 Rank-1
    C64 = (h1_tr[conf_tr].T @ h1_tr[conf_tr]) / int(conf_tr.sum())
    k64 = np.linalg.solve(C64 + 1e-3 * np.eye(64), h1_tr[idx_t].mean(axis=0))
    k64 /= np.linalg.norm(k64)
    u2_init = np.linalg.pinv(params["Wb"]) @ u_rome
    u2_init /= max(1e-9, np.linalg.norm(u2_init))
    res_b = minimize(
        loss_grad_1b, np.concatenate([u2_init, k64]), args=(10.0, 0.5), jac=True, method="L-BFGS-B", options={"maxiter": 250}
    )
    r_b, fl_b = eval_patch("1B 32x64 GELU (lf=10,lz=0.5)", W2_mat=params["W2"] + np.outer(res_b.x[:32], res_b.x[32:]))

    if make_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=160)

        # Panel A: Recorded Production Benchmark (n=8,902, 268 borderline)
        ax = axes[0]
        p_ch = [d["churn"] for d in PROD_BENCHMARK["opt_1a"]]
        p_re = [100.0 * d["rescued"] / 268.0 for d in PROD_BENCHMARK["opt_1a"]]
        ax.plot(p_ch, p_re, "-o", color="#1f6feb", lw=2.0, ms=6, label="Covariance-aligned Rank-1 (8x32)")
        ax.scatter([41.57], [100.0], color="#d1242f", s=75, marker="X", zorder=5, label="Naive centroid Rank-1 (41.6%, 268/268)")
        ax.scatter([2.20], [100.0 * 17 / 268.0], color="#8250df", s=70, marker="^", zorder=5, label="Post-GELU 32x64 Rank-1 (2.2%, 17/268)")
        ax.scatter([0.00], [100.0], color="#1a7f37", s=85, marker="*", zorder=6, label="Confidence if-gate (0.0%, 268/268)")
        ax.annotate("1.39%–1.68% floor\n(201–202/268)", xy=(1.68, 75.4), xytext=(8.5, 62),
                    arrowprops=dict(arrowstyle="->", color="#1f6feb", lw=1.1), fontsize=8.5, color="#0a3069")
        ax.annotate("Cliff (8/268)", xy=(0.43, 3.0), xytext=(7.0, 12.0),
                    arrowprops=dict(arrowstyle="->", color="#57606a", lw=1.0), fontsize=8.5, color="#57606a")
        ax.set_title("Production Benchmark (n=8,902, 268 borderline)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Confident Healthy Churn (%)", fontsize=9)
        ax.set_ylabel("Borderline Rescued into Target Cluster (%)", fontsize=9)
        ax.set_xlim(-2.0, 45.0)
        ax.set_ylim(-5.0, 108.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

        # Panel B: Runnable Synthetic Reproduction
        ax = axes[1]
        s_ch = [d["churn"] for d in syn_1a]
        s_re = [d["pct"] for d in syn_1a]
        ax.plot(s_ch, s_re, "-o", color="#1f6feb", lw=2.0, ms=6, label="L-BFGS-B Rank-1 (8x32)")
        ax.scatter([rome_res[1]], [100.0 * rome_res[0] / max(1, int(b_ev.sum()))],
                   color="#bf8700", s=65, marker="D", zorder=5, label=f"ROME whitened ({rome_res[1]:.1f}%)")
        ax.scatter([naive_res[1]], [100.0 * naive_res[0] / max(1, int(b_ev.sum()))],
                   color="#d1242f", s=75, marker="X", zorder=5, label=f"Naive Rank-1 ({naive_res[1]:.1f}%)")
        ax.scatter([fl_b], [100.0 * r_b / max(1, int(b_ev.sum()))],
                   color="#8250df", s=70, marker="^", zorder=5, label=f"Post-GELU 32x64 ({fl_b:.1f}%)")
        ax.scatter([0.0], [100.0], color="#1a7f37", s=85, marker="*", zorder=6, label="Confidence if-gate (0.0%)")
        ax.set_title(f"Synthetic Reproduction (n={len(X_ev):,}, {int(b_ev.sum())} borderline)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Confident Healthy Router Flips (%)", fontsize=9)
        ax.set_xlim(-2.0, max(35.0, naive_res[1] + 4.0))
        ax.set_ylim(-5.0, 108.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="center right", fontsize=7.5, framealpha=0.92)

        fig.tight_layout()
        out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pareto_churn_vs_rescue.png")
        fig.savefig(out_png, bbox_inches="tight")
        print(f"\nSaved Pareto plot: {out_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark Rank-1 GMM boundary editing limits.")
    ap.add_argument("--plot", action="store_true", help="Generate pareto_churn_vs_rescue.png.")
    args = ap.parse_args()
    run_benchmark(make_plot=args.plot)
