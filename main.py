# ============================================================
# SWORD-Net v2++ : Orthogonal-Latent Tabular Learner
# Benchmarks vs strong baselines on real + synthetic datasets
# Upgrades:
#  - Correct whitening (L^{-1}), EMA with shrinkage, orthogonality diagnostics
#  - Cross-correlation loss on whitened latents
#  - Dataset-adaptive K_max and K* + cardinality penalty
#  - Optional RFF head for curvature (classification)
#  - Regression: y-standardization + frozen Ridge shortcut (never-worse-than-linear)
#  - Noise-aware task loss schedule; fixed AUC computation
#  - Clean LightGBM fit via callbacks (no 'verbose' kwarg)
# ============================================================

import sys, time, math, random, os, warnings, gc, subprocess
warnings.filterwarnings("ignore")

# Add supress all warning from lightGBB
os.environ["PYTHONWARNINGS"] = "ignore"



# ---------- Optional installs ----------
xgb_ok, lgbm_ok = False, False
try:
    import xgboost as xgb
    xgb_ok = True
except Exception:
    try:
        print("[Setup] Installing xgboost ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost>=1.7.6"], check=True)
        import xgboost as xgb
        xgb_ok = True
    except Exception as e:
        print("[WARN] xgboost unavailable:", e)

try:
    import lightgbm as lgb
    lgbm_ok = True
except Exception:
    try:
        print("[Setup] Installing lightgbm ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm>=3.3.0"], check=True)
        import lightgbm as lgb
        lgbm_ok = True
    except Exception as e:
        print("[WARN] lightgbm unavailable:", e)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.datasets import load_breast_cancer, load_wine, load_digits, load_diabetes
from sklearn.datasets import make_classification, make_regression, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, balanced_accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score
)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

# ------------------ Controls ------------------
SEED = random.randint(0, 2**32-1)
N_REPEATS = 1
USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")
FAST_MODE = False  # set True for quicker smoke tests

np.random.seed(SEED); random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"[Env] Device: {DEVICE} | Seed: {SEED}")

# ----------------- Utilities -----------------
def flip_labels(y: np.ndarray, rate: float, num_classes: int, seed: int) -> np.ndarray:
    if rate <= 0: return y.copy()
    rng = np.random.RandomState(seed)
    y2 = y.copy()
    n = len(y2); k = int(rate * n)
    idx = rng.choice(n, size=k, replace=False)
    for i in idx:
        old = y2[i]
        choices = list(range(num_classes))
        choices.remove(old)
        y2[i] = rng.choice(choices)
    return y2

def timer():
    t0 = time.time()
    return lambda: time.time() - t0

# ----------------- Metrics -----------------
def cls_metrics(y_true, y_pred, proba=None) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    bal = balanced_accuracy_score(y_true, y_pred)
    auc = np.nan
    try:
        if proba is not None:
            if isinstance(proba, np.ndarray) and proba.ndim == 2:
                if proba.shape[1] == 2:
                    auc = roc_auc_score(y_true, proba[:, 1])
                else:
                    auc = roc_auc_score(y_true, proba, multi_class="ovr")
            else:
                auc = roc_auc_score(y_true, proba)
    except Exception:
        pass
    return {"acc": acc, "f1_macro": f1m, "bal_acc": bal, "auc": auc}

def reg_metrics(y_true, y_pred) -> dict:
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {"rmse": rmse, "mae": mae, "r2": r2}

# ----------------- Datasets -----------------
def build_datasets():
    ds = []

    # Real classification
    X,y = load_breast_cancer(return_X_y=True)
    ds.append(dict(name="BreastCancer", task="classification", X=X.astype(np.float32), y=y.astype(int),
                   scenarios=[dict(tag="clean", flip_train=0.0, flip_val=0.0, flip_test=0.0)]))

    X,y = load_wine(return_X_y=True)
    ds.append(dict(name="Wine", task="classification", X=X.astype(np.float32), y=y.astype(int),
                   scenarios=[dict(tag="clean", flip_train=0.0, flip_val=0.0, flip_test=0.0)]))

    X,y = load_digits(return_X_y=True)
    ds.append(dict(name="Digits", task="classification", X=X.astype(np.float32), y=y.astype(int),
                   scenarios=[dict(tag="clean", flip_train=0.0, flip_val=0.0, flip_test=0.0)]))

    # Real regression
    X,y = load_diabetes(return_X_y=True)
    ds.append(dict(name="Diabetes", task="regression", X=X.astype(np.float32), y=y.astype(np.float32),
                   scenarios=[dict(tag="clean")]))

    # Synthetic classification (hard, high-D, noisy)
    X,y = make_classification(n_samples=4000, n_features=150, n_informative=10,
                              n_redundant=10, n_repeated=1, n_classes=2,
                              n_clusters_per_class=1, class_sep=0.3,
                              flip_y=0.0, weights=[0.5,0.5], random_state=SEED, shuffle=True)
    ds.append(dict(name="SynHard150", task="classification", X=X.astype(np.float32), y=y.astype(int),
                   scenarios=[
                       dict(tag="noisy_test", flip_train=0.15, flip_val=0.15, flip_test=0.15),
                       dict(tag="clean_test", flip_train=0.15, flip_val=0.15, flip_test=0.0),
                   ]))

    # Synthetic classification (moons + noise feats)
    Xm, ym = make_moons(n_samples=4000, noise=0.30, random_state=SEED)
    noise = np.random.RandomState(SEED).normal(size=(Xm.shape[0], 48)).astype(np.float32)
    X = np.hstack([Xm.astype(np.float32), noise])
    y = ym.astype(int)
    ds.append(dict(name="MoonsNoise50", task="classification", X=X, y=y,
                   scenarios=[
                       dict(tag="noisy_test", flip_train=0.10, flip_val=0.10, flip_test=0.10),
                       dict(tag="clean_test", flip_train=0.10, flip_val=0.10, flip_test=0.0),
                   ]))

    # Synthetic regression (low SNR)
    X,y = make_regression(n_samples=4000, n_features=200, n_informative=10,
                          noise=25.0, random_state=SEED)
    ds.append(dict(name="RegLowSNR", task="regression", X=X.astype(np.float32), y=y.astype(np.float32),
                   scenarios=[dict(tag="clean")]))

    return ds

# ----------------- Robust losses -----------------
def ce_with_label_smoothing(logits, targets, ls=0.1):
    C = logits.size(1)
    with torch.no_grad():
        true = torch.zeros_like(logits)
        true.fill_(ls / (C - 1))
        true.scatter_(1, targets.unsqueeze(1), 1 - ls)
    logp = F.log_softmax(logits, dim=1)
    return -(true * logp).sum(dim=1).mean()

def gce_loss(logits, targets, q=0.7):
    p = F.softmax(logits, dim=1)
    p_y = p[torch.arange(p.size(0), device=logits.device), targets].clamp(min=1e-12)
    if q == 0: return (-torch.log(p_y)).mean()
    return ((1.0 - p_y.pow(q)) / q).mean()

def binary_entropy_sum(p, eps=1e-8):
    return -(p*torch.log(p+eps) + (1-p)*torch.log(1-p+eps)).sum()

def crosscorr_loss(zw, eps=1e-5):
    # zw: whitened latents (B,K)
    B, K = zw.shape
    z = (zw - zw.mean(0)) / (zw.std(0) + eps)
    C = (z.T @ z) / max(B-1, 1)
    off = C - torch.diag(torch.diag(C))
    return (off**2).sum()

# ----------------- Hard-Concrete Gate -----------------
class HardConcreteGate(nn.Module):
    def __init__(self, k, temperature=2/3, gamma=-0.1, zeta=1.1, init_log_alpha=0.0):
        super().__init__()
        self.k = k
        self.temperature = temperature
        self.gamma = gamma
        self.zeta = zeta
        self.log_alpha = nn.Parameter(torch.full((k,), init_log_alpha))
        self.register_buffer("_log_ratio", torch.tensor(math.log(-gamma / zeta)))

    def forward(self, batch_size, training=True):
        if training:
            u = torch.rand(batch_size, self.k, device=self.log_alpha.device)
            s = torch.sigmoid((torch.log(u) - torch.log(1-u) + self.log_alpha) / self.temperature)
        else:
            s = torch.sigmoid(self.log_alpha).unsqueeze(0).expand(batch_size, -1)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        return torch.clamp(s_bar, 0.0, 1.0)

    def expected_l0(self):
        return torch.sigmoid(self.log_alpha - self.temperature * self._log_ratio).clamp(0,1)

    def gate_probs(self):
        p = torch.sigmoid(self.log_alpha)
        s_bar = p * (self.zeta - self.gamma) + self.gamma
        return torch.clamp(s_bar, 0.0, 1.0)

# ----------------- Whitening helpers -----------------
def chol_whiten(z, mu, C, eps=1e-3):
    """
    Whitening: y = L^{-1}(z - mu), where C + eps I = L L^T, L lower-triangular.
    """
    zc = z - mu
    K = C.size(0)
    L = torch.linalg.cholesky(C + eps * torch.eye(K, device=C.device))  # lower-triangular
    Y = torch.linalg.solve_triangular(L, zc.T, upper=False)  # L^{-1} @ zc.T
    return Y.T

# ----------------- SWORD-Net v2++ -----------------
class SWORDNetV2(nn.Module):
    def __init__(self, in_dim, k_max, hidden=256, task_type="classification", n_classes=2,
                 l0_temp=2/3, l0_gamma=-0.1, l0_zeta=1.1,
                 init_log_alpha_feat=-0.5, init_log_alpha_lat=-1.0,
                 ema_momentum=0.99, whiten_eps=1e-3, cov_shrink=0.1,
                 use_rff_head=True, rff_dim=256, rff_sigma=1.0):
        super().__init__()
        self.in_dim = in_dim
        self.k_max = k_max
        self.task_type = task_type
        self.n_classes = n_classes
        self.use_rff_head = use_rff_head if task_type == "classification" else False
        self.rff_dim = rff_dim
        self.rff_sigma = rff_sigma

        # Feature gate and encoder
        self.fgate = HardConcreteGate(in_dim, temperature=l0_temp, gamma=l0_gamma, zeta=l0_zeta,
                                      init_log_alpha=init_log_alpha_feat)
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, k_max)
        )

        # Whitening buffers
        self.register_buffer("running_mu", torch.zeros(k_max))
        self.register_buffer("running_cov", torch.eye(k_max))
        self.ema_momentum = ema_momentum
        self.whiten_eps = whiten_eps
        self.cov_shrink = cov_shrink

        # Latent gate
        self.lgate = HardConcreteGate(k_max, temperature=l0_temp, gamma=l0_gamma, zeta=l0_zeta,
                                      init_log_alpha=init_log_alpha_lat)

        # Decoder (group lasso on columns)
        self.dec = nn.Linear(k_max, in_dim, bias=False)

        # Head
        head_in = k_max + (rff_dim if self.use_rff_head else 0)
        head_out = n_classes if task_type == "classification" else 1
        self.head = nn.Linear(head_in, head_out)

        # RFF params (frozen)
        if self.use_rff_head:
            self.register_buffer("rff_W", torch.randn(k_max, self.rff_dim) / self.rff_sigma)
            self.register_buffer("rff_b", 2*math.pi*torch.rand(self.rff_dim))

        nn.init.xavier_uniform_(self.dec.weight)
        nn.init.xavier_uniform_(self.head.weight)

    def _update_ema(self, z):
        with torch.no_grad():
            m = z.mean(dim=0)
            zc = z - m
            C = (zc.T @ zc) / (max(z.size(0) - 1, 1))
            mom = self.ema_momentum
            raw = mom * self.running_cov + (1 - mom) * C
            # Simple diagonal shrinkage for stability
            d = torch.diag(torch.diag(raw))
            self.running_cov = (1 - self.cov_shrink) * raw + self.cov_shrink * d
            self.running_mu = mom * self.running_mu + (1 - mom) * m

    def forward(self, x, training=True):
        gf = self.fgate(x.size(0), training=training)  # (B,p)
        xg = x * gf
        z = self.enc(xg)

        if training:
            self._update_ema(z)
        mu, C = self.running_mu, self.running_cov
        z_white = chol_whiten(z, mu, C, eps=self.whiten_eps)

        gl = self.lgate(x.size(0), training=training)   # (B,K)
        eta = z_white * gl

        with torch.no_grad():
            gp_lat = self.lgate.gate_probs().detach()   # (K,)

        # Decoder with gated columns
        w_dec_eff  = self.dec.weight * gp_lat.unsqueeze(0)  # (p,K)
        x_hat  = F.linear(eta, w_dec_eff, bias=None)

        # Head (optionally with RFF features)
        if self.use_rff_head:
            proj = eta @ self.rff_W + self.rff_b
            rff = math.sqrt(2.0/self.rff_dim) * torch.cos(proj)
            feats = torch.cat([eta, rff], dim=1)
            w = self.head.weight
            # Gate only the first k_max columns (latent part)
            w_eff = w.clone()
            w_eff[:, :self.k_max] = w_eff[:, :self.k_max] * gp_lat.unsqueeze(0)
            out = F.linear(feats, w_eff, self.head.bias)
        else:
            w_head_eff = self.head.weight * gp_lat.unsqueeze(0)
            out = F.linear(eta, w_head_eff, self.head.bias)

        return out, x_hat, eta, z_white, gl, gf

# ----------------- SWORD helpers -----------------
def group_lasso_decoder(dec_layer: nn.Linear, eps=1e-12):
    W = dec_layer.weight  # (p, k)
    col_l2 = torch.sqrt((W**2).sum(dim=0) + eps)
    return col_l2.sum(), col_l2

def fisher_center_loss(eta, y, task_type="classification", m=2.0):
    if eta.size(0) < 4:
        return eta.new_tensor(0.0), eta.new_tensor(0.0)
    if task_type == "classification":
        classes = torch.unique(y)
        means = []
        within = eta.new_tensor(0.0)
        for c in classes:
            mask = (y == c)
            if mask.sum() < 2: continue
            mu_c = eta[mask].mean(dim=0)
            means.append(mu_c)
            within = within + ((eta[mask] - mu_c)**2).sum(dim=1).mean()
        between = eta.new_tensor(0.0)
        if len(means) >= 2:
            cnt = 0
            for i in range(len(means)):
                for j in range(i+1, len(means)):
                    d = (means[i] - means[j]).pow(2).sum().sqrt()
                    between = between + F.relu(m - d)
                    cnt += 1
            between = between / max(cnt, 1)
        return within, between
    else:
        mu = eta.mean(dim=0)
        within = ((eta - mu)**2).sum(dim=1).mean()
        return within, eta.new_tensor(0.0)

def count_k_eff(model: SWORDNetV2):
    with torch.no_grad():
        p = model.lgate.expected_l0().clamp(0,1)                     # (K,)
        if model.use_rff_head:
            head_cols = model.head.weight[:, :model.k_max]
        else:
            head_cols = model.head.weight
        head_col = torch.sqrt((head_cols**2).sum(dim=0))             # (K,)
        eff = (p * head_col).cpu().numpy()
        thr = np.percentile(eff, 60) if np.any(eff > 0) else 0.0
        k_eff = int((eff > thr).sum())
    return k_eff

def whiten_offdiag(model: SWORDNetV2, X_val_scaled: np.ndarray, batch=512):
    xb = torch.tensor(X_val_scaled[:batch], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        z = model.enc(xb * model.fgate(xb.size(0), training=False))
        zw = chol_whiten(z, model.running_mu, model.running_cov, eps=model.whiten_eps)
        zc = zw - zw.mean(dim=0, keepdim=True)
        C = (zc.T @ zc) / (max(zw.size(0)-1, 1))
        d = torch.sqrt(torch.diag(C) + 1e-8)
        Corr = C / (d.unsqueeze(1)*d.unsqueeze(0) + 1e-8)
        off = (Corr - torch.diag(torch.diag(Corr))).abs().max().item()
    return off

# ----------------- Baseline registries -----------------
def clf_models_registry(n_classes: int):
    models = {}
    models["LogisticRegression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=SEED, n_jobs=-1))
    ])
    models["SVM_RBF"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=1.0, gamma="scale", probability=True, random_state=SEED))
    ])
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=400 if not FAST_MODE else 200, max_depth=None, max_features="sqrt",
        n_jobs=-1, random_state=SEED
    )
    models["ExtraTrees"] = ExtraTreesClassifier(
        n_estimators=400 if not FAST_MODE else 200, max_depth=None, max_features="sqrt",
        n_jobs=-1, random_state=SEED
    )
    models["GradBoost"] = GradientBoostingClassifier(
        learning_rate=0.05, n_estimators=400 if not FAST_MODE else 200, random_state=SEED
    )
    if xgb_ok:
        if n_classes == 2:
            models["XGBoost"] = xgb.XGBClassifier(
                n_estimators=500 if not FAST_MODE else 300, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, objective="binary:logistic",
                eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1
            )
        else:
            models["XGBoost"] = xgb.XGBClassifier(
                n_estimators=600 if not FAST_MODE else 400, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
                num_class=n_classes, eval_metric="mlogloss", tree_method="hist",
                random_state=SEED, n_jobs=-1
            )
    if lgbm_ok:
        if n_classes == 2:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=600 if not FAST_MODE else 400, learning_rate=0.05, max_depth=-1,
                subsample=0.8, colsample_bytree=0.8, objective="binary", random_state=SEED, n_jobs=-1
            )
        else:
            models["LightGBM"] = lgb.LGBMClassifier(
                n_estimators=700 if not FAST_MODE else 500, learning_rate=0.05, max_depth=-1,
                subsample=0.8, colsample_bytree=0.8, objective="multiclass",
                num_class=n_classes, random_state=SEED, n_jobs=-1
            )
    models["MLP"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(256,128), activation="relu",
                              learning_rate_init=1e-3, alpha=1e-4,
                              max_iter=400 if not FAST_MODE else 200,
                              early_stopping=True, random_state=SEED))
    ])
    return models

def reg_models_registry():
    models = {}
    models["Ridge"] = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=1.0, random_state=SEED))
    ])
    models["SVR_RBF"] = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", SVR(C=1.0, gamma="scale"))
    ])
    models["RandomForestReg"] = RandomForestRegressor(
        n_estimators=400 if not FAST_MODE else 200, max_depth=None, max_features="sqrt",
        n_jobs=-1, random_state=SEED
    )
    models["ExtraTreesReg"] = ExtraTreesRegressor(
        n_estimators=400 if not FAST_MODE else 200, max_depth=None, max_features="sqrt",
        n_jobs=-1, random_state=SEED
    )
    models["GradBoostReg"] = GradientBoostingRegressor(
        learning_rate=0.05, n_estimators=400 if not FAST_MODE else 200, random_state=SEED
    )
    if xgb_ok:
        models["XGBoostReg"] = xgb.XGBRegressor(
            n_estimators=800 if not FAST_MODE else 500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
            tree_method="hist", random_state=SEED, n_jobs=-1
        )
    if lgbm_ok:
        models["LightGBMReg"] = lgb.LGBMRegressor(
            n_estimators=800 if not FAST_MODE else 500, learning_rate=0.05, max_depth=-1,
            subsample=0.8, colsample_bytree=0.8, objective="l2",
            random_state=SEED, n_jobs=-1
        )
    models["MLPReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", MLPRegressor(hidden_layer_sizes=(256,128), activation="relu",
                             learning_rate_init=1e-3, alpha=1e-4,
                             max_iter=400 if not FAST_MODE else 200,
                             early_stopping=True, random_state=SEED))
    ])
    return models

# ----------------- SWORD hyperparams (base) -----------------
BASE_CFG = dict(
    EPOCHS=(90 if not FAST_MODE else 60),
    BATCH_SIZE=256, LR=1e-3, WD=1e-4, LOG_EVERY=10,
    LAMBDA_REC=0.02, LAMBDA_GROUP=1e-3,
    LAMBDA_L0_LAT=2e-3, LAMBDA_L0_FEAT=2e-3, ANNEAL_FRAC=0.7, LAMBDA_ENT=1e-4,
    LAMBDA_XCORR=1e-3,                # cross-corr penalty on whitened latents
    LAMBDA_K=5e-4,                    # cardinality penalty toward K*
    FISHER_WITHIN=1e-2, FISHER_MARGIN=1e-2, FISHER_M=2.0,
    EMA_MOM_BIG=0.99, EMA_MOM_SMALL=0.95, WHITEN_EPS=1e-3, COV_SHRINK=0.1,
    ALPHA_CE_CLEAN=1.0, LS_EPS_CLEAN=0.0,
    ALPHA_CE_NOISY=0.6, LS_EPS_NOISY=0.1, GCE_Q=0.7,
    USE_RFF_HEAD=True, RFF_DIM=256, RFF_SIGMA=1.0,
    HUBER_DELTA=1.0, LAMBDA_RESID=1e-4  # regression residual penalty
)

# ----------------- Training: classification -----------------
def train_sword_v2_classification(X_train, y_train, X_val, y_val, noisy, cfg_base):
    # Dataset-adaptive latent budget
    p = X_train.shape[1]
    K_MAX = min(64, max(8, math.ceil(0.5 * p)))
    K_STAR = min(max(4, math.ceil(0.3 * p)), 32)

    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train).astype(np.float32)
    Xva = scaler.transform(X_val).astype(np.float32)

    # noise-aware loss schedule
    ALPHA_CE = cfg_base["ALPHA_CE_NOISY"] if noisy else cfg_base["ALPHA_CE_CLEAN"]
    LS_EPS   = cfg_base["LS_EPS_NOISY"]   if noisy else cfg_base["LS_EPS_CLEAN"]

    EMA_MOM = cfg_base["EMA_MOM_SMALL"] if X_train.shape[0] < 2000 else cfg_base["EMA_MOM_BIG"]

    model = SWORDNetV2(
        in_dim=p, k_max=K_MAX, hidden=256, n_classes=int(np.unique(y_train).size),
        task_type="classification",
        ema_momentum=EMA_MOM, whiten_eps=cfg_base["WHITEN_EPS"], cov_shrink=cfg_base["COV_SHRINK"],
        use_rff_head=cfg_base["USE_RFF_HEAD"], rff_dim=cfg_base["RFF_DIM"], rff_sigma=cfg_base["RFF_SIGMA"]
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg_base["LR"], weight_decay=cfg_base["WD"])

    B = cfg_base["BATCH_SIZE"]; E = cfg_base["EPOCHS"]; LOG_EVERY = cfg_base["LOG_EVERY"]
    ANNEAL_EPOCHS = int(E * cfg_base["ANNEAL_FRAC"])

    tr_ld = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(y_train, dtype=torch.long)),
        batch_size=B, shuffle=True
    )
    va_Xt = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    best_val, best_state = 0.0, None
    t0 = time.time()

    for epoch in range(1, E+1):
        model.train()
        l0_coeff_lat  = cfg_base["LAMBDA_L0_LAT"]  * min(1.0, epoch / max(1, ANNEAL_EPOCHS))
        l0_coeff_feat = cfg_base["LAMBDA_L0_FEAT"] * min(1.0, epoch / max(1, ANNEAL_EPOCHS))

        m_task=m_rec=m_group=m_l0=m_ent=m_fwi=m_fbe=m_xc=m_card=0.0; steps=0
        for xb, yb in tr_ld:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            opt.zero_grad()
            logits, xhat, eta, z_white, gl, gf = model(xb, training=True)

            loss_ce  = ce_with_label_smoothing(logits, yb, ls=LS_EPS)
            loss_gce = gce_loss(logits, yb, q=cfg_base["GCE_Q"]) if noisy else 0.0*loss_ce
            loss_task = ALPHA_CE * loss_ce + (1 - ALPHA_CE) * loss_gce

            loss_rec  = F.mse_loss(xhat, xb)
            group_pen, _ = group_lasso_decoder(model.dec)
            exp_l0_lat  = model.lgate.expected_l0().sum()
            exp_l0_feat = model.fgate.expected_l0().sum()
            ent_lat  = binary_entropy_sum(model.lgate.gate_probs())
            ent_feat = binary_entropy_sum(model.fgate.gate_probs())
            f_within, f_between = fisher_center_loss(eta, yb, task_type="classification", m=cfg_base["FISHER_M"])
            loss_xcorr = crosscorr_loss(z_white)

            # cardinality penalty toward K*
            pi = model.lgate.expected_l0()
            card_pen = (pi.sum() - K_STAR)**2

            loss = (loss_task
                    + cfg_base["LAMBDA_REC"] * loss_rec
                    + cfg_base["LAMBDA_GROUP"] * group_pen
                    + l0_coeff_lat  * exp_l0_lat
                    + l0_coeff_feat * exp_l0_feat
                    + cfg_base["LAMBDA_ENT"] * (ent_lat + ent_feat)
                    + cfg_base["FISHER_WITHIN"] * f_within
                    + cfg_base["FISHER_MARGIN"] * f_between
                    + cfg_base["LAMBDA_XCORR"] * loss_xcorr
                    + cfg_base["LAMBDA_K"] * card_pen)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            m_task+=loss_task.item(); m_rec+=loss_rec.item(); m_group+=group_pen.item()
            m_l0+=(exp_l0_lat.item()+exp_l0_feat.item()); m_ent+=(ent_lat.item()+ent_feat.item())
            m_fwi+=f_within.item(); m_fbe+=f_between.item(); m_xc+=loss_xcorr.item(); m_card+=card_pen.item()
            steps+=1

        # Val
        model.eval()
        with torch.no_grad():
            logits, *_ = model(va_Xt, training=False)
            prob = F.softmax(logits, dim=1).cpu().numpy()
            pred = prob.argmax(axis=1)
        vm = cls_metrics(y_val, pred, prob)
        if vm["acc"] > best_val:
            best_val = vm["acc"]
            best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}

        if epoch % LOG_EVERY == 0 or epoch == 1:
            offdiag = whiten_offdiag(model, Xva)
            k_eff = count_k_eff(model)
            print(f"[SWORDv2/E{epoch:03d}] task={m_task/steps:.4f} rec={m_rec/steps:.4f} "
                  f"group={m_group/steps:.4f} xcorr={m_xc/steps:.4f} card={m_card/steps:.4f} "
                  f"L0exp={m_l0/steps:.2f} ent={m_ent/steps:.2f} Fisher(w={m_fwi/steps:.4f}, b={m_fbe/steps:.4f}) "
                  f"| Val acc={vm['acc']:.4f} AUC={vm['auc']:.4f} | k_eff~{k_eff} "
                  f"| max|off(whiten)|={offdiag:.3e}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k,v in best_state.items()})
    train_time = time.time() - t0

    # return also K_STAR to log with card penalty context
    return model, scaler, train_time, dict(K_MAX=K_MAX, K_STAR=K_STAR)

# ----------------- Training: regression -----------------
def train_sword_v2_regression(X_train, y_train, X_val, y_val, cfg_base):
    p = X_train.shape[1]
    K_MAX = min(64, max(8, math.ceil(0.5 * p)))
    K_STAR = min(max(4, math.ceil(0.3 * p)), 32)

    x_scaler = StandardScaler().fit(X_train)
    Xtr = x_scaler.transform(X_train).astype(np.float32)
    Xva = x_scaler.transform(X_val).astype(np.float32)

    # Standardize y
    y_mean, y_std = float(np.mean(y_train)), float(np.std(y_train) + 1e-8)
    ytr_std = ((y_train - y_mean) / y_std).astype(np.float32)
    yva_std = ((y_val   - y_mean) / y_std).astype(np.float32)

    # Frozen Ridge shortcut on standardized y
    ridge = Ridge(alpha=1.0, random_state=SEED).fit(Xtr, ytr_std)
    w_r = torch.tensor(ridge.coef_.reshape(-1,1), dtype=torch.float32, device=DEVICE)
    b_r = torch.tensor([ridge.intercept_], dtype=torch.float32, device=DEVICE)

    EMA_MOM = cfg_base["EMA_MOM_SMALL"] if X_train.shape[0] < 2000 else cfg_base["EMA_MOM_BIG"]

    model = SWORDNetV2(
        in_dim=p, k_max=K_MAX, hidden=256, n_classes=1,
        task_type="regression",
        ema_momentum=EMA_MOM, whiten_eps=cfg_base["WHITEN_EPS"], cov_shrink=cfg_base["COV_SHRINK"],
        use_rff_head=False
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg_base["LR"], weight_decay=cfg_base["WD"])
    huber = nn.HuberLoss(delta=cfg_base["HUBER_DELTA"])

    B = cfg_base["BATCH_SIZE"]; E = cfg_base["EPOCHS"]; LOG_EVERY = cfg_base["LOG_EVERY"]
    ANNEAL_EPOCHS = int(E * cfg_base["ANNEAL_FRAC"])

    tr_ld = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr_std.reshape(-1,1), dtype=torch.float32)),
        batch_size=B, shuffle=True
    )
    va_Xt = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    y_val_t = torch.tensor(yva_std.reshape(-1,1), dtype=torch.float32, device=DEVICE)

    best_val, best_state = -1e9, None
    t0 = time.time()

    for epoch in range(1, E+1):
        model.train()
        l0_coeff_lat  = cfg_base["LAMBDA_L0_LAT"]  * min(1.0, epoch / max(1, ANNEAL_EPOCHS))
        l0_coeff_feat = cfg_base["LAMBDA_L0_FEAT"] * min(1.0, epoch / max(1, ANNEAL_EPOCHS))

        m_task=m_rec=m_group=m_l0=m_ent=m_xc=m_card=m_res=0.0; steps=0
        for xb, yb in tr_ld:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            opt.zero_grad()

            # Frozen linear shortcut (standardized scale)
            y_lin = xb @ w_r + b_r  # (B,1), no grad

            pred_lat, xhat, eta, z_white, gl, gf = model(xb, training=True)  # pred_lat is residual
            y_pred = y_lin + pred_lat

            loss_task = huber(y_pred, yb)
            loss_rec  = F.mse_loss(xhat, xb)
            group_pen, _ = group_lasso_decoder(model.dec)
            exp_l0_lat  = model.lgate.expected_l0().sum()
            exp_l0_feat = model.fgate.expected_l0().sum()
            ent_lat  = binary_entropy_sum(model.lgate.gate_probs())
            ent_feat = binary_entropy_sum(model.fgate.gate_probs())
            loss_xcorr = crosscorr_loss(z_white)
            pi = model.lgate.expected_l0()
            card_pen = (pi.sum() - K_STAR)**2

            # small penalty on residual magnitude
            loss_resid = (pred_lat**2).mean()

            loss = (loss_task
                    + cfg_base["LAMBDA_RESID"] * loss_resid
                    + cfg_base["LAMBDA_REC"] * loss_rec
                    + cfg_base["LAMBDA_GROUP"] * group_pen
                    + l0_coeff_lat  * exp_l0_lat
                    + l0_coeff_feat * exp_l0_feat
                    + cfg_base["LAMBDA_ENT"] * (ent_lat + ent_feat)
                    + cfg_base["LAMBDA_XCORR"] * loss_xcorr
                    + cfg_base["LAMBDA_K"] * card_pen)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            m_task+=loss_task.item(); m_rec+=loss_rec.item(); m_group+=group_pen.item()
            m_l0+=(exp_l0_lat.item()+exp_l0_feat.item()); m_ent+=(ent_lat.item()+ent_feat.item())
            m_xc+=loss_xcorr.item(); m_card+=card_pen.item(); m_res+=loss_resid.item(); steps+=1

        # Val R2 (de-standardize inside metrics computation)
        model.eval()
        with torch.no_grad():
            y_lin_va = va_Xt @ w_r + b_r
            pred_lat_va, *_ = model(va_Xt, training=False)
            y_pred_std = (y_lin_va + pred_lat_va).cpu().numpy().reshape(-1)
            y_pred = y_pred_std * y_std + y_mean
            y_val_raw = y_val  # non-standardized target
            r2 = r2_score(y_val_raw, y_pred)

        if r2 > best_val:
            best_val = r2
            best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}

        if epoch % LOG_EVERY == 0 or epoch == 1:
            offdiag = whiten_offdiag(model, Xva)
            print(f"[SWORDv2-REG/E{epoch:03d}] huber={m_task/steps:.4f} rec={m_rec/steps:.4f} "
                  f"group={m_group/steps:.4f} xcorr={m_xc/steps:.4f} card={m_card/steps:.4f} "
                  f"res={m_res/steps:.6f} L0exp={m_l0/steps:.2f} ent={m_ent/steps:.2f} "
                  f"| Val R2={r2:.4f} | max|off(whiten)|={offdiag:.3e}")

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k,v in best_state.items()})
    train_time = time.time() - t0

    # Pack helpers for test-time inversion
    reg_helper = dict(x_scaler=x_scaler, y_mean=y_mean, y_std=y_std, w_r=w_r, b_r=b_r,
                      K_MAX=K_MAX, K_STAR=K_STAR)
    return model, reg_helper, train_time

def sword_predict_proba(model, X_scaled):
    xb = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
    model.eval()
    with torch.no_grad():
        out, *_ = model(xb, training=False)
        proba = F.softmax(out, dim=1).cpu().numpy()
    return proba

def sword_predict_reg(model, X_scaled, reg_helper):
    xb = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
    w_r, b_r = reg_helper["w_r"], reg_helper["b_r"]
    y_mean, y_std = reg_helper["y_mean"], reg_helper["y_std"]
    model.eval()
    with torch.no_grad():
        y_lin = xb @ w_r + b_r
        pred_lat, *_ = model(xb, training=False)
        y_pred_std = (y_lin + pred_lat).cpu().numpy().reshape(-1)
        y_pred = y_pred_std * y_std + y_mean
    return y_pred

# ----------------- Runner -----------------
def run_benchmark():
    results = []
    datasets = build_datasets()
    print(f"[Run] Datasets: {[d['name'] for d in datasets]} | Repeats: {N_REPEATS}")

    for d in datasets:
        name = d["name"]; task = d["task"]; X = d["X"]; y = d["y"]
        scenarios = d["scenarios"]

        print("\n" + "="*70)
        print(f"[Dataset] {name} | task={task} | X={X.shape} | y classes/var={len(np.unique(y)) if task=='classification' else 'reg'}")
        for sc in scenarios:
            tag = sc["tag"]
            print(f"\n--- Scenario: {name}::{tag} ---")

            for rep in range(N_REPEATS):
                rep_seed = SEED + rep
                if task == "classification":
                    X_trainval, X_test, y_trainval, y_test_clean = train_test_split(
                        X, y, test_size=0.2, stratify=y, random_state=rep_seed
                    )
                    X_train, X_val, y_train_clean, y_val_clean = train_test_split(
                        X_trainval, y_trainval, test_size=0.125, stratify=y_trainval, random_state=rep_seed
                    )
                    ft, fv, fte = sc.get("flip_train", 0.0), sc.get("flip_val", 0.0), sc.get("flip_test", 0.0)
                    n_classes = len(np.unique(y))
                    y_train = flip_labels(y_train_clean, ft, n_classes, rep_seed+100)
                    y_val   = flip_labels(y_val_clean,   fv, n_classes, rep_seed+200)
                    y_test  = flip_labels(y_test_clean,  fte, n_classes, rep_seed+300)
                    noisy = (ft > 0) or (fv > 0)
                    if fte > 0:
                        print(f"[Note] Noisy test flips={fte:.2f} → theoretical max accuracy ≤ {1.0 - fte:.2f}")
                else:
                    X_trainval, X_test, y_trainval, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=rep_seed
                    )
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_trainval, y_trainval, test_size=0.125, random_state=rep_seed
                    )

                # Scaled copies for linear-ish baselines
                scaler = StandardScaler().fit(X_train)
                X_train_s = scaler.transform(X_train).astype(np.float32)
                X_val_s   = scaler.transform(X_val).astype(np.float32)
                X_test_s  = scaler.transform(X_test).astype(np.float32)

                # --- Baselines ---
                print("[Train] Baselines ...")
                if task == "classification":
                    baselines = clf_models_registry(len(np.unique(y)))
                    for mname, model in baselines.items():
                        t = timer()
                        try:
                            # scaled for LR/SVM/MLP, raw for tree-based
                            if mname in ["LogisticRegression", "SVM_RBF", "MLP"]:
                                Xtr, Xva, Xte = X_train_s, X_val_s, X_test_s
                            else:
                                Xtr, Xva, Xte = X_train,   X_val,   X_test

                            if mname == "XGBoost" and xgb_ok:
                                model.fit(Xtr, y_train, eval_set=[(Xva, y_val)],
                                          verbose=False)
                            elif mname.startswith("LightGBM") and lgbm_ok:
                                try:
                                    model.fit(Xtr, y_train, eval_set=[(Xva, y_val)],
                                              callbacks=[lgb.early_stopping(40 if not FAST_MODE else 20, verbose=False),
                                                         lgb.log_evaluation(0)])
                                except TypeError:
                                    model.fit(Xtr, y_train, eval_set=[(Xva, y_val)])
                            else:
                                model.fit(Xtr, y_train)
                            train_time = t()

                            # Predict / proba for metrics
                            if hasattr(model, "predict_proba"):
                                proba = model.predict_proba(Xte)
                                y_pred = proba.argmax(axis=1)
                                auc_input = proba[:,1] if proba.shape[1] == 2 else proba
                                metrics = cls_metrics(y_test, y_pred, auc_input)
                            else:
                                if hasattr(model, "decision_function"):
                                    df = model.decision_function(Xte)
                                    if len(np.unique(y)) == 2:
                                        p1 = 1/(1+np.exp(-df))
                                        proba = np.vstack([1-p1, p1]).T
                                    else:
                                        e = np.exp(df - df.max(axis=1, keepdims=True))
                                        proba = e / e.sum(axis=1, keepdims=True)
                                    y_pred = proba.argmax(axis=1)
                                    metrics = cls_metrics(y_test, y_pred, proba[:,1] if proba.shape[1]==2 else proba)
                                else:
                                    y_pred = model.predict(Xte)
                                    metrics = cls_metrics(y_test, y_pred, None)

                            print(f"  - {mname:>12s} | acc={metrics['acc']:.4f} AUC={metrics['auc']:.4f} "
                                  f"F1m={metrics['f1_macro']:.4f} BalAcc={metrics['bal_acc']:.4f} "
                                  f"| train={train_time:.2f}s")
                            results.append(dict(dataset=name, scenario=tag, repeat=rep, task=task, model=mname, **metrics,
                                                train_s=train_time))
                        except Exception as e:
                            print(f"  - {mname:>12s} | SKIPPED ({e})")

                    # --- SWORD-Net v2++ (classification) ---
                    print("[Train] SWORD-Net v2++ (classification) ...")
                    sword, sw_scaler, tr_s, aux = train_sword_v2_classification(X_train, y_train, X_val, y_val, noisy, BASE_CFG)
                    Xte_s = sw_scaler.transform(X_test).astype(np.float32)
                    proba = sword_predict_proba(sword, Xte_s)
                    y_pred = proba.argmax(axis=1)
                    metrics = cls_metrics(y_test, y_pred, proba[:,1] if proba.shape[1]==2 else proba)
                    k_eff = count_k_eff(sword)
                    offdiag = whiten_offdiag(sword, sw_scaler.transform(X_val).astype(np.float32))
                    print(f"[SWORDv2/Test] acc={metrics['acc']:.4f} AUC={metrics['auc']:.4f} "
                          f"F1m={metrics['f1_macro']:.4f} BalAcc={metrics['bal_acc']:.4f} "
                          f"| k_eff~{k_eff} | max|off(whiten)|={offdiag:.3e} "
                          f"| K_MAX={aux['K_MAX']} K*={aux['K_STAR']} | train={tr_s:.2f}s")
                    results.append(dict(dataset=name, scenario=tag, repeat=rep, task=task, model="SWORD-Net v2++",
                                        **metrics, train_s=tr_s))

                else:
                    # Regression baselines
                    baselines = reg_models_registry()
                    for mname, model in baselines.items():
                        t = timer()
                        try:
                            if mname in ["Ridge", "SVR_RBF", "MLPReg"]:
                                Xtr, Xva, Xte = X_train_s, X_val_s, X_test_s
                            else:
                                Xtr, Xva, Xte = X_train,   X_val,   X_test

                            if mname == "XGBoostReg" and xgb_ok:
                                model.fit(Xtr, y_train, eval_set=[(Xva, y_val)], verbose=False,
                                          early_stopping_rounds=(40 if not FAST_MODE else 20))
                            elif mname == "LightGBMReg" and lgbm_ok:
                                try:
                                    model.fit(Xtr, y_train, eval_set=[(Xva, y_val)],
                                              callbacks=[lgb.early_stopping(40 if not FAST_MODE else 20, verbose=False),
                                                         lgb.log_evaluation(0)])
                                except TypeError:
                                    model.fit(Xtr, y_train, eval_set=[(Xva, y_val)])
                            else:
                                model.fit(Xtr, y_train)
                            train_time = t()

                            y_pred = model.predict(Xte)
                            metrics = reg_metrics(y_test, y_pred)
                            print(f"  - {mname:>12s} | RMSE={metrics['rmse']:.3f} MAE={metrics['mae']:.3f} "
                                  f"R2={metrics['r2']:.3f} | train={train_time:.2f}s")
                            results.append(dict(dataset=name, scenario=tag, repeat=rep, task=task, model=mname,
                                                **metrics, train_s=train_time))
                        except Exception as e:
                            print(f"  - {mname:>12s} | SKIPPED ({e})")

                    # --- SWORD-Net v2++ (regression) ---
                    print("[Train] SWORD-Net v2++ (regression) ...")
                    sword, reg_helper, tr_s = train_sword_v2_regression(X_train, y_train, X_val, y_val, BASE_CFG)
                    Xte_s = reg_helper["x_scaler"].transform(X_test).astype(np.float32)
                    y_pred = sword_predict_reg(sword, Xte_s, reg_helper)
                    metrics = reg_metrics(y_test, y_pred)
                    offdiag = whiten_offdiag(sword, reg_helper["x_scaler"].transform(X_val).astype(np.float32))
                    print(f"[SWORDv2/Test] RMSE={metrics['rmse']:.3f} MAE={metrics['mae']:.3f} "
                          f"R2={metrics['r2']:.3f} | max|off(whiten)|={offdiag:.3e} "
                          f"| K_MAX={reg_helper['K_MAX']} K*={reg_helper['K_STAR']} | train={tr_s:.2f}s")
                    results.append(dict(dataset=name, scenario=tag, repeat=rep, task=task, model="SWORD-Net v2++",
                                        **metrics, train_s=tr_s))

                gc.collect()
                if USE_GPU: torch.cuda.empty_cache()

    # -------------- Summaries --------------
    df = pd.DataFrame(results)
    df_cls = df[df["task"]=="classification"].copy()
    df_reg = df[df["task"]=="regression"].copy()

    def summarize_cls(df_cls, key="acc"):
        if df_cls.empty: return pd.DataFrame()
        return df_cls.pivot_table(index=["dataset","scenario"], columns="model", values=key, aggfunc="mean")

    def summarize_reg(df_reg, key="r2"):
        if df_reg.empty: return pd.DataFrame()
        return df_reg.pivot_table(index=["dataset","scenario"], columns="model", values=key, aggfunc="mean")

    print("\n" + "="*70)
    if not df_cls.empty:
        print("[Summary] Classification — Test Accuracy")
        print(summarize_cls(df_cls, "acc").round(3))
        print("\n[Summary] Classification — Test AUC")
        print(summarize_cls(df_cls, "auc").round(3))
    if not df_reg.empty:
        print("\n[Summary] Regression — Test R2")
        print(summarize_reg(df_reg, "r2").round(3))

    os.makedirs("./benchmark_results", exist_ok=True)
    df.to_csv("./benchmark_results/results_all.csv", index=False)
    print("\n[Saved] ./benchmark_results/results_all.csv")

# ----------------- GO -----------------
run_benchmark()
