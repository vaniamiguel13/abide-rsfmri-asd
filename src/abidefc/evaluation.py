"""Subject-grouped cross-validation, metrics with subject-level bootstrap CIs, and
label-permutation tests.

Evaluation unit: the session. ABIDE subjects can contribute several runs, so every split
and every bootstrap resample is done by subject; a subject never appears in both train
and test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import make_features
from .labels import Task


class LowRankLogistic(ClassifierMixin, BaseEstimator):
    """Logistic regression whose edge weights are low rank: score = sum_k u_k' T v_k + w'c + b, with
    T the (standardised) tangent matrix rebuilt from the first n_rois*(n_rois-1)/2 columns and c the
    remaining columns (confounds). Learns 2 x rank weights per region instead of one per edge; L2 on
    U, V (a nuclear-norm surrogate) and w. Class-balanced loss, L-BFGS."""

    def __init__(self, n_rois=232, rank=2, alpha=1.0, seed=0, max_iter=300, device="auto"):
        self.n_rois, self.rank, self.alpha, self.seed, self.max_iter = n_rois, rank, alpha, seed, max_iter
        self.device = device   # "auto": PyTorch on a GPU when available, else NumPy/SciPy on the CPU

    @staticmethod
    def _gpu():
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _fit_torch(self, T, C, y, w, th0):
        """Same objective as the SciPy path, minimised with PyTorch L-BFGS (strong Wolfe) on a GPU.
        Parallel workers are spread over the visible GPUs by process id."""
        import os, torch, torch.nn.functional as F
        dev = f"cuda:{os.getpid() % torch.cuda.device_count()}"
        R, K = self.n_rois, self.rank
        Tt = torch.tensor(T, device=dev); Ct = torch.tensor(C, dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.float32, device=dev); wt = torch.tensor(w, dtype=torch.float32, device=dev)
        th = torch.tensor(th0, dtype=torch.float32, device=dev)
        U = th[:R * K].reshape(R, K).clone().requires_grad_(); V = th[R * K:2 * R * K].reshape(R, K).clone().requires_grad_()
        wc = th[2 * R * K:-1].clone().requires_grad_(); b = th[-1:].clone().requires_grad_()
        opt = torch.optim.LBFGS([U, V, wc, b], lr=1, max_iter=self.max_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

        def closure():
            opt.zero_grad()
            s = ((Tt @ V) * U).sum((1, 2)) + Ct @ wc + b
            loss = (wt * F.binary_cross_entropy_with_logits(s, yt, reduction="none")).sum() \
                + 0.5 * self.alpha * ((U ** 2).sum() + (V ** 2).sum() + (wc ** 2).sum())
            loss.backward()
            return loss

        opt.step(closure)
        out = torch.cat([U.detach().ravel(), V.detach().ravel(), wc.detach(), b.detach()]).double().cpu().numpy()
        del Tt; torch.cuda.empty_cache()
        return out

    def _split(self, X):
        from nilearn.connectome import vec_to_sym_matrix
        Z = ((X - self.mu_) / self.sd_).astype(np.float32)
        L = self.n_rois * (self.n_rois - 1) // 2
        T = vec_to_sym_matrix(Z[:, :L], diagonal=np.zeros((len(Z), self.n_rois), np.float32))
        return T.astype(np.float32), Z[:, L:].astype(np.float64)

    def fit(self, X, y, groups=None):
        from scipy.optimize import minimize
        assert X.shape[1] >= self.n_rois * (self.n_rois - 1) // 2, "first columns must be the tangent vector"
        self.classes_ = np.unique(y)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        T, C = self._split(X)
        y = (np.asarray(y) == self.classes_[1]).astype(float)
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())) / len(y)   # balanced, sums to 1
        R, K, c = self.n_rois, self.rank, C.shape[1]

        def unpack(th):
            return th[:R * K].reshape(R, K), th[R * K:2 * R * K].reshape(R, K), th[2 * R * K:-1], th[-1]

        def f(th):
            U, V, wc, b = unpack(th)
            s = np.einsum("nab,ak,bk->n", T, U.astype(np.float32), V.astype(np.float32)).astype(float) + C @ wc + b
            p = 1 / (1 + np.exp(-s))
            loss = -(w * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum()
            g = w * (p - y)
            M = np.einsum("n,nab->ab", g.astype(np.float32), T).astype(float)
            reg = 0.5 * self.alpha * ((U ** 2).sum() + (V ** 2).sum() + (wc ** 2).sum())
            grad = np.concatenate([(M @ V + self.alpha * U).ravel(), (M @ U + self.alpha * V).ravel(),
                                   C.T @ g + self.alpha * wc, [g.sum()]])
            return loss + reg, grad

        th0 = np.random.default_rng(self.seed).normal(0, 0.01, 2 * R * K + c + 1)
        th0[2 * R * K:] = 0
        if self.device == "cuda" or (self.device == "auto" and self._gpu()):
            self.theta_ = self._fit_torch(T, C, y, w, th0)
        else:
            self.theta_ = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}).x
        U, V, _, _ = unpack(self.theta_)
        self.region_importance_ = np.sqrt((U ** 2).sum(1) + (V ** 2).sum(1))
        return self

    def decision_function(self, X):
        T, C = self._split(X)
        R, K = self.n_rois, self.rank
        th = self.theta_
        U, V, wc, b = th[:R * K].reshape(R, K), th[R * K:2 * R * K].reshape(R, K), th[2 * R * K:-1], th[-1]
        return np.einsum("nab,ak,bk->n", T, U.astype(np.float32), V.astype(np.float32)).astype(float) + C @ wc + b

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]



class PrototypeMixture(ClassifierMixin, BaseEstimator):
    """Distributional prototypes (mixture discriminant analysis): the tangent block (first
    n_rois*(n_rois-1)/2 columns) is standardised and reduced by PCA; each class is modelled by k
    spherical Gaussian prototypes (GMM). The log-density of a scan under every prototype (2k values)
    plus the remaining columns (confounds) feed a class-balanced logistic regression. k > 1 lets ASD
    (or TDC) consist of several subtypes, which a single linear boundary cannot represent."""

    def __init__(self, n_rois=232, n_pca=64, k=3, C=0.1, seed=0):
        self.n_rois, self.n_pca, self.k, self.C, self.seed = n_rois, n_pca, k, C, seed

    def _feats(self, X):
        L = self.n_rois * (self.n_rois - 1) // 2
        z = self.pca_.transform((X[:, :L] - self.mu_) / self.sd_)
        dens = np.hstack([g._estimate_weighted_log_prob(z) for g in self.gmms_])
        return np.hstack([dens, X[:, L:]])

    def fit(self, X, y, groups=None):
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        L = self.n_rois * (self.n_rois - 1) // 2
        assert X.shape[1] >= L, "first columns must be the tangent vector"
        self.classes_ = np.unique(y)
        self.mu_, self.sd_ = X[:, :L].mean(0), X[:, :L].std(0) + 1e-8
        self.pca_ = PCA(self.n_pca, svd_solver="randomized", random_state=self.seed).fit((X[:, :L] - self.mu_) / self.sd_)
        z = self.pca_.transform((X[:, :L] - self.mu_) / self.sd_)
        self.gmms_ = [GaussianMixture(self.k, covariance_type="spherical", reg_covar=1e-3, n_init=3,
                                      random_state=self.seed).fit(z[y == c]) for c in self.classes_]
        self.lr_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000))
        self.lr_.fit(self._feats(X), y)
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(self._feats(X))

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._feats(X))

    def predict(self, X):
        return self.lr_.predict(self._feats(X))



class SignConstrainedLogistic(ClassifierMixin, BaseEstimator):
    """L2 logistic regression whose tangent-edge weights must agree with the direction of the group
    difference in the TRAINING data: each standardised edge is multiplied by sign(mean ASD - mean
    TDC) and its weight constrained to be >= 0, so an edge that is higher in ASD can only push
    towards ASD when it increases. Confound columns (after the tangent block) are unconstrained.
    Same objective as sklearn's LogisticRegression (0.5||w||^2 + C * balanced log-loss); L-BFGS-B."""

    def __init__(self, n_rois=232, C=1.0, max_iter=1000):
        self.n_rois, self.C, self.max_iter = n_rois, C, max_iter

    def _z(self, X):
        Z = (X - self.mu_) / self.sd_
        Z[:, :self.L_] *= self.sign_
        return Z

    def fit(self, X, y, groups=None):
        from scipy.optimize import minimize
        self.L_ = self.n_rois * (self.n_rois - 1) // 2
        assert X.shape[1] >= self.L_, "first columns must be the tangent vector"
        self.classes_ = np.unique(y)
        yb = (np.asarray(y) == self.classes_[1]).astype(float)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        Z0 = (X - self.mu_) / self.sd_
        d = Z0[yb == 1, :self.L_].mean(0) - Z0[yb == 0, :self.L_].mean(0)
        self.sign_ = np.where(d >= 0, 1.0, -1.0)
        Z = self._z(X)
        sw = np.where(yb == 1, len(yb) / (2 * yb.sum()), len(yb) / (2 * (len(yb) - yb.sum())))
        p = Z.shape[1]

        def f(th):
            w, b = th[:p], th[p]
            s = Z @ w + b
            q = 1 / (1 + np.exp(-s))
            loss = self.C * (sw * (np.logaddexp(0, s) - yb * s)).sum() + 0.5 * w @ w
            g = self.C * sw * (q - yb)
            return loss, np.concatenate([Z.T @ g + w, [g.sum()]])

        bounds = [(0, None)] * self.L_ + [(None, None)] * (p - self.L_ + 1)
        th = minimize(f, np.zeros(p + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": self.max_iter}).x
        self.coef_, self.intercept_ = th[:p], th[p]
        return self

    def decision_function(self, X):
        return self._z(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class ElasticNetLogisticGPU(ClassifierMixin, BaseEstimator):
    """Class-balanced elastic-net logistic regression with sklearn's objective
    C * sum_i sw_i * logloss_i + (1 - l1_ratio)/2 ||w||^2 + l1_ratio ||w||_1 (intercept unpenalised),
    minimised by FISTA with adaptive restart in PyTorch (a GPU when visible, spread by process id).
    Far faster than saga on 27k edges, which makes an l1_ratio x C grid affordable."""

    def __init__(self, C=0.1, l1_ratio=0.5, max_iter=5000, tol=1e-5, device="auto"):
        self.C, self.l1_ratio, self.max_iter, self.tol, self.device = C, l1_ratio, max_iter, tol, device

    def fit(self, X, y, groups=None):
        import os, torch
        dev = self.device
        if dev == "auto":
            dev = f"cuda:{os.getpid() % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
        self.classes_ = np.unique(y)
        yb = (np.asarray(y) == self.classes_[1]).astype(float)
        sw = np.where(yb == 1, len(yb) / (2 * yb.sum()), len(yb) / (2 * (len(yb) - yb.sum())))
        Xt = torch.tensor(np.asarray(X, dtype=float), device=dev)
        yt, cw = torch.tensor(yb, device=dev), torch.tensor(self.C * sw, device=dev)
        p = Xt.shape[1]
        r1, r2 = self.l1_ratio, 1 - self.l1_ratio
        v = torch.ones(p + 1, dtype=Xt.dtype, device=dev)          # power iteration for ||[X 1]||_2^2
        for _ in range(50):
            u = Xt @ v[:p] + v[p]
            v = torch.cat([Xt.T @ u, u.sum()[None]]); v = v / v.norm()
        u = Xt @ v[:p] + v[p]
        L = cw.max().item() / 4 * (u @ u).item() * 1.01 + r2   # Lipschitz constant of the smooth part

        def grad(th):
            r = cw * (torch.sigmoid(Xt @ th[:p] + th[p]) - yt)
            return torch.cat([Xt.T @ r + r2 * th[:p], r.sum()[None]])

        x = torch.zeros(p + 1, dtype=Xt.dtype, device=dev); z, t = x.clone(), 1.0
        for self.n_iter_ in range(1, self.max_iter + 1):
            g = z - grad(z) / L
            x_new = torch.cat([torch.sign(g[:p]) * torch.clamp(g[:p].abs() - r1 / L, min=0), g[p:]])
            if ((z - x_new) @ (x_new - x)).item() > 0:   # adaptive restart (O'Donoghue & Candes 2015)
                t = 1.0
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = x_new + (t - 1) / t_new * (x_new - x)
            dx = (x_new - x).abs().max().item()
            x, t = x_new, t_new
            if dx <= self.tol * max(x.abs().max().item(), 1e-8):
                break
        th = x.cpu().numpy()
        self.coef_, self.intercept_ = th[:p], th[p]
        del Xt
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


# models whose inner CV groups by site (scanner_manufacturer), so hyperparameters are chosen for
# transfer to unseen sites rather than to unseen subjects of seen sites
SITE_TUNED = {"logregsite", "enetgrid", "pcaenet"}


def make_model(name: str, seed: int):
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    if name == "enetgrid":
        # l1_ratio near 0 (ridge-like) to 0.5, C over 5 decades; GPU solver makes the 20-point grid cheap
        pipe = make_pipeline(StandardScaler(), ElasticNetLogisticGPU())
        grid = {"elasticnetlogisticgpu__l1_ratio": [0.01, 0.1, 0.25, 0.5],
                "elasticnetlogisticgpu__C": np.logspace(-4, 0, 5)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name == "pcaenet":
        # PCA of the tangent edges fitted inside the fold (as in the PC epigenetic clocks), confounds
        # passed through; elastic net on the components. PCs are not rescaled, so low-variance ones
        # are shrunk more.
        from sklearn.compose import ColumnTransformer
        from sklearn.decomposition import PCA
        from sklearn.pipeline import Pipeline
        L = 232 * 231 // 2
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("pca", ColumnTransformer([("pca", PCA(svd_solver="randomized", random_state=seed), slice(0, L))],
                                      remainder="passthrough")),
            ("clf", ElasticNetLogisticGPU())])
        grid = {"pca__pca__n_components": [50, 100, 200, 300], "clf__l1_ratio": [0.05, 0.5],
                "clf__C": np.logspace(-3, 0, 4)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name in ("logreg", "logregsite", "logregsw"):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000),
        )
        grid = {"logisticregression__C": np.logspace(-4, 1, 6)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name == "mlp":
        # One hidden layer of 64 units on the standardised features; the L2 penalty is tuned in
        # the same inner CV as logreg; the penalty, not early stopping, controls overfitting.
        from sklearn.neural_network import MLPClassifier
        pipe = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64,), batch_size=64, learning_rate_init=1e-3,
                          max_iter=200, random_state=seed),
        )
        grid = {"mlpclassifier__alpha": np.logspace(-1, 2, 4)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name == "signlr":
        # edge weights forced to follow the training-fold direction of the ASD-TDC difference
        return GridSearchCV(SignConstrainedLogistic(), {"C": np.logspace(-4, 1, 6)}, cv=inner,
                            scoring="balanced_accuracy")
    if name == "enet":
        # sparse logistic regression: elastic net (l1_ratio > 0 sets most edge weights to zero)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(
            solver="saga", l1_ratio=0.5, class_weight="balanced", max_iter=3000, tol=1e-3, random_state=seed))
        # C < 0.01 zeroes every edge and C > 0.1 makes saga slow on 27k features; l1_ratio fixed at 0.5
        grid = {"logisticregression__C": np.logspace(-2, -1, 3)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name == "proto":
        # k prototypes per class (k = 1 is nearest-centroid-like); k and C tuned in the inner CV.
        return GridSearchCV(PrototypeMixture(seed=seed), {"k": [1, 3, 5], "C": [0.01, 0.1, 1.0]},
                            cv=inner, scoring="balanced_accuracy")
    if name.startswith("lowrank"):
        # "lowrank" = rank 2; "lowrank4" = rank 4. Penalty tuned in the same inner CV as logreg.
        est = LowRankLogistic(rank=int(name[7:] or 2), seed=seed)
        return GridSearchCV(est, {"alpha": np.logspace(-3, 1, 5)}, cv=inner, scoring="balanced_accuracy")
    if name == "svm":
        # RBF-kernel SVM on the standardised features (gamma = 1 / (n_features * var), sklearn's
        # "scale"); C tuned in the same inner CV as logreg; Platt-scaled probabilities.
        from sklearn.svm import SVC
        pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale", class_weight="balanced",
                                                   probability=True, random_state=seed))
        grid = {"svc__C": np.logspace(-1, 2, 4)}
        return GridSearchCV(pipe, grid, cv=inner, scoring="balanced_accuracy")
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=3,
            random_state=seed, n_jobs=-1,
        )
    if name in ("milattn", "milmean"):
        return MILClassifier(pool=name[3:], seed=seed)
    if name in ("bnt", "bntvrex"):
        return BNTClassifier(beta=10.0 if name == "bntvrex" else 0.0, seed=seed)
    if name == "logreglw":
        return LogRegLW(seed=seed)
    if name.startswith("logregvrex"):  # logregvrex1 / logregvrex10 / logregvrex100: beta in the name
        return LogRegVREx(beta=float(name[len("logregvrex"):]), seed=seed)
    if name in ("bnt2", "bnt2vrex"):
        return BNTClassifier(beta=10.0 if name == "bnt2vrex" else 0.0, readout="attn", batch_sites=8,
                             edge_drop=0.1, lr=1e-3, max_steps=1500, warmup=100, patience=150, seed=seed)
    raise ValueError(f"unknown model: {name}")


class MILClassifier(ClassifierMixin, BaseEstimator):
    """Multiple-instance classifier for WindowTangentBags (features 'wbag'): every window goes
    through a shared encoder (linear -> tanh -> dropout), windows are pooled into one session vector
    and a linear head gives the logit. pool='attn': gated attention pooling (Ilse, Tomczak & Welling,
    ICML 2018, PMLR 80:2127-2136), the session is described mostly by the windows the model finds
    informative; pool='mean': plain average of the windows (control, same network otherwise).
    Fixed hyperparameters (no tuning); class-balanced loss; early stopping on a random 15% of the
    training sessions; an ensemble of n_ens networks with different seeds is averaged. CPU torch."""

    def __init__(self, pool="attn", max_win=24, hidden=32, dropout=0.3, lr=1e-3, weight_decay=1e-2,
                 max_epochs=300, patience=30, n_ens=5, seed=0, threads=2):
        self.pool, self.max_win, self.hidden, self.dropout = pool, max_win, hidden, dropout
        self.lr, self.weight_decay, self.max_epochs, self.patience = lr, weight_decay, max_epochs, patience
        self.n_ens, self.seed, self.threads = n_ens, seed, threads

    def _bags(self, X):
        W = self.max_win
        K = (X.shape[1] - W) // W
        return X[:, :W * K].reshape(len(X), W, K), X[:, W * K:] > 0.5

    def _net(self, K):
        import torch
        from torch import nn
        h = self.hidden

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.Sequential(nn.Linear(K, h), nn.Tanh(), nn.Dropout(self.dropout))
                s.V, s.U, s.w = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, 1)
                s.head = nn.Linear(h, 1)

            def forward(s, B, M):
                H = s.enc(B)                                            # (n, W, h)
                if self.pool == "attn":
                    a = s.w(torch.tanh(s.V(H)) * torch.sigmoid(s.U(H))).squeeze(-1)
                else:
                    a = torch.zeros(M.shape, device=B.device)
                a = torch.softmax(a.masked_fill(~M, -1e9), dim=1)        # padded windows get weight 0
                return s.head((a.unsqueeze(-1) * H).sum(1)).squeeze(-1), a
        return Net()

    def fit(self, X, y, groups=None):
        import torch
        torch.set_num_threads(self.threads)
        self.classes_ = np.unique(y)
        y = (np.asarray(y) == self.classes_[1]).astype(np.float32)
        B, M = self._bags(np.asarray(X, dtype=np.float32))
        self.mu_, self.sd_ = B[M].mean(0), B[M].std(0) + 1e-6
        B = np.where(M[..., None], (B - self.mu_) / self.sd_, 0.0).astype(np.float32)
        Bt, Mt, yt = torch.from_numpy(B), torch.from_numpy(M), torch.from_numpy(y)
        pw = torch.tensor((1 - y).sum() / max(y.sum(), 1))
        rng = np.random.default_rng(self.seed)
        self.nets_ = []
        for e in range(self.n_ens):
            torch.manual_seed(self.seed * 100 + e)
            # shortcut: validation split by session, not subject (ABIDE has ~1 session per subject)
            va = np.zeros(len(y), bool)
            for c in (0, 1):
                k = np.flatnonzero(y == c)
                va[rng.choice(k, max(1, int(0.15 * len(k))), replace=False)] = True
            tr = torch.from_numpy(~va)
            vat = torch.from_numpy(va)
            net = self._net(B.shape[2])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            loss_f = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
            best, best_state, wait = np.inf, None, 0
            for _ in range(self.max_epochs):
                net.train()
                opt.zero_grad()
                loss = loss_f(net(Bt[tr], Mt[tr])[0], yt[tr])
                loss.backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(loss_f(net(Bt[vat], Mt[vat])[0], yt[vat]))
                if v < best - 1e-4:
                    best, wait = v, 0
                    best_state = {k: t.clone() for k, t in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.nets_.append(net)
        return self

    def _logits(self, X):
        import torch
        torch.set_num_threads(self.threads)
        B, M = self._bags(np.asarray(X, dtype=np.float32))
        B = np.where(M[..., None], (B - self.mu_) / self.sd_, 0.0).astype(np.float32)
        with torch.no_grad():
            out = [net(torch.from_numpy(B), torch.from_numpy(M)) for net in self.nets_]
        return np.mean([o[0].numpy() for o in out], 0), np.mean([o[1].numpy() for o in out], 0)

    def decision_function(self, X):
        return self._logits(X)[0]

    def attention(self, X):
        return self._logits(X)[1]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class BNTClassifier(ClassifierMixin, BaseEstimator):
    """Light Brain Network Transformer on the tangent matrix. X = the tangent upper triangle
    (nilearn sym_matrix_to_vec order, n_rois*(n_rois-1)/2 columns) followed by any extra columns
    (confounds). Edges are z-scored on the training sessions and put back into a symmetric matrix;
    node i's token is row i. Transformer encoder -> each node projected to node_out values ->
    flattened in node order (so node identity is kept) + extra columns -> linear head.
    Loss: mean over training sites of the class-balanced site risk, plus beta x the variance of the
    site risks (V-REx) over sites with >= min_site training sessions, switched on after `warmup`
    steps; beta = 0 is site-balanced ERM. Full-batch AdamW; early stopping on the plain weighted
    loss of a 15% stratified inner split of the training sessions; n_ens nets averaged.
    Variant (bnt2): readout="attn" pools the nodes with gated attention (a learned per-ROI embedding
    keeps node identity) instead of flattening; batch_sites > 0 trains on minibatches of batch_sites
    sites x batch_per_site sessions (half per class where the site has both), so every site in a
    batch has enough sessions for its V-REx risk; edge_drop zeroes that share of edges (symmetric)."""

    def __init__(self, n_rois=232, d=64, heads=4, layers=2, node_out=8, dropout=0.3, lr=3e-4,
                 weight_decay=1e-2, beta=0.0, warmup=50, min_site=10, max_steps=400, patience=40,
                 n_ens=3, seed=0, threads=2, device="auto", readout="flat", batch_sites=0, batch_per_site=8,
                 edge_drop=0.0):
        self.n_rois, self.d, self.heads, self.layers, self.node_out = n_rois, d, heads, layers, node_out
        self.dropout, self.lr, self.weight_decay, self.beta, self.warmup = dropout, lr, weight_decay, beta, warmup
        self.min_site, self.max_steps, self.patience, self.n_ens = min_site, max_steps, patience, n_ens
        self.seed, self.threads, self.device = seed, threads, device
        self.readout, self.batch_sites, self.batch_per_site, self.edge_drop = readout, batch_sites, batch_per_site, edge_drop

    def _split(self, X):
        R = self.n_rois
        z = (np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_
        L = R * (R - 1) // 2
        i, j = np.tril_indices(R, -1)
        A = np.zeros((len(z), R, R), np.float32)
        A[:, i, j] = z[:, :L]
        A[:, j, i] = z[:, :L]
        return A, z[:, L:]

    def _net(self, n_extra):
        import torch
        from torch import nn
        R, d, me = self.n_rois, self.d, self

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(R, d)
                layer = nn.TransformerEncoderLayer(d, me.heads, dim_feedforward=2 * d, dropout=me.dropout,
                                                   batch_first=True, norm_first=True)
                s.enc = nn.TransformerEncoder(layer, me.layers, enable_nested_tensor=False)
                s.drop = nn.Dropout(me.dropout)
                if me.readout == "attn":
                    s.pos = nn.Parameter(torch.randn(1, R, d) * 0.02)
                    s.V, s.U, s.w = nn.Linear(d, 32), nn.Linear(d, 32), nn.Linear(32, 1)
                    s.head = nn.Linear(d + n_extra, 1)
                else:
                    s.red = nn.Linear(d, me.node_out)
                    s.head = nn.Linear(R * me.node_out + n_extra, 1)

            def forward(s, A, E):
                if me.readout == "attn":
                    H = s.enc(s.inp(A) + s.pos)
                    a = torch.softmax(s.w(torch.tanh(s.V(H)) * torch.sigmoid(s.U(H))).squeeze(-1), dim=1)
                    z = s.drop((a.unsqueeze(-1) * H).sum(1))
                else:
                    z = s.drop(s.red(s.enc(s.inp(A))).flatten(1))
                return s.head(torch.cat([z, E], 1)).squeeze(-1)
        return Net()

    def _batch(self, idx, y, site, rng):
        sites = [c for c in np.unique(site[idx]) if (site[idx] == c).sum() >= 2]
        k, h, out = self.batch_per_site, self.batch_per_site // 2, []
        for c in rng.choice(sites, min(self.batch_sites, len(sites)), replace=False):
            m = idx[site[idx] == c]
            pos, neg = m[y[m] == 1], m[y[m] == 0]
            if len(pos) and len(neg):
                out += [rng.choice(pos, h, replace=len(pos) < h), rng.choice(neg, k - h, replace=len(neg) < k - h)]
            else:
                out.append(rng.choice(m, k, replace=len(m) < k))
        return np.concatenate(out)

    def _risk(self, loss, site, n_sites, beta, min_n):
        import torch
        tot = torch.zeros(n_sites, device=loss.device).index_add(0, site, loss)
        n = torch.bincount(site, minlength=n_sites).to(loss.dtype)
        r = tot[n > 0] / n[n > 0]
        big = r[n[n > 0] >= min_n]
        return r.mean() + (beta * big.var() if beta > 0 and len(big) > 1 else 0.0)

    def fit(self, X, y, groups=None, sites=None):
        import torch
        import torch.nn.functional as F
        torch.set_num_threads(self.threads)
        self.classes_ = np.unique(y)
        y = (np.asarray(y) == self.classes_[1]).astype(np.float32)
        X = np.asarray(X, dtype=np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-6
        A, E = self._split(X)
        site = np.unique(np.zeros(len(y)) if sites is None else np.asarray(sites), return_inverse=True)[1]
        S = int(site.max()) + 1
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean())).astype(np.float32)  # class-balanced, mean 1
        dev = "cuda" if self.device != "cpu" and torch.cuda.is_available() else "cpu"
        At, Et, yt, wt = (torch.from_numpy(a).to(dev) for a in (A, E, y, w))
        st = torch.from_numpy(site).to(dev)
        rng = np.random.default_rng(self.seed)
        self.nets_ = []
        for e in range(self.n_ens):
            torch.manual_seed(self.seed * 100 + e)
            va = np.zeros(len(y), bool)
            for c in (0, 1):
                k = np.flatnonzero(y == c)
                va[rng.choice(k, max(1, int(0.15 * len(k))), replace=False)] = True
            tr_idx, vat = np.flatnonzero(~va), torch.from_numpy(va).to(dev)
            net = self._net(E.shape[1]).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            best, best_state, wait = np.inf, None, 0
            for step in range(self.max_steps):
                b = torch.from_numpy(self._batch(tr_idx, y, site, rng) if self.batch_sites else tr_idx).to(dev)
                Ab = At[b]
                if self.edge_drop > 0:
                    keep = (torch.rand(Ab.shape, device=dev) > self.edge_drop).float().triu(1)
                    Ab = Ab * (keep + keep.transpose(1, 2))
                net.train()
                opt.zero_grad()
                # batches are already class-balanced within each site, so no class weights there
                l = F.binary_cross_entropy_with_logits(net(Ab, Et[b]), yt[b], reduction="none")
                l = l if self.batch_sites else l * wt[b]
                self._risk(l, st[b], S, self.beta if step >= self.warmup else 0.0,
                           2 if self.batch_sites else self.min_site).backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = float((F.binary_cross_entropy_with_logits(net(At[vat], Et[vat]), yt[vat],
                                                                  reduction="none") * wt[vat]).mean())
                if step < self.warmup:
                    continue
                if v < best - 1e-4:
                    best, wait = v, 0
                    best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
            self.nets_.append(net.cpu().eval())  # predict on CPU, so the fitted model needs no GPU
        return self

    def decision_function(self, X):
        import torch
        torch.set_num_threads(self.threads)
        A, E = self._split(X)
        with torch.no_grad():
            return np.mean([net(torch.from_numpy(A), torch.from_numpy(E)).numpy() for net in self.nets_], 0)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class LogRegVREx(ClassifierMixin, BaseEstimator):
    """Linear logistic regression with V-REx across sites. X = tangent upper triangle (n_rois*(n_rois-1)/2
    columns) + confounds [age, mean FD, sex, site one-hot...]; the site one-hot columns are dropped so the
    model cannot absorb site differences in per-site intercepts. C is chosen exactly as for the ridge
    reference (inner grid, balanced accuracy) on the same columns; then, full batch on the GPU (exact site
    risks, no minibatch noise), minimise mean_s R_s + beta * Var_s(R_s) + ||w||^2 / (2 C n), where R_s is the
    class-balanced log-loss of site s and the variance uses sites with >= min_site sessions. L-BFGS, first
    with beta = 0 (site-balanced ERM, the warm-up), then from that solution with beta."""

    def __init__(self, beta=10.0, n_rois=232, n_keep_conf=3, min_site=10, seed=0, device="auto"):
        self.beta, self.n_rois, self.n_keep_conf, self.min_site, self.seed, self.device = (
            beta, n_rois, n_keep_conf, min_site, seed, device)

    def _cols(self, X):
        k = self.n_rois * (self.n_rois - 1) // 2 + self.n_keep_conf
        return np.asarray(X, dtype=np.float64)[:, :k]

    def _objective(self, w, b, X, y, cw, site, S, beta, lam):
        import torch
        import torch.nn.functional as F
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y, reduction="none") * cw
        tot = torch.zeros(S, dtype=loss.dtype, device=loss.device).index_add(0, site, loss)
        n = torch.bincount(site, minlength=S).to(loss.dtype)
        r = tot[n > 0] / n[n > 0]
        big = r[n[n > 0] >= self.min_site]
        pen = beta * big.var(unbiased=False) if beta > 0 and len(big) > 1 else 0.0
        return r.mean() + pen + lam * (w @ w)

    def fit(self, X, y, groups=None, sites=None):
        import torch
        self.classes_ = np.unique(y)
        y = (np.asarray(y) == self.classes_[1]).astype(np.float64)
        X = self._cols(X)
        gs = make_model("logreg", self.seed).fit(X, y, groups=groups)
        self.C_ = float(gs.best_params_["logisticregression__C"])
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu_) / self.sd_
        site = np.unique(np.zeros(len(y)) if sites is None else np.asarray(sites), return_inverse=True)[1]
        cw = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))  # class-balanced, mean 1 (as the ridge)
        dev = "cuda" if self.device != "cpu" and torch.cuda.is_available() else "cpu"
        Zt, yt, cwt = (torch.from_numpy(a).to(dev) for a in (Z, y, cw))
        st = torch.from_numpy(site).to(dev)
        S, lam = int(site.max()) + 1, 1.0 / (2 * self.C_ * len(y))
        w = torch.zeros(Z.shape[1], dtype=torch.float64, device=dev, requires_grad=True)
        b = torch.zeros((), dtype=torch.float64, device=dev, requires_grad=True)
        for beta in ([0.0, self.beta] if self.beta > 0 else [0.0]):
            opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, history_size=20, tolerance_grad=1e-9,
                                    tolerance_change=1e-12, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                f = self._objective(w, b, Zt, yt, cwt, st, S, beta, lam)
                f.backward()
                return f
            opt.step(closure)
        with torch.no_grad():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Zt @ w + b, yt, reduction="none") * cwt
            r = torch.zeros(S, dtype=loss.dtype, device=dev).index_add(0, st, loss) / torch.bincount(st, minlength=S).clamp(min=1)
            self.site_risk_ = r.cpu().numpy()  # training risk per site (diagnostic)
        self.coef_, self.intercept_ = w.detach().cpu().numpy(), float(b.detach().cpu())
        return self

    def decision_function(self, X):
        return ((self._cols(X) - self.mu_) / self.sd_) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class LogRegLW(ClassifierMixin, BaseEstimator):
    """Ridge logistic regression with learned per-session weights (after Barata et al.'s learned sample
    weights, LOW, Pattern Recognit 2021, doi 10.1016/j.patcog.2020.107585, adapted to a linear model).
    C is chosen exactly as for the ridge reference. Then, inside the TRAINING data only, out-of-site
    predictions are made with that C (GroupKFold over sites, n_splits folds, n_rep shuffles of the site
    assignment); a session whose true class gets an average out-of-site probability p < 0.5 is down-weighted
    to max(w_min, 2p) (consistently misclassified on unseen sites: likely label noise or atypical session).
    The final model is refit on all training sessions with these weights. Thresholds are fixed, not tuned."""

    def __init__(self, n_splits=5, n_rep=2, w_min=0.2, seed=0):
        self.n_splits, self.n_rep, self.w_min, self.seed = n_splits, n_rep, w_min, seed

    def fit(self, X, y, groups=None, sites=None):
        from sklearn.base import clone
        from sklearn.model_selection import GroupKFold
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        gs = make_model("logreg", self.seed).fit(X, y, groups=groups)
        base = gs.best_estimator_
        site = np.zeros(len(y)) if sites is None else np.asarray(sites)
        us = np.unique(site)
        pt = np.zeros(len(y))
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_rep):
            code = dict(zip(us, rng.permutation(len(us))))  # shuffles which sites share a fold
            g = np.array([code[s] for s in site])
            for tr, te in GroupKFold(n_splits=min(self.n_splits, len(us))).split(X, y, g):
                m = clone(base).fit(X[tr], y[tr])
                pt[te] += m.predict_proba(X[te])[np.arange(len(te)), np.searchsorted(m.classes_, y[te])]
        pt /= self.n_rep
        self.p_true_ = pt
        self.weights_ = np.clip(2 * pt, self.w_min, 1.0)
        self.model_ = clone(base).fit(X, y, logisticregression__sample_weight=self.weights_ / self.weights_.mean())
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def decision_function(self, X):
        return self.model_.decision_function(X)

    def predict(self, X):
        return self.model_.predict(X)


def site_weights(site):
    """1/n per site, scaled to mean 1, so every site counts equally in the loss (logregsw)."""
    _, inv, n = np.unique(site, return_inverse=True, return_counts=True)
    w = 1.0 / n[inv]
    return w / w.mean()


def _fit(model, X, y, groups, **fit_params):
    if isinstance(model, (GridSearchCV, LogRegVREx, LogRegLW)):  # these run an inner CV grouped by subject
        return model.fit(X, y, groups=groups, **fit_params)
    return model.fit(X, y, **fit_params)



def _progress(results, n, label):
    """Collect fold results in order, printing one progress line per finished fold."""
    import time
    t0, out = time.time(), []
    for k, r in enumerate(results, 1):
        out.append(r)
        el = (time.time() - t0) / 60
        print(f"  progress {label}: {k}/{n} folds ({100 * k / n:.0f}%), {el:.1f} min, ~{el / k * (n - k):.0f} min left",
              flush=True)
    return out


def _fold_features(series, meta, train, test, feature_spec, seed, tr):
    """Features fitted on the training fold. With ABIDEFC_FEATURE_CACHE set, they are stored there
    (float32) and reused by any later model on the same fold, so model sweeps pay for them once."""
    import os
    cache, key = os.environ.get("ABIDEFC_FEATURE_CACHE"), None
    if cache:
        import hashlib
        h = hashlib.sha1(f"{feature_spec}|{seed}|{tr}".encode())
        # shortcut: keyed on the fold's metadata rows, not the series files; clear the cache if those change
        for part in (train, test):
            h.update(pd.util.hash_pandas_object(meta.iloc[part], index=False).to_numpy().tobytes())
        key = os.path.join(cache, h.hexdigest() + ".npz")
        if os.path.exists(key):
            z = np.load(key)
            return z["tr"], z["te"]
    feats = make_features(feature_spec, tr=tr, seed=seed)
    # joblib hands large arrays to workers as read-only memmaps; nilearn wants plain ndarrays
    s_tr = [np.array(series[i]) for i in train]
    s_te = [np.array(series[i]) for i in test]
    feats.fit(s_tr, meta.iloc[train])
    X_tr = feats.transform(s_tr, meta.iloc[train])
    X_te = feats.transform(s_te, meta.iloc[test])
    if key:
        os.makedirs(cache, exist_ok=True)
        tmp = f"{key}.{os.getpid()}.tmp.npz"
        np.savez(tmp, tr=np.asarray(X_tr, np.float32), te=np.asarray(X_te, np.float32))
        os.replace(tmp, key)  # atomic, so a parallel worker never reads a half-written file
        X_tr, X_te = np.asarray(X_tr, np.float32), np.asarray(X_te, np.float32)  # same values as a cache hit
    return X_tr, X_te


def _fold(series, meta, y, groups, train, test, feature_spec, model_name, seed, tr, threads=None):
    """Fit features and model on one training fold, return test-fold probabilities."""
    from contextlib import nullcontext
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads) if threads else nullcontext():
        X_tr, X_te = _fold_features(series, meta, train, test, feature_spec, seed, tr)
        inner_groups = (meta["scanner_manufacturer"].to_numpy()[train] if model_name in SITE_TUNED
                        else groups[train])
        site_tr = meta["scanner_manufacturer"].to_numpy()[train]
        fp = ({"logisticregression__sample_weight": site_weights(site_tr)} if model_name == "logregsw"
              else {"sites": site_tr} if model_name.startswith(("bnt", "logregvrex", "logreglw")) else {})
        model = _fit(make_model(model_name, seed), X_tr, y[train], inner_groups, **fp)
        return test, model.predict_proba(X_te)


def oof_scores_many(series, meta, y, groups, feature_spec, model_name, n_splits, seeds,
                    tr=3.0, n_jobs=1, threads_per_job=None):
    """Out-of-fold probabilities for several CV repeats (one per seed). With n_jobs > 1 every
    fold of every repeat runs as its own process; results are identical to n_jobs=1."""
    tasks = []
    for r, seed in enumerate(seeds):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train, test in splitter.split(np.zeros(len(y)), y, groups):
            tasks.append((r, seed, train, test))
    if n_jobs == 1:
        done = _progress((_fold(series, meta, y, groups, tr_, te, feature_spec, model_name, s, tr)
                          for _, s, tr_, te in tasks), len(tasks), "CV")
    else:
        from joblib import Parallel, delayed
        done = _progress(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(
            delayed(_fold)(series, meta, y, groups, tr_, te, feature_spec, model_name, s, tr,
                           threads_per_job) for _, s, tr_, te in tasks), len(tasks), "CV")
    n_classes = len(np.unique(y))
    out = [np.full((len(y), n_classes), np.nan) for _ in seeds]
    for (r, *_), (test, p) in zip(tasks, done):
        out[r][test] = p
    return out


def oof_scores(series, meta, y, groups, feature_spec, model_name, n_splits, seed,
               tr=3.0, splitter=None, n_jobs=1, threads_per_job=None):
    """Out-of-fold class probabilities for one cross-validation repeat."""
    if splitter is None:
        return oof_scores_many(series, meta, y, groups, feature_spec, model_name, n_splits,
                               [seed], tr, n_jobs, threads_per_job)[0]
    proba = np.full((len(y), len(np.unique(y))), np.nan)
    for train, test in splitter.split(np.zeros(len(y)), y, groups):
        _, proba[test] = _fold(series, meta, y, groups, train, test, feature_spec, model_name, seed, tr)
    return proba


def metrics(y, proba, classes):
    pred = proba.argmax(axis=1)
    out = {
        "n": int(len(y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
    }
    if len(classes) == 2:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(
            auc=float(roc_auc_score(y, proba[:, 1])),
            sensitivity=float(tp / (tp + fn)) if tp + fn else float("nan"),
            specificity=float(tn / (tn + fp)) if tn + fp else float("nan"),
        )
    else:
        out["auc_macro_ovr"] = float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    return out


SCALAR_KEYS = ("auc", "auc_macro_ovr", "balanced_accuracy", "macro_f1", "sensitivity", "specificity")


def bootstrap_ci(y, proba, groups, classes, n_boot=1000, seed=0):
    """95% percentile CIs, resampling subjects with replacement."""
    rng = np.random.default_rng(seed)
    subjects = np.unique(groups)
    rows = {s: np.flatnonzero(groups == s) for s in subjects}
    draws = {k: [] for k in SCALAR_KEYS}
    for _ in range(n_boot):
        idx = np.concatenate([rows[s] for s in rng.choice(subjects, len(subjects))])
        if len(np.unique(y[idx])) < len(classes):
            continue
        m = metrics(y[idx], proba[idx], classes)
        for k in SCALAR_KEYS:
            if k in m:
                draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in draws.items() if v}


def permute_by_subject(y, groups, rng):
    """Shuffle labels between subjects (each subject keeps one label for all its sessions)."""
    subjects = np.unique(groups)
    subj_label = np.array([np.bincount(y[groups == s]).argmax() for s in subjects])
    shuffled = dict(zip(subjects, rng.permutation(subj_label)))
    return np.array([shuffled[g] for g in groups])


def run(dataset, idx, y, task: Task, feature_spec, model_name, n_splits=5, n_repeats=10,
        n_permutations=0, seed=0, tr=3.0, log=print, n_jobs=1, threads_per_job=None):
    meta = dataset.manifest.iloc[idx].reset_index(drop=True)
    series = [dataset.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()

    probas = oof_scores_many(series, meta, y, groups, feature_spec, model_name, n_splits,
                             [seed + r for r in range(n_repeats)], tr, n_jobs, threads_per_job)
    per_repeat = []
    for r, p in enumerate(probas):
        per_repeat.append(metrics(y, p, task.classes))
        log(f"  repeat {r + 1}/{n_repeats}: " + ", ".join(
            f"{k}={per_repeat[-1][k]:.3f}" for k in SCALAR_KEYS if k in per_repeat[-1]))
    mean_proba = np.mean(probas, axis=0)

    summary = {
        "pooled": metrics(y, mean_proba, task.classes),
        "pooled_ci95_subject_bootstrap": bootstrap_ci(y, mean_proba, groups, task.classes, seed=seed),
        "across_repeats": {
            k: {"mean": float(np.mean([m[k] for m in per_repeat])),
                "sd": float(np.std([m[k] for m in per_repeat]))}
            for k in SCALAR_KEYS if k in per_repeat[0]
        },
    }

    if n_permutations:
        key = "auc" if task.binary else "auc_macro_ovr"
        observed = per_repeat[0][key]
        rng = np.random.default_rng(seed + 10_000)
        null = []
        for i in range(n_permutations):
            y_perm = permute_by_subject(y, groups, rng)
            p = oof_scores(series, meta, y_perm, groups, feature_spec, model_name, n_splits, seed,
                           tr, n_jobs=n_jobs, threads_per_job=threads_per_job)
            null.append(metrics(y_perm, p, task.classes)[key])
            if (i + 1) % 10 == 0:
                log(f"  permutation {i + 1}/{n_permutations}")
        summary["permutation_test"] = {
            "metric": key, "observed_repeat1": observed, "n_permutations": n_permutations,
            "null_mean": float(np.mean(null)), "null_95th": float(np.percentile(null, 95)),
            "p_value": float((1 + np.sum(np.array(null) >= observed)) / (n_permutations + 1)),
        }

    predictions = meta[["session", "subject_id", "scanner_manufacturer", task.column]].copy()
    predictions["y"] = y
    for c, name in enumerate(task.classes):
        predictions[f"p_{name}"] = mean_proba[:, c]
    return summary, predictions


def leave_scanner_out(dataset, idx, y, task: Task, feature_spec, model_name, seed=0, tr=3.0,
                      n_jobs=1, threads_per_job=None, return_predictions=False):
    """Train on all other scanners/sites, test on the held-out one. A domain-shift check."""
    meta = dataset.manifest.iloc[idx].reset_index(drop=True)
    series = [dataset.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    scanners = meta["scanner_manufacturer"].to_numpy()
    results, todo = {}, []
    for s in sorted(set(scanners)):
        train, test = np.flatnonzero(scanners != s), np.flatnonzero(scanners == s)
        counts = {task.classes[c]: int((y[test] == c).sum()) for c in range(len(task.classes))}
        if min(counts.values()) == 0:
            results[s] = {"skipped": "a class is absent in this scanner", "test_counts": counts}
            continue
        todo.append((s, train, test, counts))
    if n_jobs == 1:
        done = _progress((_fold(series, meta, y, groups, tr_, te, feature_spec, model_name, seed, tr)
                          for _, tr_, te, _ in todo), len(todo), "leave-site-out")
    else:
        from joblib import Parallel, delayed
        done = _progress(Parallel(n_jobs=min(n_jobs, len(todo)), backend="loky", return_as="generator")(
            delayed(_fold)(series, meta, y, groups, tr_, te, feature_spec, model_name, seed, tr, threads_per_job)
            for _, tr_, te, _ in todo), len(todo), "leave-site-out")
    allp = np.full((len(y), len(task.classes)), np.nan)
    for (s, _, test, counts), (_, proba) in zip(todo, done):
        results[s] = {"test_counts": counts, **metrics(y[test], proba, task.classes)}
        allp[test] = proba
    results = dict(sorted(results.items()))
    if not return_predictions:
        return results
    held = ~np.isnan(allp[:, 0])
    pred = meta.loc[held, ["session", "subject_id", "scanner_manufacturer", task.column]].copy()
    pred["y"] = y[held]
    for c, name in enumerate(task.classes):
        pred[f"p_{name}"] = allp[held, c]
    return results, pred


def pseudo_labels(p, sites, frac):
    """Within every test site, the fraction frac of sessions with the highest p get label 1 and the
    fraction frac with the lowest get 0; the rest -1 (unused). Ranking per site adapts to sites whose
    probabilities are shifted as a whole."""
    lab = np.full(len(p), -1)
    for s in set(sites):
        k = np.flatnonzero(sites == s)
        n = int(round(frac * len(k)))
        if n and 2 * n <= len(k):
            o = k[np.argsort(p[k])]
            lab[o[:n]], lab[o[-n:]] = 0, 1
    return lab


def _pseudo_label_round(series, meta, y, groups, train, test, p1, frac, feature_spec, model_name, seeds,
                        tr, site_column, n_jobs, threads, n_folds=5):
    """Self-training on the unlabelled test cohort with cross-fitting: test subjects are split in
    n_folds groups; each group is scored by a model trained on the labelled sessions plus the
    pseudo-labelled sessions of the OTHER groups, so no session is scored by a model that saw its own
    pseudo-label. True test labels are never used for training."""
    from sklearn.model_selection import GroupKFold
    lab = pseudo_labels(p1, meta[site_column].to_numpy()[test], frac)
    y2 = y.copy()
    y2[test] = np.where(lab >= 0, lab, -1)          # true test labels removed from the training vector
    jobs = []
    for rest, held in GroupKFold(n_folds).split(test, groups=groups[test]):
        use = rest[lab[rest] >= 0]
        jobs += [(np.concatenate([train, test[use]]), test[held], s) for s in seeds]
    if n_jobs == 1:
        done = [_fold(series, meta, y2, groups, a, b, feature_spec, model_name, s, tr) for a, b, s in jobs]
    else:
        from joblib import Parallel, delayed
        done = _progress(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(
            delayed(_fold)(series, meta, y2, groups, a, b, feature_spec, model_name, s, tr, threads)
            for a, b, s in jobs), len(jobs), "pseudo-label")
    pos = {t: i for i, t in enumerate(test)}
    acc, cnt = np.zeros((len(test), 2)), np.zeros(len(test))
    for te, pr in done:
        rows = [pos[t] for t in te]
        acc[rows] += pr
        cnt[rows] += 1
    return acc / cnt[:, None]


def external_test(dataset, idx, y, task: Task, feature_spec, model_name, train_mask, seeds=(0,),
                  tr=3.0, site_column="scanner_manufacturer", n_jobs=1, threads_per_job=None, pseudo=0.0):
    """Fit on the sessions where train_mask is True (features + model, nested CV for C on the
    training set only) and score the others once. Several seeds only change the inner CV split
    used to pick C; their probabilities are averaged. Metrics overall and per test site.
    pseudo > 0: one extra self-training round on the test cohort (_pseudo_label_round)."""
    meta = dataset.manifest.iloc[idx].reset_index(drop=True)
    series = [dataset.timeseries[i] for i in idx]
    groups = meta["subject_id"].to_numpy()
    train, test = np.flatnonzero(train_mask), np.flatnonzero(~train_mask)
    if set(groups[train]) & set(groups[test]):
        raise ValueError("a subject is in both the training and the external test set")
    if n_jobs == 1:
        done = [_fold(series, meta, y, groups, train, test, feature_spec, model_name, s, tr) for s in seeds]
    else:
        from joblib import Parallel, delayed
        done = _progress(Parallel(n_jobs=min(n_jobs, len(seeds)), backend="loky", return_as="generator")(
            delayed(_fold)(series, meta, y, groups, train, test, feature_spec, model_name, s, tr, threads_per_job)
            for s in seeds), len(seeds), "external")
    probas = [p for _, p in done]
    proba = np.mean(probas, axis=0)
    yt, gt = y[test], groups[test]
    round1 = None
    if pseudo:
        round1 = metrics(yt, proba, task.classes)
        proba = _pseudo_label_round(series, meta, y, groups, train, test, proba[:, 1], pseudo, feature_spec,
                                    model_name, seeds, tr, site_column, n_jobs, threads_per_job)
        probas = [proba]
    per_seed = [metrics(yt, p, task.classes) for p in probas]
    sites = meta[site_column].to_numpy()[test]
    per_site = {}
    for s in sorted(set(sites)):
        k = sites == s
        cnt = {task.classes[c]: int((yt[k] == c).sum()) for c in range(len(task.classes))}
        per_site[s] = ({"test_counts": cnt, **metrics(yt[k], proba[k], task.classes)}
                       if min(cnt.values()) else {"skipped": "a class is absent", "test_counts": cnt})
    summary = {
        "external": metrics(yt, proba, task.classes),
        "external_ci95_subject_bootstrap": bootstrap_ci(yt, proba, gt, task.classes, seed=seeds[0]),
        "across_seeds": {k: {"mean": float(np.mean([m[k] for m in per_seed])),
                             "sd": float(np.std([m[k] for m in per_seed]))}
                         for k in SCALAR_KEYS if k in per_seed[0]},
        "n_train_sessions": int(len(train)), "n_train_subjects": int(len(set(groups[train]))),
        "n_test_sessions": int(len(test)), "n_test_subjects": int(len(set(gt))),
        "per_test_site": per_site,
    }
    if pseudo:
        summary["pseudo_label"] = {"fraction_per_side_per_site": pseudo, "external_round1": round1}
    pred = meta.iloc[test][["session", "subject_id", site_column, task.column]].copy()
    pred["y"] = yt
    for c, name in enumerate(task.classes):
        pred[f"p_{name}"] = proba[:, c]
    return summary, pred
