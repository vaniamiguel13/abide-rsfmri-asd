"""Feature builders. Each has fit(series, meta) / transform(series, meta) -> 2-D array.

Anything learned from data (LEiDA centroids, confound imputation) is fitted on the
training fold only, so the cross-validation stays leakage-free.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.signal import hilbert
from sklearn.cluster import KMeans


class FunctionalConnectivity:
    """Static FC: Pearson correlation between ROIs, Fisher-z, upper triangle."""

    name = "fc"

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        n = series[0].shape[0]
        iu = np.triu_indices(n, k=1)
        out = np.empty((len(series), len(iu[0])))
        for i, ts in enumerate(series):
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.corrcoef(ts)
            out[i] = np.nan_to_num(np.arctanh(np.clip(r[iu], -0.999999, 0.999999)))
        return out

    def feature_names(self, n_rois):
        iu = np.triu_indices(n_rois, k=1)
        return [f"fc_{a}_{b}" for a, b in zip(*iu)]


def leading_eigenvectors(ts: np.ndarray, trim: int = 1) -> np.ndarray:
    """LEiDA leading eigenvector of the BOLD phase-coherence matrix at each TR.

    The phase-coherence matrix cos(theta_i - theta_j) equals A A^T with A = [cos theta, sin theta],
    so its leading eigenvector is found from the 2x2 matrix A^T A without forming the n x n matrix.
    Returns (n_timepoints - 2*trim, n_rois), unit norm, sign set so most elements are negative.
    """
    x = ts - ts.mean(axis=1, keepdims=True)
    theta = np.angle(hilbert(x, axis=1))
    if trim:
        theta = theta[:, trim:-trim]
    c, s = np.cos(theta), np.sin(theta)            # (n_rois, T)
    out = np.empty((theta.shape[1], theta.shape[0]))
    for t in range(theta.shape[1]):
        a = np.stack([c[:, t], s[:, t]], axis=1)   # (n_rois, 2)
        w, u = np.linalg.eigh(a.T @ a)
        v = a @ u[:, -1]
        v /= np.linalg.norm(v)
        if (v > 0).sum() > (v < 0).sum():
            v = -v
        out[t] = v
    return out


_EIG_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


class LEiDA:
    """Fractional occupancy and mean dwell time of K recurrent phase-locking states."""

    def __init__(self, n_states: int = 5, tr: float = 3.0, seed: int = 0):
        self.n_states, self.tr, self.seed = n_states, tr, seed
        self.name = f"leida{n_states}"

    @staticmethod
    def _eig(ts):
        # Eigenvectors do not depend on labels, so they are computed once per session and
        # shared across folds. The cache keeps a reference to ts, so ids cannot be reused.
        hit = _EIG_CACHE.get(id(ts))
        if hit is None or hit[0] is not ts:
            hit = (ts, leading_eigenvectors(ts))
            _EIG_CACHE[id(ts)] = hit
        return hit[1]

    def fit(self, series, meta):
        v = np.concatenate([self._eig(ts) for ts in series])
        self.kmeans_ = KMeans(self.n_states, n_init=10, random_state=self.seed).fit(v)
        # order states by global occupancy so state 1 is the most common, as in LEiDA papers
        counts = np.bincount(self.kmeans_.labels_, minlength=self.n_states)
        self.order_ = np.argsort(-counts)
        return self

    def transform(self, series, meta):
        k = self.n_states
        remap = np.empty(k, dtype=int)
        remap[self.order_] = np.arange(k)
        out = np.zeros((len(series), 2 * k))
        for i, ts in enumerate(series):
            lab = remap[self.kmeans_.predict(self._eig(ts))]
            out[i, :k] = np.bincount(lab, minlength=k) / len(lab)
            runs = np.split(lab, np.flatnonzero(np.diff(lab)) + 1)
            for state in range(k):
                lengths = [len(r) for r in runs if r[0] == state]
                out[i, k + state] = np.mean(lengths) * self.tr if lengths else 0.0
        return out


class LeadingEigenvectorROI:
    """Per-region summary of the LEiDA leading eigenvector V1(t) (Cabral et al. 2017), with
    the LEiDA sign convention (most elements negative): for each ROI, the fraction of TRs
    with V1 > 0 (time spent in anti-phase with the global mode) and the mean of V1 (how much
    the region follows the global mode). 2 x n_rois features; nothing learned, cannot leak."""

    name = "lev"

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        out = []
        for ts in series:
            v = leading_eigenvectors(ts)             # (T, n_rois)
            out.append(np.concatenate([(v > 0).mean(0), v.mean(0)]))
        return np.stack(out)


class LEiDAMultiK:
    """LEiDA over a range of K, as in the standard LEiDA pipeline: k-means is run for every
    K in k_min..k_max (2..20 gives 2+3+...+20 = 209 states) and each session is described by
    the fractional occupancy of every state, optionally with mean dwell times.

    Fractional occupancy does not depend on the sampling rate; dwell time does, so it is off
    by default and only meaningful when all sessions share one TR.
    """

    def __init__(self, k_min: int = 2, k_max: int = 20, tr: float = 3.0, seed: int = 0,
                 dwell: bool = False, n_init: int = 10):
        self.ks = list(range(k_min, k_max + 1))
        self.tr, self.seed, self.dwell, self.n_init = tr, seed, dwell, n_init
        self.name = f"leida{k_min}-{k_max}" + ("d" if dwell else "")

    def fit(self, series, meta):
        v = np.concatenate([LEiDA._eig(ts) for ts in series])
        self.models_ = {}
        for k in self.ks:
            km = KMeans(k, n_init=self.n_init, random_state=self.seed).fit(v)
            order = np.argsort(-np.bincount(km.labels_, minlength=k))
            remap = np.empty(k, dtype=int)
            remap[order] = np.arange(k)
            self.models_[k] = (km, remap)
        return self

    def transform(self, series, meta):
        blocks = []
        eigs = [LEiDA._eig(ts) for ts in series]
        for k in self.ks:
            km, remap = self.models_[k]
            fo = np.zeros((len(series), k))
            dw = np.zeros((len(series), k))
            for i, v in enumerate(eigs):
                lab = remap[km.predict(v)]
                fo[i] = np.bincount(lab, minlength=k) / len(lab)
                if self.dwell:
                    runs = np.split(lab, np.flatnonzero(np.diff(lab)) + 1)
                    for s in range(k):
                        lengths = [len(r) for r in runs if r[0] == s]
                        dw[i, s] = np.mean(lengths) * self.tr if lengths else 0.0
            blocks.append(fo)
            if self.dwell:
                blocks.append(dw)
        return np.hstack(blocks)

    def feature_names(self):
        names = []
        for k in self.ks:
            names += [f"fo_K{k}_s{s + 1}" for s in range(k)]
            if self.dwell:
                names += [f"dwell_K{k}_s{s + 1}" for s in range(k)]
        return names


class TangentFC:
    """Tangent-space connectivity (Varoquaux et al., 2010): Ledoit-Wolf covariances projected
    on the tangent space at the geometric mean of the TRAINING covariances. Recommended over
    correlation by Dadi et al. (2019) and Abraham et al. (2017)."""

    name = "tangent"

    def fit(self, series, meta):
        from nilearn.connectome import ConnectivityMeasure
        self.cm_ = ConnectivityMeasure(kind="tangent", vectorize=True, discard_diagonal=True)
        self.cm_.fit([ts.T for ts in series])
        return self

    def transform(self, series, meta):
        return self.cm_.transform([ts.T for ts in series])



class PartialCorrOAS:
    """Partial correlation from OAS-shrunk covariances (Chen et al. 2010 IEEE TSP), Fisher z of the
    upper triangle. Per session, no fitted state, so no leakage across folds."""

    name = "pcorroas"

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        from nilearn.connectome import ConnectivityMeasure
        from sklearn.covariance import OAS
        cm = ConnectivityMeasure(cov_estimator=OAS(), kind="partial correlation", vectorize=True,
                                 discard_diagonal=True)
        return np.arctanh(np.clip(cm.fit_transform([ts.T for ts in series]), -0.999999, 0.999999))


class TangentNodeStrength(TangentFC):
    """Region-level summary of the tangent matrix: per ROI, the mean and the mean absolute value of
    its tangent connections to all other ROIs (2 x n_rois features; interpretable region weights)."""

    name = "tangentnode"

    def transform(self, series, meta):
        from nilearn.connectome import vec_to_sym_matrix
        V = super().transform(series, meta)
        n = int(round((1 + np.sqrt(1 + 8 * V.shape[1])) / 2))
        M = vec_to_sym_matrix(V, diagonal=np.zeros((len(V), n)))
        return np.hstack([M.sum(2) / (n - 1), np.abs(M).sum(2) / (n - 1)])


class SiteRecenteredTangent:
    """Tangent connectivity with each SITE recentred at its own geometric mean (Riemannian
    re-centring, Zanini et al. 2018 IEEE TBME, doi 10.1109/TBME.2017.2742541): every covariance C of
    site s becomes logm(M_s^-1/2 C M_s^-1/2), M_s = geometric mean of that site's covariances, so a
    site-wide distortion of connectivity is removed before the classifier. No labels are used.
    Sites in the training fold use their training mean; a site absent from it (leave-site-out,
    external) uses the mean of its own sessions in the batch being transformed (transductive,
    unsupervised, like ComBat for unseen sites). Same covariance estimator as TangentFC.
    lam (token rtangent<lam>, e.g. rtangent20): shrink each site mean toward the geometric mean G of
    all training covariances along the SPD geodesic, M = G^1/2 (G^-1/2 M_s G^-1/2)^w G^1/2 with
    w = n_s / (n_s + lam), n_s = that site's sessions (training fold, or the batch for unseen sites)."""

    name = "rtangent"

    def __init__(self, site_col="scanner_manufacturer", lam=None):
        self.site_col, self.lam = site_col, lam

    def _shrink(self, M, n):
        if not self.lam:
            return M
        w = n / (n + self.lam)
        e, v = np.linalg.eigh(self.gisq_ @ M @ self.gisq_)
        return self.gsq_ @ ((v * np.maximum(e, 1e-12) ** w) @ v.T) @ self.gsq_

    @staticmethod
    def _covs(series):
        from nilearn.connectome import ConnectivityMeasure
        return ConnectivityMeasure(kind="covariance").fit_transform([ts.T for ts in series])

    @staticmethod
    def _mean(covs):
        from nilearn.connectome.connectivity_matrices import _geometric_mean
        return _geometric_mean(list(covs)) if len(covs) > 1 else covs[0]

    @staticmethod
    def _log_at(covs, M):
        w, v = np.linalg.eigh(M)
        isq = (v / np.sqrt(w)) @ v.T
        out = np.empty_like(covs)
        for i, C in enumerate(covs):
            w, v = np.linalg.eigh(isq @ C @ isq)
            out[i] = (v * np.log(np.maximum(w, 1e-12))) @ v.T
        return out

    def fit(self, series, meta):
        covs, sites = self._covs(series), meta[self.site_col].to_numpy()
        if self.lam:
            w, v = np.linalg.eigh(self._mean(covs))
            self.gsq_, self.gisq_ = (v * np.sqrt(w)) @ v.T, (v / np.sqrt(w)) @ v.T
        self.means_ = {s: self._shrink(self._mean(covs[sites == s]), (sites == s).sum()) for s in set(sites)}
        return self

    def transform(self, series, meta):
        from nilearn.connectome import sym_matrix_to_vec
        covs, sites = self._covs(series), meta[self.site_col].to_numpy()
        out = np.empty_like(covs)
        for s in set(sites):
            rows = sites == s
            M = self.means_[s] if s in self.means_ else self._shrink(self._mean(covs[rows]), rows.sum())
            out[rows] = self._log_at(covs[rows], M)
        return sym_matrix_to_vec(out, discard_diagonal=True)


class WindowTangentBags:
    """A session as a BAG of sliding-window connectivity instances, for multiple-instance learning.
    Windows of win_s seconds every step_s seconds (each session's own TR, manifest column json_TR;
    at most max_win windows, evenly spaced). Per window: z-scored series, Ledoit-Wolf covariance,
    tangent projection at the geometric mean of the TRAINING sessions' full-scan covariances (same
    estimator as TangentFC), upper triangle, then PCA to n_comp components fitted on the training
    windows. Output per session: max_win x n_comp values (zero padded) followed by a max_win validity
    mask, flattened; the MIL models in evaluation.py reshape it."""

    name = "wbag"

    def __init__(self, win_s=60.0, step_s=30.0, n_comp=128, max_win=24, seed=0):
        self.win_s, self.step_s, self.n_comp, self.max_win, self.seed = win_s, step_s, n_comp, max_win, seed

    def _starts(self, n_vol, tr):
        L = max(int(round(self.win_s / tr)), 10)
        s = list(range(0, n_vol - L + 1, max(int(round(self.step_s / tr)), 1)))
        if len(s) > self.max_win:
            s = [s[i] for i in np.linspace(0, len(s) - 1, self.max_win).round().astype(int)]
        return L, s

    def _vecs(self, ts, tr):
        from nilearn.connectome import sym_matrix_to_vec
        from sklearn.covariance import ledoit_wolf
        L, starts = self._starts(ts.shape[1], tr)
        out = []
        for s in starts:
            x = ts[:, s:s + L]
            sd = x.std(axis=1, keepdims=True)
            x = (x - x.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
            C = ledoit_wolf(x.T)[0]
            w, v = np.linalg.eigh(self.isq_ @ C @ self.isq_)
            out.append(sym_matrix_to_vec((v * np.log(np.maximum(w, 1e-12))) @ v.T, discard_diagonal=True))
        return np.asarray(out, dtype=np.float32)

    def fit(self, series, meta):
        from sklearn.decomposition import PCA
        covs = SiteRecenteredTangent._covs(series)
        w, v = np.linalg.eigh(SiteRecenteredTangent._mean(covs))
        self.isq_ = (v / np.sqrt(w)) @ v.T
        V = np.concatenate([self._vecs(ts, tr) for ts, tr in zip(series, meta["json_TR"].to_numpy(float))])
        self.pca_ = PCA(self.n_comp, svd_solver="randomized", random_state=self.seed).fit(V)
        return self

    def transform(self, series, meta):
        W, K = self.max_win, self.n_comp
        out = np.zeros((len(series), W * K + W), dtype=np.float32)
        for i, (ts, tr) in enumerate(zip(series, meta["json_TR"].to_numpy(float))):
            Z = self.pca_.transform(self._vecs(ts, tr))
            out[i, :len(Z) * K] = Z.ravel()
            out[i, W * K:W * K + len(Z)] = 1.0
        return out


def roi_networks(n, atlas_dir=None):
    """Yeo-7 network of each ROI of schaefer{N}tian32 (Schaefer cortex first, then 32 Tian
    'Subcortex'), read from the Schaefer .lut in ~/ext/atlas_dl."""
    from pathlib import Path
    lut = Path(atlas_dir or Path.home() / "ext/atlas_dl") / f"Schaefer2018_{n - 32}Parcels_7Networks_order.lut"
    sch = [ln.split()[-1] for ln in lut.read_text().splitlines() if ln.strip() and ln.split()[0].isdigit()]
    assert len(sch) == n - 32, f"{lut.name}: {len(sch)} cortical ROIs for n={n}"
    return [s.split("_")[2] for s in sch] + ["Subcortex"] * 32


class TangentNetwork(TangentFC):
    """Network-level summary of the tangent matrix: for every pair of networks (within and between),
    the mean and the mean absolute value of its tangent edges (8 networks -> 36 pairs -> 72 features).
    Only the tangent reference is learned (training fold); the network labels come from the atlas."""

    name = "tangentnet"

    def __init__(self, nets=None):
        self.nets = nets

    def fit(self, series, meta):
        super().fit(series, meta)
        n = series[0].shape[0]
        nets = np.array(self.nets or roi_networks(n))
        a, b = np.tril_indices(n, -1)                  # nilearn's order for discard_diagonal=True
        pair = np.array([" - ".join(sorted(p)) for p in zip(nets[a], nets[b])])
        self.pairs_ = sorted(set(pair))
        self.masks_ = [pair == p for p in self.pairs_]
        return self

    def transform(self, series, meta):
        V = super().transform(series, meta)
        return np.column_stack([V[:, m].mean(1) for m in self.masks_] +
                               [np.abs(V[:, m]).mean(1) for m in self.masks_])


class LaggedFCAsym:
    """Directional (asymmetric) part of the lag-1 correlation matrix, the second target of
    the Hopf effective-connectivity fits (Gilson et al. 2016; Ponce-Alvarez & Deco 2024).
    With z-scored series, L_ij = corr(x_i(t+1), x_j(t)); the block is (L - L^T)/2 above the
    diagonal: positive when region j tends to precede region i. Nothing is learned, so it
    cannot leak. The lag is one TR, so its duration in seconds depends on the site."""

    name = "lag1a"

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        n = series[0].shape[0]
        iu = np.triu_indices(n, k=1)
        out = np.empty((len(series), len(iu[0])))
        for k, ts in enumerate(series):
            sd = ts.std(axis=1, keepdims=True)
            x = (ts - ts.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
            lag = x[:, 1:] @ x[:, :-1].T / (x.shape[1] - 1)
            out[k] = 0.5 * (lag - lag.T)[iu]
        return out


class PhaseCoherency:
    """Hilbert phase coherency between ROI pairs, M_ij = mean_t exp(i(theta_i - theta_j)).
    kind='plv'   : |M_ij|, consistency of the phase relation whatever its angle; unlike the
                   Pearson correlation it is high for regions locked in quadrature (~90 deg).
    kind='phasei': Im M_ij = mean sin(dtheta), signed lead/lag (positive when i leads j),
                   in phase units, so it does not depend on the TR as a lag in volumes does.
    Series are the band-passed ROI series; 5% of the volumes are trimmed at each end
    (Hilbert edge effects). Nothing is learned, so it cannot leak."""

    def __init__(self, kind="plv"):
        self.kind = kind
        self.name = kind

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        n = series[0].shape[0]
        iu = np.triu_indices(n, k=1)
        out = np.empty((len(series), len(iu[0])))
        for k, ts in enumerate(series):
            x = ts - ts.mean(axis=1, keepdims=True)
            z = hilbert(x, axis=1)
            trim = max(1, int(round(0.05 * z.shape[1])))
            z = z[:, trim:-trim]
            z = z / np.maximum(np.abs(z), 1e-12)
            m = (z @ z.conj().T) / z.shape[1]
            out[k] = (np.abs(m) if self.kind == "plv" else m.imag)[iu]
        return out


class RelativeALFF:
    """Regional amplitude of the band-passed series: log SD of each ROI minus the subject's
    mean log SD over ROIs (relative ALFF, removes global scanner gain). Nothing learned."""

    name = "alff"

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        out = np.stack([np.log(np.maximum(ts.std(axis=1), 1e-12)) for ts in series])
        return out - out.mean(axis=1, keepdims=True)


class BandTangent(TangentFC):
    """Tangent connectivity of the series re-filtered to a sub-band (Butterworth order 2,
    zero phase), using each session's own TR (manifest column json_TR): slow-5 0.01-0.027 Hz,
    slow-4 0.027-0.073 Hz (Zuo et al. 2010)."""

    BANDS = {"s5": (0.01, 0.027), "s4": (0.027, 0.073)}

    def __init__(self, band):
        self.band = band
        self.name = f"tangent_{band}"

    def _filter(self, series, meta):
        from scipy.signal import butter, sosfiltfilt
        lo, hi = self.BANDS[self.band]
        out = []
        for ts, tr in zip(series, meta["json_TR"].to_numpy(float)):
            nyq = 0.5 / tr
            sos = butter(2, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
            out.append(sosfiltfilt(sos, ts - ts.mean(axis=1, keepdims=True), axis=1))
        return out

    def fit(self, series, meta):
        return super().fit(self._filter(series, meta), meta)

    def transform(self, series, meta):
        return super().transform(self._filter(series, meta), meta)


class AntiPhaseFraction:
    """For every ROI pair, the fraction of TRs in which the two Hilbert phases are in
    anti-phase, cos(theta_i - theta_j) < 0 (the pair falls in opposite LEiDA communities of
    the phase-coherence matrix). Differs from Pearson/PLV: it counts how often a pair flips to
    anti-phase, not the average relation. 1 TR is trimmed at each end, as in LEiDA. Nothing is
    learned, so it cannot leak."""

    name = "antiph"

    @staticmethod
    def _one(ts, batch=50):
        x = ts - ts.mean(axis=1, keepdims=True)
        th = np.angle(hilbert(x, axis=1))[:, 1:-1]
        c, s = np.cos(th).T, np.sin(th).T                      # (T, n)
        n = ts.shape[0]
        iu = np.triu_indices(n, k=1)
        cnt = np.zeros(len(iu[0]))
        for b in range(0, len(c), batch):
            cb, sb = c[b:b + batch], s[b:b + batch]
            m = cb[:, :, None] * cb[:, None, :] + sb[:, :, None] * sb[:, None, :]
            cnt += (m[:, iu[0], iu[1]] < 0).sum(0)
        return cnt / len(c)

    def fit(self, series, meta):
        return self

    def transform(self, series, meta):
        return np.stack([self._one(ts) for ts in series])


class ComBat:
    """ComBat site harmonisation (Johnson et al., 2007; Fortin et al., 2018) with empirical
    Bayes, fitted on the training fold only. Biological covariates (age, sex) are protected;
    diagnosis is NOT, since test labels are unknown at prediction time. A site absent from the
    training fold (leave-site-out) gets its location/scale estimated from its own data, without
    labels, shrunk towards the training prior."""

    def __init__(self, inner, site_col="scanner_manufacturer", covariates=("age_at_scan", "sex")):
        self.inner, self.site_col, self.covariates = inner, site_col, covariates
        self.name = f"combat({inner.name})"

    def _cov(self, meta):
        cols = []
        for c in self.covariates:
            if c == "sex":
                cols.append((meta["sex"] == "Male").to_numpy(float))
            else:
                v = meta[c].to_numpy(float)
                cols.append(np.where(np.isnan(v), self.cov_fill_.get(c, 0.0), v))
        return np.column_stack(cols) if cols else np.zeros((len(meta), 0))

    @staticmethod
    def _eb(s, gamma_bar, t2, a, b, tol=1e-4, max_iter=200):
        n = s.shape[0]
        g_hat = s.mean(0)
        d_hat = np.maximum(s.var(0, ddof=1), 1e-8) if n > 1 else np.ones(s.shape[1])
        g, d = g_hat.copy(), d_hat.copy()
        for _ in range(max_iter):
            g_new = (n * t2 * g_hat + d * gamma_bar) / (n * t2 + d)
            d_new = (b + 0.5 * ((s - g_new) ** 2).sum(0)) / (n / 2.0 + a - 1.0)
            conv = max(np.max(np.abs(g_new - g) / (np.abs(g) + 1e-12)),
                       np.max(np.abs(d_new - d) / (np.abs(d) + 1e-12)))
            g, d = g_new, d_new
            if conv < tol:
                break
        return g, d

    def fit(self, series, meta):
        self.inner.fit(series, meta)
        X = self.inner.transform(series, meta)
        self.cov_fill_ = {c: float(np.nanmedian(meta[c].to_numpy(float)))
                          for c in self.covariates if c != "sex"}
        sites = meta[self.site_col].to_numpy()
        self.sites_ = sorted(set(sites))
        B = np.column_stack([(sites == s).astype(float) for s in self.sites_])
        C = self._cov(meta)
        self.cov_mean_ = C.mean(0)
        C = C - self.cov_mean_
        D = np.column_stack([B, C])
        beta, *_ = np.linalg.lstsq(D, X, rcond=None)
        w = B.sum(0) / len(X)
        self.grand_mean_ = w @ beta[:len(self.sites_)]
        self.beta_cov_ = beta[len(self.sites_):]
        resid = X - D @ beta
        self.var_pooled_ = np.maximum((resid ** 2).mean(0), 1e-12)
        s = (X - self.grand_mean_ - C @ self.beta_cov_) / np.sqrt(self.var_pooled_)
        g_hat = np.stack([s[sites == st].mean(0) for st in self.sites_])
        # a site with a single training subject has no variance estimate: use 1 (no rescaling)
        d_hat = np.stack([s[sites == st].var(0, ddof=1) if (sites == st).sum() > 1
                          else np.ones(s.shape[1]) for st in self.sites_])
        d_hat = np.maximum(d_hat, 1e-8)
        self.gamma_bar_, self.t2_ = g_hat.mean(1), np.maximum(g_hat.var(1, ddof=1), 1e-12)
        m, v = d_hat.mean(1), np.maximum(d_hat.var(1, ddof=1), 1e-12)
        self.a_, self.b_ = (2 * v + m ** 2) / v, (m * v + m ** 3) / v
        self.params_ = {}
        for i, st in enumerate(self.sites_):
            self.params_[st] = self._eb(s[sites == st], self.gamma_bar_[i], self.t2_[i], self.a_[i], self.b_[i])
        return self

    def transform(self, series, meta):
        X = self.inner.transform(series, meta)
        C = self._cov(meta) - self.cov_mean_
        mu = self.grand_mean_ + C @ self.beta_cov_
        s = (X - mu) / np.sqrt(self.var_pooled_)
        sites = meta[self.site_col].to_numpy()
        out = np.empty_like(s)
        prior = (self.gamma_bar_.mean(), self.t2_.mean(), self.a_.mean(), self.b_.mean())
        for st in set(sites):
            rows = sites == st
            g, d = self.params_[st] if st in self.params_ else self._eb(s[rows], *prior)
            out[rows] = (s[rows] - g) / np.sqrt(d)
        return out * np.sqrt(self.var_pooled_) + mu


class VentricleROI:
    """Adds the left and right lateral ventricles as two extra ROIs before computing connectivity.

    The ventricle mask is a GROUP mask built from the TRAINING subjects of each fold only: a voxel of
    the Harvard-Oxford lateral-ventricle mask is kept when it has signal and is CSF in the subject's
    own FAST segmentation for at least `thr` of the training subjects. Every subject (train or test)
    then gets the mean band-passed series over that fixed mask. The CSF signal is NOT regressed from
    anything; it becomes part of the connectome.

    Needs series with the ventricle voxels appended below the atlas ROIs and the manifest columns
    n_roi, vent_valid, vent_csf, vent_x (load_abide(..., ventricles=True))."""

    def __init__(self, inner, thr=0.5):
        self.inner, self.thr = inner, thr
        self.name = f"vent{int(thr * 100)}({inner.name})"

    def _augment(self, series, meta):
        n = int(meta["n_roi"].iloc[0])
        out = []
        for ts, ok in zip(series, meta["vent_valid"]):
            vox = ts[n:]
            rows = [ts[:n]]
            for side in (self.left_, self.right_):
                m = side & ok
                rows.append(vox[m].mean(axis=0, keepdims=True) if m.any() else np.zeros((1, ts.shape[1])))
            out.append(np.vstack(rows))
        return out

    def fit(self, series, meta):
        csf = np.stack(meta["vent_csf"].to_numpy()) & np.stack(meta["vent_valid"].to_numpy())
        self.freq_ = csf.mean(axis=0)
        mask = self.freq_ >= self.thr
        x = np.asarray(meta["vent_x"].iloc[0])
        self.left_, self.right_ = mask & (x < 0), mask & (x >= 0)
        self.inner.fit(self._augment(series, meta), meta)
        return self

    def transform(self, series, meta):
        return self.inner.transform(self._augment(series, meta), meta)


_CSFX_CACHE: dict = {}


class CSFExtraROI:
    """Adds one extra-ventricular CSF ROI (sulci, cisterns, 3rd/4th ventricles) whose mask comes
    from the TRAINING subjects of the current split only (pre-computed by scripts/csf_fold_rois.py).
    The split is identified by the SHA-1 of its sorted training sessions; an unknown split raises,
    so a mask can never silently come from the wrong subjects. Needs the manifest column
    csfroi_file (load_abide(..., csf_fold_rois=path))."""

    def __init__(self, inner):
        self.inner = inner
        self.name = f"csfx({inner.name})"

    @staticmethod
    def _table(path):
        if path not in _CSFX_CACHE:
            _CSFX_CACHE[path] = np.load(path, allow_pickle=True).item()["rois"]
        return _CSFX_CACHE[path]

    def _augment(self, series, meta):
        rois = self._table(meta["csfroi_file"].iloc[0])[self.key_]
        return [np.vstack([ts, rois[s][None, : ts.shape[1]]]) for ts, s in zip(series, meta["session"])]

    def fit(self, series, meta):
        import hashlib
        self.key_ = hashlib.sha1("\n".join(sorted(map(str, meta["session"]))).encode()).hexdigest()
        if self.key_ not in self._table(meta["csfroi_file"].iloc[0]):
            raise KeyError("training split not pre-computed by csf_fold_rois.py (different sample or seeds)")
        self.inner.fit(self._augment(series, meta), meta)
        return self

    def transform(self, series, meta):
        return self.inner.transform(self._augment(series, meta), meta)


class GreyMatterVolume:
    """Structural block from the T1 (scripts/abide_struct_gm.py): grey-matter volume of each of
    the 259 labels of Schaefer200 + Tian32 + 27 cerebellar lobules, measured in native space with
    the C-PAC segmentation. Features are log(GM_roi / TIV) (relative regional volume) plus
    log(TIV). Read by participant_id from the CSV files in ABIDEFC_GM_CSV (comma-separated) or the
    default ABIDE files. Nothing is learned except the training-fold means used to fill subjects
    without a structural row, so it cannot leak."""

    name = "gmvol"
    DEFAULT = ("/data/datasets/vmiguel/abide_struct/abide1_gm.csv,"
               "/data/datasets/vmiguel/abide_struct/abide2_gm.csv")
    _table = None

    @classmethod
    def table(cls):
        if cls._table is None:
            import os
            paths = [p for p in os.environ.get("ABIDEFC_GM_CSV", cls.DEFAULT).split(",") if os.path.exists(p)]
            t = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("participant_id").set_index("participant_id")
            gm = t.filter(regex=r"^gm_\d+$")
            X = np.log(gm.to_numpy(float) + 1.0) - np.log(t[["TIV"]].to_numpy(float))
            cls._table = pd.DataFrame(np.hstack([X, np.log(t[["TIV"]].to_numpy(float))]), index=t.index)
        return cls._table

    def _raw(self, meta):
        return self.table().reindex(meta["participant_id"].to_numpy()).to_numpy(float)

    def fit(self, series, meta):
        self.mean_ = np.nanmean(self._raw(meta), axis=0)
        return self

    def transform(self, series, meta):
        X = self._raw(meta)
        return np.where(np.isnan(X), self.mean_, X)


class BrainJEPAEmbedding:
    """Frozen Brain-JEPA embedding (scripts/brainjepa_embed.py): the UK Biobank-pretrained ViT-B
    encoder applied to the 450-ROI series, averaged over tokens and windows (768 values per scan).
    Read by session from the .npz files in ABIDEFC_BJ_EMB (comma-separated) or the default ABIDE
    files. Only the training-fold means (to fill scans without an embedding) are learned."""

    name = "bjemb"
    DEFAULT = "/data/datasets/vmiguel/bj_emb/abide1.npz,/data/datasets/vmiguel/bj_emb/abide2.npz"
    _table = None

    @classmethod
    def table(cls):
        if cls._table is None:
            import os
            parts = []
            for p in os.environ.get("ABIDEFC_BJ_EMB", cls.DEFAULT).split(","):
                if os.path.exists(p):
                    z = np.load(p)
                    parts.append(pd.DataFrame(z["emb"].astype(float), index=z["session"].astype(str)))
            t = pd.concat(parts)
            cls._table = t[~t.index.duplicated()]
        return cls._table

    def _raw(self, meta):
        return self.table().reindex(meta["session"].astype(str).to_numpy()).to_numpy(float)

    def fit(self, series, meta):
        self.mean_ = np.nanmean(self._raw(meta), axis=0)
        return self

    def transform(self, series, meta):
        X = self._raw(meta)
        return np.where(np.isnan(X), self.mean_, X)


class BrainJEPARegionPCA:
    """Frozen Brain-JEPA embedding kept per region: 450 ROIs x 768 values per scan (encoder tokens
    averaged over time patches and windows; scripts/brainjepa_embed.py --per-roi). On the TRAINING
    fold only, every value is z-scored and the matrix is reduced to n_components principal
    components (randomized PCA); test scans are projected on those components. Files: pairs
    'sessions.npz:per_roi.npy' in ABIDEFC_BJ_ROI (comma-separated) or the default ABIDE files."""

    DEFAULT = ("/data/datasets/vmiguel/bj_emb/abide1.npz:/data/datasets/vmiguel/bj_emb/abide1_roi.npy,"
               "/data/datasets/vmiguel/bj_emb/abide2.npz:/data/datasets/vmiguel/bj_emb/abide2_roi.npy")
    _arrays = None

    def __init__(self, n_components=100, seed=0):
        self.n_components, self.seed = n_components, seed
        self.name = "bjroi" if n_components == 100 else f"bjroi{n_components}"

    @classmethod
    def arrays(cls):
        if cls._arrays is None:
            import os
            out = {}
            for pair in os.environ.get("ABIDEFC_BJ_ROI", cls.DEFAULT).split(","):
                npz, npy = pair.split(":")
                if os.path.exists(npz) and os.path.exists(npy):
                    sess = np.load(npz)["session"].astype(str)
                    arr = np.load(npy, mmap_mode="r")
                    for i, s_ in enumerate(sess):
                        out.setdefault(s_, (arr, i))
            cls._arrays = out
        return cls._arrays

    def _rows(self, meta):
        a = self.arrays()
        keys = meta["session"].astype(str).to_numpy()
        have = np.array([k in a for k in keys])
        X = np.stack([np.asarray(a[k][0][a[k][1]], dtype=np.float32).ravel() for k in keys[have]]) \
            if have.any() else None
        return X, have

    def fit(self, series, meta):
        from sklearn.decomposition import PCA
        X, _ = self._rows(meta)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0) + 1e-6
        k = min(self.n_components, X.shape[0] - 1)
        self.pca_ = PCA(n_components=k, svd_solver="randomized", random_state=self.seed)
        self.pca_.fit((X - self.mu_) / self.sd_)
        return self

    def transform(self, series, meta):
        X, have = self._rows(meta)
        Z = np.zeros((len(have), self.pca_.n_components_))
        if X is not None:
            Z[have] = self.pca_.transform((X - self.mu_) / self.sd_)
        return Z


class VoxelLEiDAOccupancy:
    """Fractional occupancy of the voxel-level LEiDA modes (10 mm voxels including the ventricles,
    K = 2..20, 209 values; scripts/leida_voxel_fo.py). The centroids were obtained without
    diagnoses (k-means on all ABIDE I scans), so only the classifier weights are learned from
    labels, inside each training fold. Read by session from ABIDEFC_LEIDA_VOX (comma-separated
    CSVs) or the default ABIDE I file; scans without labels get the training-fold means."""

    name = "leidavox"
    DEFAULT = "/data/datasets/vmiguel/leida_vox/abide1_fo.csv"
    _table = None

    @classmethod
    def table(cls):
        if cls._table is None:
            import os
            paths = [p for p in os.environ.get("ABIDEFC_LEIDA_VOX", cls.DEFAULT).split(",") if os.path.exists(p)]
            t = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("session").set_index("session")
            cls._table = t.filter(regex=r"^fo_K\d+c\d+$")
        return cls._table

    def _raw(self, meta):
        return self.table().reindex(meta["session"].astype(str).to_numpy()).to_numpy(float)

    def fit(self, series, meta):
        self.mean_ = np.nanmean(self._raw(meta), axis=0)
        return self

    def transform(self, series, meta):
        X = self._raw(meta)
        return np.where(np.isnan(X), self.mean_, X)


class CSFInflowCoupling:
    """Global BOLD - CSF inflow coupling (scripts/csf_inflow_coupling.py): cross-correlation of the
    cortical global signal with the raw-signal CSF inflow at the 4th ventricle (most negative r
    and its lag, most positive r, -dgBOLD/dt coupling), CSF and global-signal amplitudes, and an
    indicator of whether the 4th ventricle was in the inferior slices. No labels are used to
    build it; scans without a usable inflow slice get the training-fold means (indicator = 0)."""

    name = "csfcpl"
    COLS = ["csf_ok", "r_neg", "lag_neg", "r_pos", "r_deriv", "csf_amp", "gbold_amp"]
    DEFAULT = "/data/datasets/vmiguel/csf_inflow/abide1.csv,/data/datasets/vmiguel/csf_inflow/abide2.csv"
    _table = None

    @classmethod
    def table(cls):
        if cls._table is None:
            import os
            paths = [p for p in os.environ.get("ABIDEFC_CSF_CPL", cls.DEFAULT).split(",") if os.path.exists(p)]
            t = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("session").set_index("session")
            cls._table = t.reindex(columns=cls.COLS)
        return cls._table

    def _raw(self, meta):
        X = self.table().reindex(meta["session"].astype(str).to_numpy()).to_numpy(float)
        X[:, 0] = np.nan_to_num(X[:, 0], nan=0.0)
        return X

    def fit(self, series, meta):
        self.mean_ = np.nan_to_num(np.nanmean(self._raw(meta), axis=0))
        return self

    def transform(self, series, meta):
        X = self._raw(meta)
        return np.where(np.isnan(X), self.mean_, X)


class NormativeDeviation:
    """Normative-model deviations of a feature block. On the TRAINING controls only, every
    feature is modelled as mean(age, age^2, sex, site) and log-variance(age, age^2); every
    subject is then scored as z = (x - mean) / sd, i.e. how atypical the feature is for a typical
    person of that age, sex and site. Age is clipped to the training-control range and z to +-6.
    An unseen site (leave-site-out) gets the reference-site mean."""

    def __init__(self, inner):
        self.inner = inner
        self.name = f"norm:{inner.name}"

    def _design(self, meta):
        age = meta["age_at_scan"].fillna(self.age_med_).to_numpy(float)
        a = (np.clip(age, self.age_lo_, self.age_hi_) - self.age_mu_) / self.age_sd_
        male = (meta["sex"] == "Male").to_numpy(float)
        cols = [np.ones_like(a), a, a ** 2, male]
        cols += [(meta["scanner_manufacturer"] == s).to_numpy(float) for s in self.sites_]
        return np.column_stack(cols), np.column_stack([np.ones_like(a), a, a ** 2])

    def fit(self, series, meta):
        self.inner.fit(series, meta)
        X = self.inner.transform(series, meta)
        tdc = (meta["DX"] != "ASD").to_numpy()
        age = meta["age_at_scan"]
        self.age_med_ = float(age.median())
        a = age[tdc].fillna(self.age_med_).to_numpy(float)
        self.age_lo_, self.age_hi_ = float(a.min()), float(a.max())
        self.age_mu_, self.age_sd_ = float(a.mean()), float(a.std() or 1.0)
        self.sites_ = sorted(meta.loc[tdc, "scanner_manufacturer"].dropna().unique())[1:]
        D, S = self._design(meta)
        D, S, Xc = D[tdc], S[tdc], X[tdc]
        self.beta_ = np.linalg.solve(D.T @ D + 1e-3 * np.eye(D.shape[1]), D.T @ Xc)
        res = Xc - D @ self.beta_
        self.gamma_ = np.linalg.lstsq(S, np.log(res ** 2 + 1e-12), rcond=None)[0]
        return self

    def transform(self, series, meta):
        X = self.inner.transform(series, meta)
        D, S = self._design(meta)
        z = (X - D @ self.beta_) / np.exp(0.5 * (S @ self.gamma_))
        return np.clip(z, -6, 6)


class SiteProjection:
    """Site invariance for a linear model: remove from a feature block the directions along which
    the TRAINING sites differ. A site's offset is within-class (its class means minus the overall
    class means, averaged over the classes it has with >= min_n sessions), so a site's ASD/TDC mix
    does not put diagnosis into the removed subspace. Fitted on the training fold only; at transform
    time every session (seen or unseen site) is projected the same way, without labels or site.
    Linear stand-in for site-counterfactual augmentation (training copies shifted by site offsets)."""

    def __init__(self, inner, min_n=5):
        self.inner, self.min_n = inner, min_n
        self.name = f"siteproj:{inner.name}"

    def fit(self, series, meta):
        self.inner.fit(series, meta)
        X = self.inner.transform(series, meta)
        site = meta["scanner_manufacturer"].to_numpy()
        dx = meta["DX"].to_numpy()
        g = {c: X[dx == c].mean(0) for c in np.unique(dx)}
        offs = []
        for s in np.unique(site):
            o = [X[(site == s) & (dx == c)].mean(0) - g[c] for c in g
                 if ((site == s) & (dx == c)).sum() >= self.min_n]
            if o:
                offs.append(np.mean(o, axis=0))
        D = np.array(offs)
        D -= D.mean(0)
        _, sv, vt = np.linalg.svd(D, full_matrices=False)
        self.V_ = vt[sv > 1e-8 * sv.max()] if sv.size and sv.max() > 0 else np.zeros((0, X.shape[1]))
        return self

    def transform(self, series, meta):
        X = self.inner.transform(series, meta)
        return X - (X @ self.V_.T) @ self.V_


class FullScaleIQ:
    """Full-scale IQ as one extra column (sub-analysis only: IQ is not part of the MRI). Missing
    or non-positive values are filled with the training-fold median."""

    name = "fiq"

    def fit(self, series, meta):
        self.median_ = float(meta["fiq"].where(meta["fiq"] > 0).median())
        return self

    def transform(self, series, meta):
        return meta["fiq"].where(meta["fiq"] > 0).fillna(self.median_).to_numpy(float)[:, None]


class Confounds:
    """Age, sex, scanner manufacturer and head motion. Used alone as a baseline and
    appended to brain features, so we can tell whether fMRI adds anything beyond them."""

    name = "confounds"
    numeric = ["age_at_scan", "mean_fd_power"]

    def fit(self, series, meta: pd.DataFrame):
        self.medians_ = meta[self.numeric].median()
        self.scanners_ = sorted(meta["scanner_manufacturer"].dropna().unique())
        return self

    def transform(self, series, meta: pd.DataFrame):
        num = meta[self.numeric].fillna(self.medians_).to_numpy(float)
        sex = (meta["sex"] == "Male").to_numpy(float)[:, None]
        scan = np.stack([(meta["scanner_manufacturer"] == s).to_numpy(float) for s in self.scanners_], axis=1)
        return np.hstack([num, sex, scan])


class ConfoundsNoFD(Confounds):
    """Confounds without head motion (age, sex, scanner): motion check, so the classifier cannot use mean FD."""

    name = "confoundsnofd"
    numeric = ["age_at_scan"]


class ConfoundsNoSite(Confounds):
    """Confounds without the site one-hot (age, mean FD, sex): does the site term shift the scores of unseen sites?"""

    name = "confoundsnosite"

    def transform(self, series, meta: pd.DataFrame):
        return super().transform(series, meta)[:, :len(self.numeric) + 1]


class MotionResidual:
    """Regress head motion (mean FD Power, linear + quadratic) out of every column of the wrapped
    feature block. Betas are estimated on the training fold only and applied to the test fold, so
    the classifier cannot use variance that is linearly explained by motion."""

    def __init__(self, inner):
        self.inner = inner
        self.name = f"fdres:{inner.name}"

    def _design(self, meta):
        fd = meta["mean_fd_power"].fillna(self.fd_median_).to_numpy(float)
        fd = (fd - self.fd_mean_) / self.fd_sd_
        return np.column_stack([np.ones_like(fd), fd, fd ** 2])

    def fit(self, series, meta):
        self.inner.fit(series, meta)
        fd = meta["mean_fd_power"]
        self.fd_median_ = float(fd.median())
        fd = fd.fillna(self.fd_median_).to_numpy(float)
        self.fd_mean_, self.fd_sd_ = float(fd.mean()), float(fd.std() or 1.0)
        X, D = self.inner.transform(series, meta), self._design(meta)
        self.beta_ = np.linalg.lstsq(D, X, rcond=None)[0]
        self.beta_[0] = 0.0          # keep the intercept: remove only the motion-explained part
        return self

    def transform(self, series, meta):
        return self.inner.transform(series, meta) - self._design(meta) @ self.beta_


class Combined:
    def __init__(self, parts):
        self.parts = parts
        self.name = "+".join(p.name for p in parts)

    def fit(self, series, meta):
        for p in self.parts:
            p.fit(series, meta)
        return self

    def transform(self, series, meta):
        return np.hstack([p.transform(series, meta) for p in self.parts])


def make_features(spec: str, tr: float = 3.0, seed: int = 0):
    """spec examples: 'fc', 'leida5', 'leida2-20' (all K, FO), 'leida2-20d' (FO + dwell),
    'tangent', 'combat:fc', 'combat:tangent+confounds' (ComBat on the brain block only),
    'confounds', 'fc+confounds', 'leida2-20+confounds'."""
    parts = []
    for tok in spec.split("+"):
        if tok.startswith("norm:"):
            parts.append(NormativeDeviation(make_features(tok[len("norm:"):], tr=tr, seed=seed)))
        elif tok.startswith("siteproj:"):
            parts.append(SiteProjection(make_features(tok[len("siteproj:"):], tr=tr, seed=seed)))
        elif tok.startswith("combat:"):
            parts.append(ComBat(make_features(tok[len("combat:"):], tr=tr, seed=seed)))
        elif tok.startswith("fdres:"):
            parts.append(MotionResidual(make_features(tok[len("fdres:"):], tr=tr, seed=seed)))
        elif tok.startswith("csfx:"):
            parts.append(CSFExtraROI(make_features(tok[len("csfx:"):], tr=tr, seed=seed)))
        elif re.match(r"vent(\d*):", tok):
            pct, rest = re.match(r"vent(\d*):(.*)", tok).groups()
            parts.append(VentricleROI(make_features(rest, tr=tr, seed=seed), thr=int(pct or 50) / 100))
        elif tok == "tangent":
            parts.append(TangentFC())
        elif tok == "pcorroas":
            parts.append(PartialCorrOAS())
        elif tok == "tangentnode":
            parts.append(TangentNodeStrength())
        elif tok == "wbag":
            parts.append(WindowTangentBags(seed=seed))
        elif re.fullmatch(r"rtangent\d*", tok):
            parts.append(SiteRecenteredTangent(lam=int(tok[8:]) if tok[8:] else None))
        elif tok == "tangentnet":
            parts.append(TangentNetwork())
        elif tok == "fiq":
            parts.append(FullScaleIQ())
        elif tok.startswith("bjroi"):
            parts.append(BrainJEPARegionPCA(int(tok[5:] or 100), seed=seed))
        elif tok == "csfcpl":
            parts.append(CSFInflowCoupling())
        elif tok == "leidavox":
            parts.append(VoxelLEiDAOccupancy())
        elif tok == "bjemb":
            parts.append(BrainJEPAEmbedding())
        elif tok == "gmvol":
            parts.append(GreyMatterVolume())
        elif tok == "antiph":
            parts.append(AntiPhaseFraction())
        elif tok == "lev":
            parts.append(LeadingEigenvectorROI())
        elif tok in ("plv", "phasei"):
            parts.append(PhaseCoherency(tok))
        elif tok == "alff":
            parts.append(RelativeALFF())
        elif tok in ("tangent_s5", "tangent_s4"):
            parts.append(BandTangent(tok.split("_")[1]))
        elif tok == "fc":
            parts.append(FunctionalConnectivity())
        elif tok == "lag1a":
            parts.append(LaggedFCAsym())
        elif re.fullmatch(r"leida\d+-\d+d?", tok):
            a, b = re.findall(r"\d+", tok)
            parts.append(LEiDAMultiK(int(a), int(b), tr=tr, seed=seed, dwell=tok.endswith("d")))
        elif tok.startswith("leida"):
            parts.append(LEiDA(int(tok[5:] or 5), tr=tr, seed=seed))
        elif tok == "confounds":
            parts.append(Confounds())
        elif tok == "confoundsnofd":
            parts.append(ConfoundsNoFD())
        elif tok == "confoundsnosite":
            parts.append(ConfoundsNoSite())
        else:
            raise ValueError(f"unknown feature block: {tok}")
    return parts[0] if len(parts) == 1 else Combined(parts)
