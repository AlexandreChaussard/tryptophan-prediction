import re
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

class HodgeLogisticRegression(BaseEstimator, ClassifierMixin):
    """In-model Hodge logistic regression: logit(p) = alpha + Z @ B_G @ w + C @ beta.

    Expects a single matrix X where X[:, :d] are log/CLR metabolites (d = B_G.shape[0])
    and X[:, d:] are optional non-Hodge covariates C.
    """

    def __init__(self, B_G, lambda_w=1.0, lambda_beta=0.0, edge_resistances=None,
                 scale_M=True, scale_C=True, max_iter=50, tol=1e-11):
        self.B_G = B_G
        self.lambda_w = lambda_w
        self.lambda_beta = lambda_beta
        self.edge_resistances = edge_resistances
        self.scale_M = scale_M  # True: weighted StandardScaler on M = Z @ B_G (variation-weighted Hodge)
        self.scale_C = scale_C  # True: weighted StandardScaler on clinical covariates C
        self.max_iter = max_iter
        self.tol = tol

    def _split_inputs(self, X):
        X = np.asarray(X, dtype=np.float64)
        d = self.B_G.shape[0]
        if X.ndim != 2 or X.shape[1] < d:
            raise ValueError(f"Expected 2D array X with at least {d} columns, got shape {X.shape}.")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input X contains NaN or Inf.")
        return X[:, :d], (X[:, d:] if X.shape[1] > d else None)

    def fit(self, X, y, sample_weight=None):
        if self.lambda_w <= 0:
            raise ValueError("lambda_w must be > 0 to guarantee Hodge uniqueness on cycles.")
        Z, C_arr = self._split_inputs(X)
        self.n_features_in_ = Z.shape[1] + (0 if C_arr is None else C_arr.shape[1])

        B = np.asarray(self.B_G, dtype=np.float64)
        r = np.ones(B.shape[1], dtype=np.float64) if self.edge_resistances is None \
            else np.asarray(self.edge_resistances, dtype=np.float64)

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("HodgeLogisticRegression only supports binary classification.")

        n = len(y_idx)
        if sample_weight is None:
            sw = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64)
            if sw.ndim != 1 or sw.shape[0] != n:
                raise ValueError(f"sample_weight must be 1D of length {n}, got shape {sw.shape}.")
            if not np.all(np.isfinite(sw)) or np.any(sw < 0.0) or sw.sum() <= 0.0:
                raise ValueError("sample_weight must be finite, non-negative, with positive sum.")
            sw = sw / sw.sum()

        with torch.no_grad():
            B_t = torch.tensor(B, dtype=torch.float64)
            M = (torch.tensor(Z, dtype=torch.float64) @ B_t).numpy()

        if self.scale_M:
            self.scaler_M_ = StandardScaler().fit(M, sample_weight=sw)
            M_s = self.scaler_M_.transform(M)
        else:
            self.scaler_M_ = None
            M_s = M

        if C_arr is not None:
            if self.scale_C:
                self.scaler_C_ = StandardScaler().fit(C_arr, sample_weight=sw)
                C_s = self.scaler_C_.transform(C_arr)
            else:
                self.scaler_C_ = None
                C_s = C_arr
        else:
            self.scaler_C_ = None
            C_s = None

        m = B.shape[1]
        p = 0 if C_s is None else C_s.shape[1]

        with torch.no_grad():
            cols = [torch.ones((n, 1), dtype=torch.float64), torch.tensor(M_s, dtype=torch.float64)]
            if C_s is not None:
                cols.append(torch.tensor(C_s, dtype=torch.float64))
            X_t = torch.cat(cols, dim=1)
            y_t = torch.tensor(y_idx, dtype=torch.float64)
            sw_t = torch.tensor(sw, dtype=torch.float64)

            pen = torch.zeros(1 + m + p, dtype=torch.float64)
            pen[1:1 + m] = self.lambda_w * torch.tensor(r, dtype=torch.float64)
            if p > 0 and self.lambda_beta > 0.0:
                pen[1 + m:] = self.lambda_beta

            eye = torch.eye(1 + m + p, dtype=torch.float64)
            params = torch.zeros(1 + m + p, dtype=torch.float64)

            for _ in range(self.max_iter):
                logits = X_t @ params
                prob = torch.sigmoid(logits)
                grad = X_t.T @ (sw_t * (prob - y_t)) + pen * params
                if grad.abs().max().item() < self.tol:
                    break
                H = (X_t.T * (sw_t * prob * (1.0 - prob))) @ X_t + torch.diag(pen) + 1e-12 * eye
                step = torch.linalg.solve(H, grad)
                loss0 = torch.sum(sw_t * (F.softplus(logits) - y_t * logits)) + 0.5 * torch.sum(pen * params * params)
                g_dot_s = torch.dot(grad, step)
                t_step = 1.0
                while t_step > 1e-8:
                    cand = params - t_step * step
                    lg = X_t @ cand
                    loss1 = torch.sum(sw_t * (F.softplus(lg) - y_t * lg)) + 0.5 * torch.sum(pen * cand * cand)
                    if loss1 <= loss0 - 1e-4 * t_step * g_dot_s:
                        params = cand
                        break
                    t_step *= 0.5
                else:
                    params = params - t_step * step

            w_scaled = params[1:1 + m].numpy().copy()
            intercept = float(params[0].item())
            beta_scaled = None if p == 0 else params[1 + m:].numpy().copy()

        # Back-transform to raw log-odds units (preserves B_G @ w_ = theta_ and weighted Hodge KKT)
        self.w_scaled_ = w_scaled
        if self.scaler_M_ is not None:
            self.w_ = self.w_scaled_ / self.scaler_M_.scale_
            intercept -= float(self.scaler_M_.mean_ @ self.w_)
            self.effective_resistances_ = r * (self.scaler_M_.scale_ ** 2)
        else:
            self.w_ = self.w_scaled_.copy()
            self.effective_resistances_ = r.copy()

        with torch.no_grad():
            self.theta_ = (B_t @ torch.tensor(self.w_, dtype=torch.float64)).numpy().copy()

        if beta_scaled is not None:
            self.beta_scaled_ = beta_scaled
            if self.scaler_C_ is not None:
                self.beta_ = self.beta_scaled_ / self.scaler_C_.scale_
                intercept -= float(self.scaler_C_.mean_ @ self.beta_)
            else:
                self.beta_ = self.beta_scaled_.copy()
        else:
            self.beta_scaled_ = self.beta_ = None

        self.intercept_ = intercept
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["w_", "intercept_"])
        Z, C_arr = self._split_inputs(X)
        n_cols = Z.shape[1] + (0 if C_arr is None else C_arr.shape[1])
        if n_cols != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {n_cols}.")
        with torch.no_grad():
            logits = self.intercept_ + (
                    torch.tensor(Z, dtype=torch.float64) @ torch.tensor(self.theta_, dtype=torch.float64)
            ).numpy()
            if self.beta_ is not None:
                logits = logits + (
                        torch.tensor(C_arr, dtype=torch.float64) @ torch.tensor(self.beta_, dtype=torch.float64)
                ).numpy()
        return logits

    def predict_proba(self, X):
        logits = self.decision_function(X)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


TRYPTOPHAN_EDGES = [
    # Serotonin branch
    ("TRYPTOPHAN", "5-HTP"), ("5-HTP", "SEROTONIN"),
    ("SEROTONIN", "5-HIAA"), ("SEROTONIN", "N-ACETYLSEROTONIN"),
    ("N-ACETYLSEROTONIN", "MELATONIN"),
    # Kynurenine / IDO branch
    ("TRYPTOPHAN", "KYNURENINE"), ("KYNURENINE", "KYNURENIC ACID"),
    ("KYNURENINE", "3H-KYN"), ("3H-KYN", "XANTHURENIC ACID"),
    ("3H-KYN", "3-HAA"), ("3-HAA", "PICOLINIC ACID"),
    ("3-HAA", "QUINOLINIC ACID"), ("QUINOLINIC ACID", "NAD"),
    # Indole / AhR branch
    ("TRYPTOPHAN", "IPYA"), ("IPYA", "ILA"), ("ILA", "IA"), ("IA", "IPA"),
    ("IPYA", "IAAld"), ("TRYPTOPHAN", "INDOLE"), ("INDOLE", "INDOLE-SULFONIC ACID"),
    ("TRYPTOPHAN", "IAM"), ("IAM", "IAA"), ("IAA", "IAld"),
    ("TRYPTOPHAN", "TRYPTAMINE"), ("TRYPTAMINE", "IAAld"),
    ("IAAld", "IAA"), ("IAAld", "TRYPTOPHOL"),
]

_ALIASES = {
    "TRYPTOPHAN": ["tryptophan", "tryptophane", "trp"],
    "5-HTP": ["5-htp", "5-oh-tryptophane", "5-oh-tryptophan", "5-hydroxytryptophan"],
    "SEROTONIN": ["serotonin", "serotonine", "5-ht"],
    "5-HIAA": ["5-hiaa", "5-oh-indole acetic acid", "5-hydroxyindoleacetic acid"],
    "N-ACETYLSEROTONIN": ["n-acetylserotonin", "n-acetyl-serotonine", "n-acetyl-serotonin"],
    "MELATONIN": ["melatonin", "melatonine"],
    "KYNURENINE": ["kynurenine", "kyn"],
    "KYNURENIC ACID": ["kynurenic acid", "kyna"],
    "3H-KYN": ["3h-kyn", "3-oh-kynurenine", "3-hydroxykynurenine", "3-hk"],
    "XANTHURENIC ACID": ["xanthurenic acid", "xa"],
    "3-HAA": ["3-haa", "3-oh-anthranilic acid", "3-hydroxyanthranilic acid"],
    "PICOLINIC ACID": ["picolinic acid"],
    "QUINOLINIC ACID": ["quinolinic acid", "quin"],
    "NAD": ["nad", "nad+"],
    "IPYA": ["ipya", "indole-3-pyruvic acid", "indolepyruvic acid"],
    "ILA": ["ila", "indole-3-lactic acid", "indolelactic acid"],
    "IA": ["ia", "indole-3-acrylic acid", "indoleacrylic acid"],
    "IPA": ["ipa", "indole-3-propionic acid", "indolepropionic acid"],
    "INDOLE": ["indole"],
    "INDOLE-SULFONIC ACID": ["indole-sulfonic acid", "indole-3-sulfate", "indoxyl sulfate"],
    "IAM": ["iam", "indole-3-acetamide", "indoleacetamide"],
    "TRYPTAMINE": ["tryptamine"],
    "IAAld": ["iaald", "indole-3-acetaldehyde", "indoleacetaldehyde"],
    "IAA": ["iaa", "indole-3-acetic acid", "indoleacetic acid"],
    "IAld": ["iald", "indole-3-aldehyde", "indole-3-carboxaldehyde"],
    "TRYPTOPHOL": ["tryptophol", "indole-3-ethanol"],
}

_NORM = lambda s: re.sub(r"[\s_\-]+", "", s.strip().lower())
_ALIAS_MAP = {_NORM(a): canon for canon, names in _ALIASES.items() for a in [canon, *names]}


def _full_graph_matrices(edges=TRYPTOPHAN_EDGES):
    nodes = list(dict.fromkeys(v for e in edges for v in e))
    idx = {n: i for i, n in enumerate(nodes)}
    B = np.zeros((len(nodes), len(edges)), dtype=np.float64)
    for k, (u, v) in enumerate(edges):
        B[idx[u], k], B[idx[v], k] = -1.0, 1.0
    return nodes, idx, B


def _directed_reach(adj, start):
    dist, q = {start: 0}, deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def build_tryptophan_incidence(metabolites, reduction="kron", tol=1e-10):
    """Build incidence matrix B_G (d x m) aligned with `metabolites`.

    Returns:
        B_G: np.ndarray of shape (len(metabolites), m) with entries in {-1, 0, +1}.
        edges: list of (u_name, v_name) tuples using the caller's metabolite names.
        resistances: np.ndarray of shape (m,) giving effective edge resistances.
    """
    nodes, idx, B_full = _full_graph_matrices()
    canon = []
    for name in metabolites:
        key = _NORM(name)
        if key not in _ALIAS_MAP:
            raise ValueError(f"Unrecognized metabolite: '{name}'")
        canon.append(_ALIAS_MAP[key])
    if len(set(canon)) != len(canon):
        raise ValueError("Duplicate metabolites detected after name normalization.")

    obs_idx = [idx[c] for c in canon]
    obs_set = set(obs_idx)
    unobs_idx = [i for i in range(len(nodes)) if i not in obs_set]

    adj = {}
    for u, v in TRYPTOPHAN_EDGES:
        adj.setdefault(u, []).append(v)
    depth = _directed_reach(adj, "TRYPTOPHAN")
    reach = {c: _directed_reach(adj, c) for c in canon}
    edge_set = set(TRYPTOPHAN_EDGES)

    edges, resistances = [], []

    if reduction == "kron":
        L = B_full @ B_full.T
        L_oo = L[np.ix_(obs_idx, obs_idx)]
        if unobs_idx:
            L_ou = L[np.ix_(obs_idx, unobs_idx)]
            L_uu = L[np.ix_(unobs_idx, unobs_idx)]
            L_red = L_oo - L_ou @ np.linalg.solve(L_uu, L_ou.T)
        else:
            L_red = L_oo

        for i in range(len(canon)):
            for j in range(i + 1, len(canon)):
                g = -L_red[i, j]
                if g > tol:
                    ci, cj = canon[i], canon[j]
                    # Orient along biochemical direction when available
                    if (ci, cj) in edge_set or (cj in reach[ci] and ci not in reach[cj]):
                        u_i, v_i = i, j
                    elif (cj, ci) in edge_set or (ci in reach[cj] and cj not in reach[ci]):
                        u_i, v_i = j, i
                    else:
                        u_i, v_i = (i, j) if depth.get(ci, 99) <= depth.get(cj, 99) else (j, i)
                    edges.append((u_i, v_i))
                    resistances.append(1.0 / g)

    elif reduction == "directed":
        obs_by_canon = {c: i for i, c in enumerate(canon)}
        for i, ci in enumerate(canon):
            dist, q = {ci: 0}, deque([ci])
            while q:
                u = q.popleft()
                for v in adj.get(u, ()):
                    if v in dist:
                        continue
                    dist[v] = dist[u] + 1
                    if v in obs_by_canon:
                        edges.append((i, obs_by_canon[v]))
                        resistances.append(float(dist[v]))
                    else:
                        q.append(v)  # only traverse through unobserved intermediates
    else:
        raise ValueError("reduction must be 'kron' or 'directed'.")

    B_G = np.zeros((len(metabolites), len(edges)), dtype=np.float64)
    for k, (u_i, v_i) in enumerate(edges):
        B_G[u_i, k], B_G[v_i, k] = -1.0, 1.0

    named_edges = [(metabolites[u_i], metabolites[v_i]) for u_i, v_i in edges]
    return B_G, named_edges, np.asarray(resistances, dtype=np.float64)


def lift_to_full_tryptophan_graph(theta_obs, metabolites):
    """Lift fitted zero-sum theta_obs onto all 27 reactions of the full pathway."""
    nodes, idx, B_full = _full_graph_matrices()
    theta_full = np.zeros(len(nodes), dtype=np.float64)
    for val, name in zip(theta_obs, metabolites):
        theta_full[idx[_ALIAS_MAP[_NORM(name)]]] = val
    w_full = B_full.T @ np.linalg.pinv(B_full @ B_full.T) @ theta_full
    return list(zip(TRYPTOPHAN_EDGES, w_full))