"""Hand-written histogram regression tree and gradient boosting.

This is a from-scratch implementation using only numpy.  It is deliberately
kept small and readable: features are quantile-binned, split search uses
weighted SSE histograms, missing values are routed natively, and leaf values
are weighted means with L2 shrinkage.  No sklearn/tree/boosting package is
used anywhere in this project's model code.
"""
from __future__ import annotations

import numpy as np


def make_bin_edges(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Quantile bin edges per feature, fitted on training rows only."""
    X = np.asarray(X, dtype=float)
    edges: list[np.ndarray] = []
    qs = np.linspace(0, 100, n_bins + 1)[1:-1]
    for j in range(X.shape[1]):
        col = X[:, j]
        vals = col[~np.isnan(col)]
        if len(vals) == 0:
            edges.append(np.array([], dtype=float))
        else:
            e = np.unique(np.percentile(vals, qs))
            edges.append(e.astype(float))
    return edges


def bin_matrix(X: np.ndarray, edges: list[np.ndarray], n_bins: int) -> np.ndarray:
    """Map features to bins 0..n_bins-1; missing values map to n_bins."""
    X = np.asarray(X, dtype=float)
    out = np.empty(X.shape, dtype=np.int16)
    for j, e in enumerate(edges):
        col = X[:, j]
        miss = np.isnan(col)
        if len(e) == 0:
            b = np.zeros(len(col), dtype=np.int16)
        else:
            b = np.searchsorted(e, np.nan_to_num(col, nan=0.0), side="right").astype(np.int16)
            b = np.clip(b, 0, n_bins - 1)
        b[miss] = n_bins
        out[:, j] = b
    return out


class HistogramRegressionTree:
    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 20,
        min_samples_split: int = 40,
        n_bins: int = 32,
        l2: float = 1.0,
        max_features: float | int | None = 0.7,
        min_impurity_decrease: float = 0.0,
        random_state: int = 42,
    ):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_samples_split = int(min_samples_split)
        self.n_bins = int(n_bins)
        self.l2 = float(l2)
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.random_state = int(random_state)

        self.edges_: list[np.ndarray] | None = None
        self.n_features_in_: int = 0
        self.feature_: np.ndarray | None = None
        self.split_bin_: np.ndarray | None = None
        self.missing_left_: np.ndarray | None = None
        self.left_: np.ndarray | None = None
        self.right_: np.ndarray | None = None
        self.value_: np.ndarray | None = None
        self.is_leaf_: np.ndarray | None = None
        self.feature_importances_: np.ndarray | None = None
        self.n_nodes_: int = 0

    # ------------------------------------------------------------------
    def _new_node(self) -> int:
        i = self.n_nodes_
        self.n_nodes_ += 1
        self.feature_.append(-1)
        self.split_bin_.append(-1)
        self.missing_left_.append(0)
        self.left_.append(-1)
        self.right_.append(-1)
        self.value_.append(0.0)
        self.is_leaf_.append(True)
        return i

    def _feature_subset(self, d: int, rng: np.random.Generator) -> np.ndarray:
        mf = self.max_features
        if mf is None:
            return np.arange(d)
        if isinstance(mf, float):
            k = max(1, int(np.ceil(mf * d)))
        else:
            k = max(1, min(int(mf), d))
        if k >= d:
            return np.arange(d)
        return rng.choice(d, size=k, replace=False)

    def fit_binned(
        self,
        bins: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None,
        edges: list[np.ndarray],
        n_features: int,
    ) -> "HistogramRegressionTree":
        bins = np.asarray(bins, dtype=np.int16)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)
        self.edges_ = edges
        self.n_features_in_ = n_features
        self.feature_ = []
        self.split_bin_ = []
        self.missing_left_ = []
        self.left_ = []
        self.right_ = []
        self.value_ = []
        self.is_leaf_ = []
        self.n_nodes_ = 0
        self.feature_importances_ = np.zeros(n_features, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n_bins = self.n_bins
        eps = 1e-12
        root = self._new_node()

        def build(idx: np.ndarray, depth: int, node: int) -> None:
            n = len(idx)
            w_node = w[idx]
            y_node = y[idx]
            sw = float(w_node.sum())
            swy = float((w_node * y_node).sum())
            swy2 = float((w_node * y_node * y_node).sum())
            parent_sse = swy2 - (swy * swy) / (sw + eps)
            leaf_val = swy / (sw + self.l2)

            if depth >= self.max_depth or n < self.min_samples_split or n < 2 * self.min_samples_leaf:
                self.value_[node] = leaf_val
                return

            best_gain = 0.0
            best_f = -1
            best_k = -1
            best_missing_left = False
            feats = self._feature_subset(n_features, rng)
            for f in feats:
                b = bins[idx, f]
                wb = np.bincount(b, weights=w_node, minlength=n_bins + 1).astype(float)
                wyb = np.bincount(b, weights=w_node * y_node, minlength=n_bins + 1).astype(float)
                wy2b = np.bincount(b, weights=w_node * y_node * y_node, minlength=n_bins + 1).astype(float)
                nb = np.bincount(b, minlength=n_bins + 1).astype(float)
                total_w = wb[:n_bins].sum()
                total_wy = wyb[:n_bins].sum()
                total_wy2 = wy2b[:n_bins].sum()
                total_n = nb[:n_bins].sum()
                wm, wym, wy2m, nm = wb[n_bins], wyb[n_bins], wy2b[n_bins], nb[n_bins]
                cw = np.cumsum(wb[:n_bins])[:-1]
                cwy = np.cumsum(wyb[:n_bins])[:-1]
                cwy2 = np.cumsum(wy2b[:n_bins])[:-1]
                cn = np.cumsum(nb[:n_bins])[:-1]
                rw = total_w - cw
                rwy = total_wy - cwy
                rwy2 = total_wy2 - cwy2
                rn = total_n - cn

                # missing -> left
                lw = cw + wm
                lwy = cwy + wym
                lwy2 = cwy2 + wy2m
                ln = cn + nm
                valid_l = (ln >= self.min_samples_leaf) & (rn >= self.min_samples_leaf) & (lw > 0) & (rw > 0)
                sse_l = (lwy2 - lwy * lwy / (lw + eps)) + (rwy2 - rwy * rwy / (rw + eps))
                gain_l = np.where(valid_l, parent_sse - sse_l, -np.inf)

                # missing -> right
                rw2 = rw + wm
                rwy2_ = rwy + wym
                rwy22 = rwy2 + wy2m
                rn2 = rn + nm
                valid_r = (cn >= self.min_samples_leaf) & (rn2 >= self.min_samples_leaf) & (cw > 0) & (rw2 > 0)
                sse_r = (cwy2 - cwy * cwy / (cw + eps)) + (rwy22 - rwy2_ * rwy2_ / (rw2 + eps))
                gain_r = np.where(valid_r, parent_sse - sse_r, -np.inf)

                k_l = int(np.argmax(gain_l))
                g_l = float(gain_l[k_l])
                k_r = int(np.argmax(gain_r))
                g_r = float(gain_r[k_r])
                if g_l >= g_r:
                    g, k, miss_left = g_l, k_l, True
                else:
                    g, k, miss_left = g_r, k_r, False
                if g > best_gain:
                    best_gain, best_f, best_k, best_missing_left = g, int(f), k, miss_left

            if best_f < 0 or best_gain <= self.min_impurity_decrease:
                self.value_[node] = leaf_val
                return

            b = bins[idx, best_f]
            go_left = (b <= best_k) | ((b == n_bins) & best_missing_left)
            left_idx = idx[go_left]
            right_idx = idx[~go_left]
            if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
                self.value_[node] = leaf_val
                return

            self.feature_[node] = best_f
            self.split_bin_[node] = best_k
            self.missing_left_[node] = 1 if best_missing_left else 0
            self.is_leaf_[node] = False
            self.feature_importances_[best_f] += best_gain
            lch = self._new_node()
            rch = self._new_node()
            self.left_[node] = lch
            self.right_[node] = rch
            build(left_idx, depth + 1, lch)
            build(right_idx, depth + 1, rch)

        build(np.arange(len(y)), 0, root)
        self.feature_ = np.asarray(self.feature_, dtype=np.int32)
        self.split_bin_ = np.asarray(self.split_bin_, dtype=np.int32)
        self.missing_left_ = np.asarray(self.missing_left_, dtype=bool)
        self.left_ = np.asarray(self.left_, dtype=np.int32)
        self.right_ = np.asarray(self.right_, dtype=np.int32)
        self.value_ = np.asarray(self.value_, dtype=float)
        self.is_leaf_ = np.asarray(self.is_leaf_, dtype=bool)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "HistogramRegressionTree":
        X = np.asarray(X, dtype=float)
        edges = make_bin_edges(X, self.n_bins)
        bins = bin_matrix(X, edges, self.n_bins)
        return self.fit_binned(bins, y, sample_weight, edges, X.shape[1])

    def predict_binned(self, bins: np.ndarray) -> np.ndarray:
        if self.value_ is None:
            raise RuntimeError("Tree is not fitted")
        bins = np.asarray(bins, dtype=np.int16)
        n = len(bins)
        node = np.zeros(n, dtype=np.int32)
        # iterative traversal (depth is small); vectorised per level
        for _ in range(self.max_depth + 2):
            active = ~self.is_leaf_[node]
            if not active.any():
                break
            rows = np.where(active)[0]
            nd = node[rows]
            f = self.feature_[nd]
            b = bins[rows, f]
            go_left = (b <= self.split_bin_[nd]) | ((b == self.n_bins) & self.missing_left_[nd])
            node[rows] = np.where(go_left, self.left_[nd], self.right_[nd])
        return self.value_[node]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.edges_ is None:
            raise RuntimeError("Tree is not fitted")
        bins = bin_matrix(X, self.edges_, self.n_bins)
        return self.predict_binned(bins)


class GradientBoostingRegressor:
    """Gradient boosted regression trees, hand-written.

    Supports squared-error and Huber loss.  For Huber loss the pseudo-residual
    is ``clip(y - pred, -delta, delta)`` and leaf values are weighted means of
    the pseudo-residual (a Newton step with unit diagonal Hessian).  Early
    stopping always monitors validation MAE, matching the evaluation metric.
    """

    def __init__(
        self,
        n_estimators: int = 250,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        min_samples_split: int = 50,
        n_bins: int = 32,
        l2: float = 1.0,
        subsample: float = 0.85,
        max_features: float | int | None = 0.7,
        random_state: int = 42,
        early_stopping: bool = True,
        n_iter_no_change: int = 20,
        tol: float = 1e-4,
        min_impurity_decrease: float = 0.0,
        loss: str = "squared",
        huber_delta: float = 1.0,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_samples_split = int(min_samples_split)
        self.n_bins = int(n_bins)
        self.l2 = float(l2)
        self.subsample = float(subsample)
        self.max_features = max_features
        self.random_state = int(random_state)
        self.early_stopping = bool(early_stopping)
        self.n_iter_no_change = int(n_iter_no_change)
        self.tol = float(tol)
        self.min_impurity_decrease = float(min_impurity_decrease)
        if loss not in {"squared", "huber"}:
            raise ValueError(f"unsupported loss: {loss!r}")
        self.loss = str(loss)
        self.huber_delta = float(huber_delta)

        self.init_: float = 0.0
        self.trees_: list[HistogramRegressionTree] = []
        self.edges_: list[np.ndarray] | None = None
        self.n_features_in_: int = 0
        self.feature_importances_: np.ndarray | None = None
        self.best_iteration_: int = 0
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "GradientBoostingRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        self.n_features_in_ = d
        w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)
        self.init_ = float(np.sum(w * y) / np.sum(w))
        self.edges_ = make_bin_edges(X, self.n_bins)
        bins = bin_matrix(X, self.edges_, self.n_bins)
        bins_val = None
        if X_val is not None and y_val is not None and len(X_val) > 0:
            bins_val = bin_matrix(np.asarray(X_val, dtype=float), self.edges_, self.n_bins)
        pred = np.full(n, self.init_, dtype=float)
        pred_val = np.full(len(bins_val), self.init_, dtype=float) if bins_val is not None else None
        self.trees_ = []
        self.train_loss_ = []
        self.val_loss_ = []
        self.feature_importances_ = np.zeros(d, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best_val = np.inf
        best_iter = 0
        no_improve = 0
        for m in range(self.n_estimators):
            resid = y - pred
            if self.loss == "huber":
                pseudo = np.clip(resid, -self.huber_delta, self.huber_delta)
            else:
                pseudo = resid
            if self.subsample < 1.0:
                k = max(1, int(self.subsample * n))
                sub = rng.choice(n, size=k, replace=False)
                b_sub = bins[sub]
                r_sub = pseudo[sub]
                w_sub = w[sub]
            else:
                b_sub, r_sub, w_sub = bins, pseudo, w
            tree = HistogramRegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                n_bins=self.n_bins,
                l2=self.l2,
                max_features=self.max_features,
                min_impurity_decrease=self.min_impurity_decrease,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit_binned(b_sub, r_sub, w_sub, self.edges_, d)
            self.trees_.append(tree)
            pred += self.learning_rate * tree.predict_binned(bins)
            self.train_loss_.append(float(np.mean(np.abs(resid - self.learning_rate * tree.predict_binned(bins)))))
            if bins_val is not None and y_val is not None:
                pred_val += self.learning_rate * tree.predict_binned(bins_val)
                vloss = float(np.mean(np.abs(np.asarray(y_val, dtype=float) - pred_val)))
                self.val_loss_.append(vloss)
                if vloss < best_val - self.tol:
                    best_val = vloss
                    best_iter = m + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping and no_improve >= self.n_iter_no_change:
                        break
            else:
                best_iter = m + 1
        if self.early_stopping and bins_val is not None and best_iter > 0:
            self.trees_ = self.trees_[:best_iter]
        self.best_iteration_ = len(self.trees_)
        for t in self.trees_:
            self.feature_importances_ += t.feature_importances_
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.edges_ is None:
            raise RuntimeError("GradientBoostingRegressor is not fitted")
        X = np.asarray(X, dtype=float)
        bins = bin_matrix(X, self.edges_, self.n_bins)
        pred = np.full(len(X), self.init_, dtype=float)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict_binned(bins)
        return pred
