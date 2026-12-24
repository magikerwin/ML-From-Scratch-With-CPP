"""Pure Python and single-threaded NumPy equivalents for the C++17 benchmark suite."""

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path


def _load_matrix_py(path: Path) -> list[list[float]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return [[float(v) for v in row] for row in csv.reader(f) if row]


def _load_labeled_py(path: Path) -> tuple[list[list[float]], list[float]]:
    X: list[list[float]] = []
    y: list[float] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if not row:
                continue
            X.append([float(v) for v in row[:-1]])
            y.append(float(row[-1]))
    return X, y


def _load_ratings_py(path: Path) -> tuple[int, int, list[tuple[int, int, float]]]:
    ratings: list[tuple[int, int, float]] = []
    num_users = 0
    num_items = 0
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row:
                continue
            u = int(row[0])
            i = int(row[1])
            r = float(row[2])
            num_users = max(num_users, u + 1)
            num_items = max(num_items, i + 1)
            ratings.append((u, i, r))
    return num_users, num_items, ratings


def _run_bench(name: str, metric_name: str, repeats: int, fn) -> dict[str, object]:
    metric = fn()  # 1 warmup run
    timings_ms: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        metric = fn()
        end = time.perf_counter()
        timings_ms.append((end - start) * 1000.0)
    return {
        "benchmark": name,
        "median_ms": statistics.median(timings_ms),
        "min_ms": min(timings_ms),
        "metric_name": metric_name,
        "metric_value": metric,
    }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ---------------------------------------------------------------------------
# Pure Python implementations (zero NumPy)
# ---------------------------------------------------------------------------


def _py_matmul(a: list[list[float]], b: list[list[float]]) -> float:
    n = len(a)
    m = len(b)
    p = len(b[0])
    out = [[0.0] * p for _ in range(n)]
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(m):
            aik = ai[k]
            bk = b[k]
            for j in range(p):
                oi[j] += aik * bk[j]
    return sum(sum(row) for row in out)


def _py_kmeans(pts: list[tuple[float, float]], k: int = 8, max_epochs: int = 25, seed: int = 42) -> float:
    rng = random.Random(seed)
    n = len(pts)
    centroids: list[list[float]] = [list(pts[rng.randrange(n)])]
    for _ in range(1, k):
        dists = []
        for px, py in pts:
            best = min((px - cx) ** 2 + (py - cy) ** 2 for cx, cy in centroids)
            dists.append(best)
        total = sum(dists)
        if total == 0.0:
            next_idx = rng.randrange(n)
        else:
            r = rng.random() * total
            acc = 0.0
            next_idx = n - 1
            for idx, d in enumerate(dists):
                acc += d
                if acc >= r:
                    next_idx = idx
                    break
        centroids.append(list(pts[next_idx]))

    clusters = [-1] * n
    wcss = 0.0
    for _ in range(max_epochs):
        changed = False
        wcss = 0.0
        min_dists = [0.0] * n
        for i, (px, py) in enumerate(pts):
            best_c = 0
            best_d = (px - centroids[0][0]) ** 2 + (py - centroids[0][1]) ** 2
            for c in range(1, k):
                d = (px - centroids[c][0]) ** 2 + (py - centroids[c][1]) ** 2
                if d < best_d:
                    best_d = d
                    best_c = c
            if clusters[i] != best_c:
                clusters[i] = best_c
                changed = True
            min_dists[i] = best_d
            wcss += best_d
        if not changed:
            break

        sx = [0.0] * k
        sy = [0.0] * k
        counts = [0] * k
        for i, (px, py) in enumerate(pts):
            c = clusters[i]
            sx[c] += px
            sy[c] += py
            counts[c] += 1
        for c in range(k):
            if counts[c] == 0:
                far_i = max(range(n), key=min_dists.__getitem__)
                centroids[c][0], centroids[c][1] = pts[far_i]
                min_dists[far_i] = -1.0
            else:
                centroids[c][0] = sx[c] / counts[c]
                centroids[c][1] = sy[c] / counts[c]
    return wcss


def _py_knn(
    X_train: list[list[float]],
    y_train: list[float],
    X_query: list[list[float]],
    y_query: list[float],
    k: int = 5,
) -> float:
    correct = 0
    num_f = len(X_train[0])
    for qx, qy in zip(X_query, y_query):
        dists = []
        for idx, tx in enumerate(X_train):
            d = 0.0
            for j in range(num_f):
                diff = tx[j] - qx[j]
                d += diff * diff
            dists.append((d, y_train[idx]))
        dists.sort(key=lambda pair: pair[0])
        votes: dict[float, int] = {}
        for _, lbl in dists[:k]:
            votes[lbl] = votes.get(lbl, 0) + 1
        best_lbl = min(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if best_lbl == qy:
            correct += 1
    return correct / len(y_query)


def _py_logistic_sgd(X: list[list[float]], y: list[float], lr: float = 0.05, epochs: int = 60, seed: int = 42) -> float:
    n = len(X)
    num_f = len(X[0])
    bias = 0.0
    weights = [0.0] * num_f
    order = list(range(n))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        for idx in order:
            row = X[idx]
            z = bias
            for j in range(num_f):
                z += weights[j] * row[j]
            diff = _sigmoid(z) - y[idx]
            bias -= lr * diff
            step = lr * diff
            for j in range(num_f):
                weights[j] -= step * row[j]

    correct = 0
    for row, label in zip(X, y):
        z = bias
        for j in range(num_f):
            z += weights[j] * row[j]
        pred = 1.0 if _sigmoid(z) >= 0.5 else 0.0
        if pred == label:
            correct += 1
    return correct / n


class _PyTree:
    def __init__(self, max_depth: int, min_size: int, max_features: int, rng: random.Random) -> None:
        self.max_depth = max_depth
        self.min_size = min_size
        self.max_features = max_features
        self.rng = rng
        self.root = None

    def fit(self, X: list[list[float]], y: list[int], num_classes: int) -> None:
        self.num_f = len(X[0])
        self.num_classes = num_classes
        self.root = self._build(X, y, list(range(len(X))), 1)

    def _majority(self, y: list[int], indices: list[int]) -> int:
        counts = [0] * self.num_classes
        for idx in indices:
            counts[y[idx]] += 1
        best_c = 0
        best_v = counts[0]
        for c in range(1, self.num_classes):
            if counts[c] > best_v:
                best_v = counts[c]
                best_c = c
        return best_c

    def _build(self, X: list[list[float]], y: list[int], indices: list[int], depth: int):
        if depth >= self.max_depth or len(indices) <= self.min_size:
            return self._majority(y, indices)
        first_y = y[indices[0]]
        if all(y[idx] == first_y for idx in indices):
            return first_y

        features = list(range(self.num_f))
        if 0 < self.max_features < self.num_f:
            features = self.rng.sample(features, self.max_features)

        total = len(indices)
        total_counts = [0] * self.num_classes
        for idx in indices:
            total_counts[y[idx]] += 1

        best_cost = float("inf")
        best_feat = -1
        best_thr = 0.0

        for f in features:
            sorted_idx = sorted(indices, key=lambda idx: X[idx][f])
            left_counts = [0] * self.num_classes
            right_counts = total_counts[:]
            left_sq = 0.0
            right_sq = sum(c * c for c in right_counts)
            for pos in range(total - 1):
                cls = y[sorted_idx[pos]]
                lc = left_counts[cls]
                rc = right_counts[cls]
                left_sq += 2.0 * lc + 1.0
                right_sq += -2.0 * rc + 1.0
                left_counts[cls] = lc + 1
                right_counts[cls] = rc - 1

                lv = X[sorted_idx[pos]][f]
                rv = X[sorted_idx[pos + 1]][f]
                if lv == rv:
                    continue
                ln = pos + 1
                rn = total - ln
                g_left = 1.0 - left_sq / (ln * ln)
                g_right = 1.0 - right_sq / (rn * rn)
                cost = (ln * g_left + rn * g_right) / total
                if cost < best_cost:
                    best_cost = cost
                    best_feat = f
                    best_thr = 0.5 * (lv + rv)

        if best_feat == -1:
            return self._majority(y, indices)

        left = [idx for idx in indices if X[idx][best_feat] < best_thr]
        right = [idx for idx in indices if X[idx][best_feat] >= best_thr]
        if not left or not right:
            return self._majority(y, indices)
        return (
            best_feat,
            best_thr,
            self._build(X, y, left, depth + 1),
            self._build(X, y, right, depth + 1),
        )

    def predict_one(self, x: list[float]) -> int:
        node = self.root
        while isinstance(node, tuple):
            feat, thr, left, right = node
            node = left if x[feat] < thr else right
        return node


def _py_random_forest(
    X: list[list[float]],
    y: list[float],
    n_estimators: int = 15,
    max_depth: int = 6,
    min_size: int = 2,
    seed: int = 42,
) -> float:
    yi = [int(v) for v in y]
    num_classes = max(yi) + 1
    n = len(X)
    max_features = max(1, int(math.floor(math.sqrt(len(X[0])))))
    rng = random.Random(seed)
    trees: list[_PyTree] = []
    for _ in range(n_estimators):
        boot_idx = [rng.randrange(n) for _ in range(n)]
        bx = [X[i] for i in boot_idx]
        by = [yi[i] for i in boot_idx]
        tree = _PyTree(max_depth, min_size, max_features, random.Random(rng.getrandbits(32)))
        tree.fit(bx, by, num_classes)
        trees.append(tree)

    correct = 0
    for row, lbl in zip(X, yi):
        votes = [0] * num_classes
        for tree in trees:
            votes[tree.predict_one(row)] += 1
        pred = max(range(num_classes), key=lambda c: (votes[c], -c))
        if pred == lbl:
            correct += 1
    return correct / n


def _py_mlp_adam(
    X: list[list[float]],
    y: list[float],
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 0.01,
    seed: int = 42,
) -> float:
    sizes = [8, 32, 16, 3]
    rng = random.Random(seed)
    num_layers = len(sizes) - 1
    W: list[list[list[float]]] = []
    b: list[list[float]] = []
    mW: list[list[list[float]]] = []
    vW: list[list[list[float]]] = []
    mb: list[list[float]] = []
    vb: list[list[float]] = []
    for l in range(num_layers):
        fin, fout = sizes[l], sizes[l + 1]
        if l < num_layers - 1:
            std = math.sqrt(2.0 / fin)
            wl = [[rng.gauss(0.0, std) for _ in range(fout)] for _ in range(fin)]
        else:
            lim = math.sqrt(6.0 / (fin + fout))
            wl = [[rng.uniform(-lim, lim) for _ in range(fout)] for _ in range(fin)]
        W.append(wl)
        b.append([0.0] * fout)
        mW.append([[0.0] * fout for _ in range(fin)])
        vW.append([[0.0] * fout for _ in range(fin)])
        mb.append([0.0] * fout)
        vb.append([0.0] * fout)

    yi = [int(v) for v in y]
    n = len(X)
    order = list(range(n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            inv_bs = 1.0 / (end - start)
            gW = [[[0.0] * sizes[l + 1] for _ in range(sizes[l])] for l in range(num_layers)]
            gb = [[0.0] * sizes[l + 1] for l in range(num_layers)]

            for p in range(start, end):
                idx = order[p]
                acts = [X[idx]]
                for l in range(num_layers):
                    prev = acts[l]
                    wl = W[l]
                    bl = b[l]
                    fin, fout = sizes[l], sizes[l + 1]
                    z = bl[:]
                    for i in range(fin):
                        pi = prev[i]
                        wi = wl[i]
                        for j in range(fout):
                            z[j] += pi * wi[j]
                    if l < num_layers - 1:
                        acts.append([v if v > 0.0 else 0.0 for v in z])
                    else:
                        mz = max(z)
                        exps = [math.exp(v - mz) for v in z]
                        se = sum(exps)
                        acts.append([v / se for v in exps])

                deltas: list[list[float]] = [[] for _ in range(num_layers)]
                out = acts[num_layers]
                d_last = out[:]
                d_last[yi[idx]] -= 1.0
                deltas[num_layers - 1] = d_last

                for l in range(num_layers - 1, 0, -1):
                    cur_size = sizes[l]
                    next_size = sizes[l + 1]
                    wl = W[l]
                    nd = deltas[l]
                    ca = acts[l]
                    d_prev = [0.0] * cur_size
                    for i in range(cur_size):
                        if ca[i] > 0.0:
                            wi = wl[i]
                            s = 0.0
                            for j in range(next_size):
                                s += wi[j] * nd[j]
                            d_prev[i] = s
                    deltas[l - 1] = d_prev

                for l in range(num_layers):
                    fin, fout = sizes[l], sizes[l + 1]
                    prev = acts[l]
                    dl = deltas[l]
                    gbl = gb[l]
                    gwl = gW[l]
                    for j in range(fout):
                        gbl[j] += dl[j]
                    for i in range(fin):
                        pi = prev[i]
                        gwi = gwl[i]
                        for j in range(fout):
                            gwi[j] += pi * dl[j]

            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for l in range(num_layers):
                fin, fout = sizes[l], sizes[l + 1]
                wl, mwl, vwl, gwl = W[l], mW[l], vW[l], gW[l]
                for i in range(fin):
                    wi, mwi, vwi, gwi = wl[i], mwl[i], vwl[i], gwl[i]
                    for j in range(fout):
                        g = gwi[j] * inv_bs
                        m = beta1 * mwi[j] + (1.0 - beta1) * g
                        v = beta2 * vwi[j] + (1.0 - beta2) * g * g
                        mwi[j] = m
                        vwi[j] = v
                        wi[j] -= lr * (m / bc1) / (math.sqrt(v / bc2) + eps)
                bl, mbl, vbl, gbl = b[l], mb[l], vb[l], gb[l]
                for j in range(fout):
                    g = gbl[j] * inv_bs
                    m = beta1 * mbl[j] + (1.0 - beta1) * g
                    v = beta2 * vbl[j] + (1.0 - beta2) * g * g
                    mbl[j] = m
                    vbl[j] = v
                    bl[j] -= lr * (m / bc1) / (math.sqrt(v / bc2) + eps)

    correct = 0
    for idx in range(n):
        cur = X[idx]
        for l in range(num_layers):
            wl, bl = W[l], b[l]
            fin, fout = sizes[l], sizes[l + 1]
            z = bl[:]
            for i in range(fin):
                pi = cur[i]
                wi = wl[i]
                for j in range(fout):
                    z[j] += pi * wi[j]
            if l < num_layers - 1:
                cur = [v if v > 0.0 else 0.0 for v in z]
            else:
                cur = z
        pred = max(range(3), key=cur.__getitem__)
        if pred == yi[idx]:
            correct += 1
    return correct / n


def _py_mf(
    num_users: int,
    num_items: int,
    ratings: list[tuple[int, int, float]],
    k: int = 16,
    lr: float = 0.015,
    reg: float = 0.02,
    epochs: int = 60,
    seed: int = 42,
) -> float:
    mu = sum(r for _, _, r in ratings) / len(ratings)
    bu = [0.0] * num_users
    bi = [0.0] * num_items
    rng = random.Random(seed)
    P = [[rng.gauss(0.0, 0.1) for _ in range(k)] for _ in range(num_users)]
    Q = [[rng.gauss(0.0, 0.1) for _ in range(k)] for _ in range(num_items)]
    order = list(range(len(ratings)))
    for _ in range(epochs):
        rng.shuffle(order)
        for idx in order:
            u, it, r = ratings[idx]
            pu = P[u]
            qi = Q[it]
            dot = 0.0
            for f in range(k):
                dot += pu[f] * qi[f]
            err = r - (mu + bu[u] + bi[it] + dot)
            bu[u] += lr * (err - reg * bu[u])
            bi[it] += lr * (err - reg * bi[it])
            for f in range(k):
                puf = pu[f]
                qif = qi[f]
                pu[f] = puf + lr * (err * qif - reg * puf)
                qi[f] = qif + lr * (err * puf - reg * qif)

    sq = 0.0
    for u, it, r in ratings:
        pu = P[u]
        qi = Q[it]
        dot = 0.0
        for f in range(k):
            dot += pu[f] * qi[f]
        err = r - (mu + bu[u] + bi[it] + dot)
        sq += err * err
    return math.sqrt(sq / len(ratings))


# ---------------------------------------------------------------------------
# NumPy implementations (vectorized where applicable, single-threaded BLAS)
# ---------------------------------------------------------------------------


def _np_benchmarks(data_dir: Path, repeats: int) -> list[dict[str, object]]:
    import numpy as np

    mat_a = np.array(_load_matrix_py(data_dir / "matmul_a.csv"), dtype=np.float64)
    mat_b = np.array(_load_matrix_py(data_dir / "matmul_b.csv"), dtype=np.float64)

    with (data_dir / "kmeans_points.csv").open("r", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        km_pts = np.array([[float(row[0]), float(row[1])] for row in r if row], dtype=np.float64)

    knn_tr_x_py, knn_tr_y_py = _load_labeled_py(data_dir / "knn_train.csv")
    knn_q_x_py, knn_q_y_py = _load_labeled_py(data_dir / "knn_query.csv")
    knn_tr_x = np.array(knn_tr_x_py, dtype=np.float64)
    knn_tr_y = np.array(knn_tr_y_py, dtype=np.int64)
    knn_q_x = np.array(knn_q_x_py, dtype=np.float64)
    knn_q_y = np.array(knn_q_y_py, dtype=np.int64)

    log_x_py, log_y_py = _load_labeled_py(data_dir / "logistic_data.csv")
    log_x = np.array(log_x_py, dtype=np.float64)
    log_y = np.array(log_y_py, dtype=np.float64)

    rf_x_py, rf_y_py = _load_labeled_py(data_dir / "rf_data.csv")
    rf_x = np.array(rf_x_py, dtype=np.float64)
    rf_y = np.array(rf_y_py, dtype=np.int64)

    mlp_x_py, mlp_y_py = _load_labeled_py(data_dir / "mlp_data.csv")
    mlp_x = np.array(mlp_x_py, dtype=np.float64)
    mlp_y = np.array(mlp_y_py, dtype=np.int64)
    mlp_y_oh = np.eye(3, dtype=np.float64)[mlp_y]

    num_users, num_items, mf_ratings_py = _load_ratings_py(data_dir / "mf_ratings.csv")
    mf_u = np.array([u for u, _, _ in mf_ratings_py], dtype=np.int64)
    mf_i = np.array([i for _, i, _ in mf_ratings_py], dtype=np.int64)
    mf_r = np.array([r for _, _, r in mf_ratings_py], dtype=np.float64)

    def np_matmul() -> float:
        return float((mat_a @ mat_b).sum())

    def np_kmeans() -> float:
        rng = np.random.default_rng(42)
        n = km_pts.shape[0]
        k = 8
        centroids = np.empty((k, 2), dtype=np.float64)
        centroids[0] = km_pts[int(rng.integers(n))]
        min_d2 = np.sum((km_pts - centroids[0]) ** 2, axis=1)
        for c in range(1, k):
            total = float(min_d2.sum())
            if total == 0.0:
                idx = int(rng.integers(n))
            else:
                idx = int(rng.choice(n, p=min_d2 / total))
            centroids[c] = km_pts[idx]
            d2 = np.sum((km_pts - centroids[c]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)

        labels = np.full(n, -1, dtype=np.int64)
        wcss = 0.0
        for _ in range(25):
            diff = km_pts[:, None, :] - centroids[None, :, :]
            d2_mat = np.sum(diff * diff, axis=2)
            new_labels = np.argmin(d2_mat, axis=1)
            row_mins = d2_mat[np.arange(n), new_labels]
            wcss = float(row_mins.sum())
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            counts = np.bincount(labels, minlength=k)
            for c in range(k):
                if counts[c] == 0:
                    far = int(np.argmax(row_mins))
                    centroids[c] = km_pts[far]
                    row_mins[far] = -1.0
                else:
                    centroids[c] = km_pts[labels == c].mean(axis=0)
        return wcss

    def np_knn() -> float:
        k = 5
        tr_sq = np.sum(knn_tr_x * knn_tr_x, axis=1)[None, :]
        q_sq = np.sum(knn_q_x * knn_q_x, axis=1)[:, None]
        dists = q_sq + tr_sq - 2.0 * (knn_q_x @ knn_tr_x.T)
        nn_idx = np.argpartition(dists, k, axis=1)[:, :k]
        nn_labels = knn_tr_y[nn_idx]
        num_classes = int(knn_tr_y.max()) + 1
        votes = np.zeros((knn_q_x.shape[0], num_classes), dtype=np.int64)
        for c in range(num_classes):
            votes[:, c] = np.sum(nn_labels == c, axis=1)
        preds = np.argmax(votes, axis=1)
        return float(np.mean(preds == knn_q_y))

    def np_logistic() -> float:
        rng = np.random.default_rng(42)
        n, num_f = log_x.shape
        w = np.zeros(num_f, dtype=np.float64)
        b = 0.0
        lr = 0.05
        order = np.arange(n)
        for _ in range(60):
            rng.shuffle(order)
            for idx in order:
                xi = log_x[idx]
                z = float(np.dot(w, xi) + b)
                p = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
                diff = p - float(log_y[idx])
                b -= lr * diff
                w -= (lr * diff) * xi
        z_all = log_x @ w + b
        p_all = np.where(z_all >= 0.0, 1.0 / (1.0 + np.exp(-z_all)), np.exp(z_all) / (1.0 + np.exp(z_all)))
        preds = (p_all >= 0.5).astype(np.float64)
        return float(np.mean(preds == log_y))

    def np_rf() -> float:
        n, num_f = rf_x.shape
        num_classes = int(rf_y.max()) + 1
        y_oh = np.eye(num_classes, dtype=np.float64)[rf_y]
        max_features = max(1, int(math.floor(math.sqrt(num_f))))
        rng = np.random.default_rng(42)

        def build(bx, by, by_oh, depth: int):
            if depth >= 6 or by.shape[0] <= 2 or np.all(by == by[0]):
                return int(np.argmax(np.bincount(by, minlength=num_classes)))
            feats = rng.choice(num_f, size=max_features, replace=False)
            total = by.shape[0]
            total_counts = by_oh.sum(axis=0)
            best_cost = float("inf")
            best_f = -1
            best_thr = 0.0

            for f in feats:
                col = bx[:, f]
                order = np.argsort(col, kind="mergesort")
                s_col = col[order]
                diff_mask = s_col[:-1] != s_col[1:]
                if not np.any(diff_mask):
                    continue
                left_c = np.cumsum(by_oh[order], axis=0)[:-1]
                right_c = total_counts - left_c
                ln = np.arange(1, total, dtype=np.float64)[:, None]
                rn = total - ln
                g_left = 1.0 - np.sum((left_c / ln) ** 2, axis=1)
                g_right = 1.0 - np.sum((right_c / rn) ** 2, axis=1)
                costs = (ln[:, 0] * g_left + rn[:, 0] * g_right) / total
                costs = np.where(diff_mask, costs, np.inf)
                pos = int(np.argmin(costs))
                if costs[pos] < best_cost:
                    best_cost = float(costs[pos])
                    best_f = int(f)
                    best_thr = 0.5 * float(s_col[pos] + s_col[pos + 1])

            if best_f == -1:
                return int(np.argmax(np.bincount(by, minlength=num_classes)))
            mask = bx[:, best_f] < best_thr
            if not np.any(mask) or np.all(mask):
                return int(np.argmax(np.bincount(by, minlength=num_classes)))
            return (
                best_f,
                best_thr,
                build(bx[mask], by[mask], by_oh[mask], depth + 1),
                build(bx[~mask], by[~mask], by_oh[~mask], depth + 1),
            )

        def pred_tree(node, x_mat: np.ndarray) -> np.ndarray:
            if not isinstance(node, tuple):
                return np.full(x_mat.shape[0], node, dtype=np.int64)
            f, thr, left, right = node
            mask = x_mat[:, f] < thr
            out = np.empty(x_mat.shape[0], dtype=np.int64)
            if np.any(mask):
                out[mask] = pred_tree(left, x_mat[mask])
            if np.any(~mask):
                out[~mask] = pred_tree(right, x_mat[~mask])
            return out

        votes = np.zeros((n, num_classes), dtype=np.int64)
        idx_all = np.arange(n)
        for _ in range(15):
            boot = rng.integers(0, n, size=n)
            tree = build(rf_x[boot], rf_y[boot], y_oh[boot], 1)
            preds = pred_tree(tree, rf_x)
            votes[idx_all, preds] += 1
        return float(np.mean(np.argmax(votes, axis=1) == rf_y))

    def np_mlp() -> float:
        rng = np.random.default_rng(42)
        sizes = [8, 32, 16, 3]
        W = []
        b = []
        mW, vW, mb, vb = [], [], [], []
        for l in range(len(sizes) - 1):
            fin, fout = sizes[l], sizes[l + 1]
            if l < len(sizes) - 2:
                wl = rng.normal(0.0, math.sqrt(2.0 / fin), size=(fin, fout))
            else:
                lim = math.sqrt(6.0 / (fin + fout))
                wl = rng.uniform(-lim, lim, size=(fin, fout))
            W.append(wl)
            b.append(np.zeros(fout, dtype=np.float64))
            mW.append(np.zeros_like(wl))
            vW.append(np.zeros_like(wl))
            mb.append(np.zeros(fout, dtype=np.float64))
            vb.append(np.zeros(fout, dtype=np.float64))

        n = mlp_x.shape[0]
        order = np.arange(n)
        lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
        step = 0
        for _ in range(40):
            rng.shuffle(order)
            for start in range(0, n, 16):
                idx = order[start : start + 16]
                bs = float(idx.size)
                acts = [mlp_x[idx]]
                for l in range(len(W)):
                    z = acts[l] @ W[l] + b[l]
                    if l < len(W) - 1:
                        acts.append(np.maximum(z, 0.0))
                    else:
                        z = z - np.max(z, axis=1, keepdims=True)
                        ez = np.exp(z)
                        acts.append(ez / np.sum(ez, axis=1, keepdims=True))

                delta = (acts[-1] - mlp_y_oh[idx]) / bs
                step += 1
                bc1 = 1.0 - b1**step
                bc2 = 1.0 - b2**step
                for l in range(len(W) - 1, -1, -1):
                    gw = acts[l].T @ delta
                    gb = delta.sum(axis=0)
                    if l > 0:
                        delta = (delta @ W[l].T) * (acts[l] > 0.0)
                    mW[l] = b1 * mW[l] + (1.0 - b1) * gw
                    vW[l] = b2 * vW[l] + (1.0 - b2) * (gw * gw)
                    W[l] -= lr * (mW[l] / bc1) / (np.sqrt(vW[l] / bc2) + eps)
                    mb[l] = b1 * mb[l] + (1.0 - b1) * gb
                    vb[l] = b2 * vb[l] + (1.0 - b2) * (gb * gb)
                    b[l] -= lr * (mb[l] / bc1) / (np.sqrt(vb[l] / bc2) + eps)

        cur = mlp_x
        for l in range(len(W)):
            z = cur @ W[l] + b[l]
            cur = np.maximum(z, 0.0) if l < len(W) - 1 else z
        return float(np.mean(np.argmax(cur, axis=1) == mlp_y))

    def np_mf() -> float:
        rng = np.random.default_rng(42)
        k = 16
        lr, reg = 0.015, 0.02
        mu = float(mf_r.mean())
        bu = np.zeros(num_users, dtype=np.float64)
        bi = np.zeros(num_items, dtype=np.float64)
        P = rng.normal(0.0, 0.1, size=(num_users, k))
        Q = rng.normal(0.0, 0.1, size=(num_items, k))
        order = np.arange(mf_r.size)
        for _ in range(60):
            rng.shuffle(order)
            for idx in order:
                u = int(mf_u[idx])
                it = int(mf_i[idx])
                pu = P[u]
                qi = Q[it]
                err = float(mf_r[idx]) - (mu + float(bu[u]) + float(bi[it]) + float(np.dot(pu, qi)))
                bu[u] += lr * (err - reg * bu[u])
                bi[it] += lr * (err - reg * bi[it])
                p_old = pu.copy()
                P[u] = p_old + lr * (err * qi - reg * p_old)
                Q[it] = qi + lr * (err * p_old - reg * qi)
        preds = mu + bu[mf_u] + bi[mf_i] + np.sum(P[mf_u] * Q[mf_i], axis=1)
        return float(np.sqrt(np.mean((mf_r - preds) ** 2)))

    return [
        _run_bench("matmul", "checksum", repeats, np_matmul),
        _run_bench("kmeans", "wcss", repeats, np_kmeans),
        _run_bench("knn", "accuracy", repeats, np_knn),
        _run_bench("logistic_sgd", "accuracy", repeats, np_logistic),
        _run_bench("random_forest", "accuracy", repeats, np_rf),
        _run_bench("mlp_adam", "accuracy", repeats, np_mlp),
        _run_bench("matrix_factorization", "rmse", repeats, np_mf),
    ]


def _py_benchmarks(data_dir: Path, repeats: int) -> list[dict[str, object]]:
    mat_a = _load_matrix_py(data_dir / "matmul_a.csv")
    mat_b = _load_matrix_py(data_dir / "matmul_b.csv")

    with (data_dir / "kmeans_points.csv").open("r", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        km_pts = [(float(row[0]), float(row[1])) for row in r if row]

    knn_tr_x, knn_tr_y = _load_labeled_py(data_dir / "knn_train.csv")
    knn_q_x, knn_q_y = _load_labeled_py(data_dir / "knn_query.csv")
    log_x, log_y = _load_labeled_py(data_dir / "logistic_data.csv")
    rf_x, rf_y = _load_labeled_py(data_dir / "rf_data.csv")
    mlp_x, mlp_y = _load_labeled_py(data_dir / "mlp_data.csv")
    num_users, num_items, mf_ratings = _load_ratings_py(data_dir / "mf_ratings.csv")

    return [
        _run_bench("matmul", "checksum", repeats, lambda: _py_matmul(mat_a, mat_b)),
        _run_bench("kmeans", "wcss", repeats, lambda: _py_kmeans(km_pts)),
        _run_bench("knn", "accuracy", repeats, lambda: _py_knn(knn_tr_x, knn_tr_y, knn_q_x, knn_q_y)),
        _run_bench("logistic_sgd", "accuracy", repeats, lambda: _py_logistic_sgd(log_x, log_y)),
        _run_bench("random_forest", "accuracy", repeats, lambda: _py_random_forest(rf_x, rf_y)),
        _run_bench("mlp_adam", "accuracy", repeats, lambda: _py_mlp_adam(mlp_x, mlp_y)),
        _run_bench("matrix_factorization", "rmse", repeats, lambda: _py_mf(num_users, num_items, mf_ratings)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure Python or NumPy ML benchmarks.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--backend", choices=["python", "numpy"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.repeats <= 0:
        raise ValueError("--repeats must be greater than zero")

    results = (
        _np_benchmarks(args.data_dir, args.repeats)
        if args.backend == "numpy"
        else _py_benchmarks(args.data_dir, args.repeats)
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["benchmark", "backend", "median_ms", "min_ms", "metric_name", "metric_value"])
        for row in results:
            writer.writerow(
                [
                    row["benchmark"],
                    args.backend,
                    f"{row['median_ms']:.10g}",
                    f"{row['min_ms']:.10g}",
                    row["metric_name"],
                    f"{row['metric_value']:.10g}",
                ]
            )
    print(f"Wrote {args.backend} benchmark results to {args.out}")


if __name__ == "__main__":
    main()
