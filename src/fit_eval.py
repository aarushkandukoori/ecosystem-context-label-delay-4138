"""Fitting and scoring helpers for a toy illustration on synthetic data.

Standard library only: feature scaling, ridge logistic regression fitted with
damped Newton steps (backtracking line search), rank-based AUC, and recall at
a fixed alert budget.
"""
import math


def fit_scaler(rows):
    """Column means and standard deviations (sd 1 for constant columns)."""
    d = len(rows[0])
    n = float(len(rows))
    means = [sum(r[j] for r in rows) / n for j in range(d)]
    sds = []
    for j in range(d):
        v = sum((r[j] - means[j]) ** 2 for r in rows) / n
        sds.append(math.sqrt(v) if v > 1e-12 else 1.0)
    return means, sds


def apply_scaler(scaler, row):
    """Standardize one row with a fitted scaler."""
    means, sds = scaler
    return [(v - m) / s for v, m, s in zip(row, means, sds)]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _softplus(z):
    """log(1 + exp(z)) without overflow."""
    if z > 0:
        return z + math.log1p(math.exp(-z))
    return math.log1p(math.exp(z))


def _solve(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            raise ValueError("singular system in Newton step (column %d)" % col)
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            fac = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= fac * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = sum(m[i][k] * x[k] for k in range(i + 1, n))
        x[i] = (m[i][n] - acc) / m[i][i]
    return x


def _penalty(w, ridge, ridge0):
    return 0.5 * ridge0 * w[0] * w[0] + 0.5 * ridge * sum(v * v for v in w[1:])


def _objective(w, rows, labels, ridge, ridge0):
    """Penalized negative log-likelihood."""
    tot = 0.0
    for r, y in zip(rows, labels):
        z = sum(a * b for a, b in zip(w, r))
        tot += _softplus(z) - y * z
    return tot + _penalty(w, ridge, ridge0)


def fit_logistic(rows, labels, ridge=1.0, ridge0=1e-6, max_iter=50, tol=1e-6):
    """Ridge logistic regression by damped Newton steps. Column 0 is the
    intercept (only a tiny penalty ridge0, which keeps the Hessian positive
    definite). Each step is halved until the penalized loss decreases
    enough (Armijo rule), so the fit cannot diverge. Returns the weights."""
    d = len(rows[0])
    prior = (sum(labels) + 0.5) / (len(labels) + 1.0)
    w = [math.log(prior / (1.0 - prior))] + [0.0] * (d - 1)
    for _ in range(max_iter):
        grad = [0.0] * d
        hess = [[0.0] * d for _ in range(d)]
        obj = 0.0
        for r, y in zip(rows, labels):
            z = sum(a * b for a, b in zip(w, r))
            obj += _softplus(z) - y * z
            p = _sigmoid(z)
            res = p - y
            cur = p * (1.0 - p)
            for j in range(d):
                rj = r[j]
                grad[j] += res * rj
                hj = hess[j]
                cr = cur * rj
                for k in range(j, d):
                    hj[k] += cr * r[k]
        obj += _penalty(w, ridge, ridge0)
        grad[0] += ridge0 * w[0]
        hess[0][0] += ridge0
        for j in range(1, d):
            grad[j] += ridge * w[j]
            hess[j][j] += ridge
        for j in range(d):
            for k in range(j):
                hess[j][k] = hess[k][j]
        step = _solve(hess, grad)
        slope = sum(g * s for g, s in zip(grad, step))  # Newton decrement^2
        if slope < 1e-12:
            break
        t = 1.0
        while True:
            cand = [a - t * b for a, b in zip(w, step)]
            if _objective(cand, rows, labels, ridge, ridge0) <= obj - 1e-4 * t * slope:
                break
            t *= 0.5
            if t < 1e-10:
                return w  # no further decrease possible at float precision
        w = cand
        if t * max(abs(s) for s in step) < tol:
            break
    return w


def score(w, rows):
    """Linear scores (monotone in predicted fraud probability)."""
    return [sum(a * b for a, b in zip(w, r)) for r in rows]


def auc(scores, labels):
    """Rank AUC (Mann-Whitney) with average ranks for ties."""
    n = len(scores)
    order = sorted(range(n), key=scores.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    npos = sum(labels)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    sum_pos = sum(r for r, y in zip(ranks, labels) if y)
    return (sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def recall_at_budget(scores, labels, frac):
    """Share of fraud caught when the top `frac` of sessions are flagged."""
    n = len(scores)
    k = max(1, int(round(frac * n)))
    top = sorted(range(n), key=scores.__getitem__, reverse=True)[:k]
    total = sum(labels)
    return sum(labels[i] for i in top) / total if total else float("nan")
