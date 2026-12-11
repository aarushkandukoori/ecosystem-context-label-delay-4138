"""Entry point: a toy illustration on synthetic data.

Inspired by Kerdabadi et al., Dual-Scale Relational Graph Transformers for
Ecosystem-Aware Fraud Detection (arXiv:2610.04138).

Question the toy asks: in a session stream where the meaning of device reuse
flips between calm days and attack waves, how much does a backward-looking
ecosystem summary help a simple logistic scorer, and how does that depend on
the summary window and on how late fraud labels arrive?

This is a toy illustration only. It does not reproduce or test the paper.
The core math uses only the Python standard library. matplotlib is used for
the figure when present, with a built-in PNG fallback otherwise.
Run from the repo root:  python3 src/run_demo.py
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import toy_data as td  # noqa: E402
import fit_eval as fe  # noqa: E402
import plotting  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(HERE), "results")
SEEDS = [11, 22, 33]
WINDOWS = [1, 3, 7, 14, 28]
REF_WINDOW = 7          # fixed in advance for the JSON summary (no selection)
TRAIN_DAYS = (36, 83)
TEST_DAYS = (84, 119)
BUDGET = 0.05           # share of test sessions the toy challenges
# (short key, legend name, summary kind, lag in days)
CLIMATES = [
    ("rate_lag1", "Fraud-rate summary, labels after 1 day", "fraud_rate", 1),
    ("rate_lag7", "Fraud-rate summary, labels after 7 days", "fraud_rate", 7),
    ("reuse", "Device-reuse summary, no labels needed", "reuse", 1),
]


def build(sessions, clim, use_graph, days, scaler=None):
    """Design rows for sessions with day in `days` (inclusive).

    No summary: [1, x] or [1, x, g]. With a summary c: [1, x, g, c, g*c].
    The product lets the scorer read device reuse differently by regime.
    """
    raw, ys = [], []
    for s in sessions:
        if days[0] <= s["day"] <= days[1]:
            c = clim[s["day"]] if clim is not None else 0.0
            raw.append((s["x"], s["g"], c))
            ys.append(s["y"])
    if scaler is None:
        scaler = fe.fit_scaler(raw)
    rows = []
    for r in raw:
        zx, zg, zc = fe.apply_scaler(scaler, r)
        if clim is not None:
            rows.append((1.0, zx, zg, zc, zg * zc))
        elif use_graph:
            rows.append((1.0, zx, zg))
        else:
            rows.append((1.0, zx))
    return rows, ys, scaler


def run_variant(sessions, clim, use_graph):
    """Fit on train days, return (AUC, recall at budget, n test, n fraud)."""
    xtr, ytr, sc = build(sessions, clim, use_graph, TRAIN_DAYS)
    xte, yte, _ = build(sessions, clim, use_graph, TEST_DAYS, scaler=sc)
    w = fe.fit_logistic(xtr, ytr)
    s = fe.score(w, xte)
    return fe.auc(s, yte), fe.recall_at_budget(s, yte, BUDGET), len(yte), sum(yte)


def mean_pair(pairs):
    n = float(len(pairs))
    return sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    session_only, local_only = [], []
    sweep = {key: [[] for _ in WINDOWS] for key, _, _, _ in CLIMATES}
    n_test = n_fraud = 0
    for seed in SEEDS:
        sessions = td.generate(seed)
        stats = td.daily_stats(sessions)
        a, r, n, f = run_variant(sessions, None, False)
        session_only.append((a, r))
        n_test += n
        n_fraud += f
        local_only.append(run_variant(sessions, None, True)[:2])
        for key, _, kind, lag in CLIMATES:
            for i, w in enumerate(WINDOWS):
                clim = td.climate_series(stats, kind, w, lag)
                sweep[key][i].append(run_variant(sessions, clim, True)[:2])

    sess, loc = mean_pair(session_only), mean_pair(local_only)
    means = {key: [mean_pair(sweep[key][i]) for i in range(len(WINDOWS))]
             for key, _, _, _ in CLIMATES}
    iw = WINDOWS.index(REF_WINDOW)
    res = {
        "auc_session_only": sess[0],
        "auc_local_only": loc[0],
        "auc_rate_lag1_w7": means["rate_lag1"][iw][0],
        "auc_rate_lag7_w7": means["rate_lag7"][iw][0],
        "auc_reuse_w7": means["reuse"][iw][0],
        "rec5_local_only": loc[1],
        "rec5_rate_lag1_w7": means["rate_lag1"][iw][1],
        "rec5_rate_lag7_w7": means["rate_lag7"][iw][1],
        "rec5_reuse_w7": means["reuse"][iw][1],
        "test_sessions_per_seed": n_test / float(len(SEEDS)),
        "test_fraud_per_seed": n_fraud / float(len(SEEDS)),
        "seeds": len(SEEDS),
    }
    res = {k: round(v, 4) for k, v in res.items()}
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    curves = {name: means[key] for key, name, _, _ in CLIMATES}
    refs = {"No summary (session + device reuse)": loc,
            "Session features only": sess}
    title = "Toy illustration, synthetic data: summary window sweep, mean of %d seeds" % len(SEEDS)
    ylabels = ("Test AUC", "Recall at %d%% alert budget" % int(BUDGET * 100))
    renderer = plotting.make_figure(os.path.join(OUT_DIR, "figure.png"),
                                    WINDOWS, curves, refs, title, ylabels)

    print("Toy illustration on synthetic data (%d seeds, test days %d to %d)"
          % (len(SEEDS), TEST_DAYS[0], TEST_DAYS[1]))
    print("Test sessions per seed: %d, fraud per seed: %.1f"
          % (res["test_sessions_per_seed"], res["test_fraud_per_seed"]))
    print("%-42s AUC %.3f  recall@%d%% %.3f" % ("Session features only", sess[0], BUDGET * 100, sess[1]))
    print("%-42s AUC %.3f  recall@%d%% %.3f" % ("No summary (session + device reuse)", loc[0], BUDGET * 100, loc[1]))
    print("Window sweep, AUC / recall@%d%%:" % (BUDGET * 100))
    for key, name, _, _ in CLIMATES:
        cells = "  ".join("w%-2d %.3f/%.3f" % (w, a, r)
                          for w, (a, r) in zip(WINDOWS, means[key]))
        print("  %-40s %s" % (name, cells))
    print("Figure renderer: %s" % renderer)
    print("Wrote results/results.json and results/figure.png in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
