#!/usr/bin/env python3
"""
DS 4420 final project -- Method B: MLP written from scratch in NumPy
Hannah Wimpy & Bowen Zhang

predicts P(team 1 win), P(draw), P(team 2 win) for men's international matches,
trains on 1990-2021, tunes on 2022 to June 10 2026, tests on the 104 matches of the
2026 World Cup.

data
    results.csv     martj42/international_results (CC0)
    worldcup.json   openfootball/worldcup.json, 2026 (public domain)

no modeling packages (no sklearn / statsmodels / torch). numpy does the math,
pandas loads the csv, matplotlib makes the plots.

run
    python wc_mlp.py                       # pulls both files from github
    python wc_mlp.py --results results.csv --worldcup worldcup.json
    python wc_mlp.py --quick               # 1 config, 2 seeds, just to see it runs

every number the report needs ends up in outputs/fill_in.txt (keyed R1, R2, ...)
and Table 1 is in outputs/table1.csv.
"""
import argparse
import json
import os
import urllib.request
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
WORLDCUP_URL = "https://raw.githubusercontent.com/openfootball/worldcup.json/master/2026/worldcup.json"

TRAIN_START = pd.Timestamp("1990-01-01")   # elo still runs from 1872, so ratings are warm by 1990
VAL_START = pd.Timestamp("2022-01-01")
TEST_START = pd.Timestamp("2026-06-11")
TEST_END = pd.Timestamp("2026-07-19")
CLASSES = ["Home/Team 1 win", "Draw", "Away/Team 2 win"]  # order matters, RPS is ordinal
FORM_WINDOW = 10

# ----------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------
CONTINENTAL = {
    "UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup",
    "Gold Cup", "CONCACAF Championship", "Oceania Nations Cup", "Confederations Cup",
}
CATEGORIES = ["world_cup", "continental", "qualifier", "nations_league", "friendly", "other"]


def tournament_category(name):
    """match type + elo K, same tiers as eloratings.net (60/50/40/30/20)"""
    if name == "FIFA World Cup":
        return "world_cup", 60
    if "qualification" in name:
        return "qualifier", 40
    if name == "Friendly":
        return "friendly", 20
    if name in CONTINENTAL:
        return "continental", 50
    if "Nations League" in name:
        return "nations_league", 40
    return "other", 30


def elo_expect(dr):
    """win expectancy for the side with rating edge dr (home bonus already added)"""
    return 1.0 / (10 ** (-dr / 400.0) + 1.0)


def goal_mult(gd):
    """G: 1 for a draw or 1-goal win, 1.5 for 2 goals, (11+N)/8 for N >= 3"""
    return 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8.0)


def elo_update(rh, ra, hs, as_, neutral, k):
    """one match -> new (home, away) ratings. zero-sum: away loses exactly what home gains"""
    we = elo_expect(rh - ra + (0.0 if neutral else 100.0))
    w = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
    delta = k * goal_mult(abs(hs - as_)) * (w - we)
    return rh + delta, ra - delta


def load_results(src):
    df = pd.read_csv(src)
    df = df.dropna(subset=["home_score", "away_score"]).copy()  # future fixtures are in the file with no score
    df["date"] = pd.to_datetime(df["date"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")
    return df.sort_values("date", kind="mergesort").reset_index(drop=True)


# openfootball -> martj42 names. guesses -- the cross-check prints anything that still doesn't match
NAME_MAP = {
    "USA": "United States", "Korea Republic": "South Korea", "Côte d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic", "Türkiye": "Turkey", "Congo DR": "DR Congo",
    "Cabo Verde": "Cape Verde", "IR Iran": "Iran", "Bosnia & Herzegovina": "Bosnia and Herzegovina",
}


def team_name(name):
    """openfootball name -> martj42 name ("&" -> "and" catches the ones the map misses)"""
    return NAME_MAP.get(name, name.replace(" & ", " and "))


def load_openfootball(src):
    if src.startswith("http"):
        with urllib.request.urlopen(src, timeout=30) as f:
            data = json.load(f)
    else:
        with open(src, encoding="utf-8") as f:
            data = json.load(f)
    rows = []
    for m in data["matches"]:
        sc = m.get("score") or {}
        final = sc.get("et") or sc.get("ft")  # openfootball splits ft/et, martj42 stores the after-ET score
        if not final:
            continue
        rows.append(dict(
            date=pd.to_datetime(m["date"]),
            team1=team_name(m["team1"]),
            team2=team_name(m["team2"]),
            score1=int(final[0]), score2=int(final[1]),
            stage="group" if "group" in m else "knockout",
            round=m.get("round", ""),
            penalties=sc.get("p"),
        ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. Feature engineering (single chronological pass, pre-match information only)
# ----------------------------------------------------------------------------
FEATURES = (
    ["elo_diff", "elo_mean", "is_home"]
    + [f"{s}_{f}" for s in ("home", "away") for f in ("gf", "ga", "ppg", "elo_trend", "rest", "exp")]
    + [f"cat_{c}" for c in CATEGORIES]
)
SWAP_PAIRS = [(f"home_{f}", f"away_{f}") for f in ("gf", "ga", "ppg", "elo_trend", "rest", "exp")]


def build_features(df, window=FORM_WINDOW):
    elo = defaultdict(lambda: 1500.0)
    form = defaultdict(lambda: deque(maxlen=window))       # (goals for, goals against, points)
    elo_hist = defaultdict(lambda: deque(maxlen=window))   # past pre-match ratings
    last_date = {}
    feats, labels = [], []

    for r in df.itertuples(index=False):
        h, a, hs, as_ = r.home_team, r.away_team, r.home_score, r.away_score
        cat, k = tournament_category(r.tournament)
        eh, ea = elo[h], elo[a]
        row = {"elo_diff": (eh - ea) / 100.0, "elo_mean": ((eh + ea) / 2 - 1500) / 100.0,
               "is_home": 0.0 if r.neutral else 1.0}
        for side, t in (("home", h), ("away", a)):
            f = form[t]
            if f:
                gf, ga, pts = np.mean(np.asarray(f, dtype=float), axis=0)
            else:
                gf, ga, pts = 1.4, 1.4, 1.35  # brand-new team, no history yet -> roughly average values
            row[f"{side}_gf"], row[f"{side}_ga"], row[f"{side}_ppg"] = gf, ga, pts
            row[f"{side}_elo_trend"] = (elo[t] - elo_hist[t][0]) / 100.0 if elo_hist[t] else 0.0
            days = (r.date - last_date[t]).days if t in last_date else 365
            row[f"{side}_rest"] = np.log1p(min(days, 365))
            row[f"{side}_exp"] = len(f) / window
        for c in CATEGORIES:
            row[f"cat_{c}"] = 1.0 if c == cat else 0.0
        feats.append(row)
        labels.append(0 if hs > as_ else (1 if hs == as_ else 2))

        # elo update AFTER the features are saved, otherwise the result leaks into its own features
        elo_hist[h].append(eh)
        elo_hist[a].append(ea)
        elo[h], elo[a] = elo_update(eh, ea, hs, as_, r.neutral, k)
        form[h].append((hs, as_, 3 if hs > as_ else (1 if hs == as_ else 0)))
        form[a].append((as_, hs, 3 if as_ > hs else (1 if hs == as_ else 0)))
        last_date[h] = last_date[a] = r.date

    X = pd.DataFrame(feats, columns=FEATURES)
    return X, np.asarray(labels), dict(elo)


def mirror(X, y=None):
    """swap the two teams. at a neutral venue "home" just means listed first"""
    Xm = X.copy()
    Xm["elo_diff"] = -X["elo_diff"].values
    for a, b in SWAP_PAIRS:
        Xm[a], Xm[b] = X[b].values, X[a].values
    return (Xm, None) if y is None else (Xm, 2 - y)


def augment(X, y, neutral):
    Xm, ym = mirror(X[neutral], y[neutral])
    return pd.concat([X, Xm], ignore_index=True), np.concatenate([y, ym])


class Standardizer:
    def fit(self, X):
        self.mu = X.values.mean(axis=0)
        self.sd = X.values.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, X):
        return (X.values - self.mu) / self.sd


# ----------------------------------------------------------------------------
# 3. MLP, backpropagation and Adam, from scratch
# ----------------------------------------------------------------------------
class MLP:
    def __init__(self, sizes, l2=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1]))
                  for i in range(len(sizes) - 1)]  # He init (relu)
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
        self.l2 = l2

    def forward(self, X):
        acts, pre, h = [X], [], X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            pre.append(z)
            if i < len(self.W) - 1:
                h = np.maximum(z, 0.0)                       # ReLU
            else:
                z = z - z.max(axis=1, keepdims=True)         # subtract max so exp can't overflow
                e = np.exp(z)
                h = e / e.sum(axis=1, keepdims=True)
            acts.append(h)
        return acts, pre

    def predict_proba(self, X):
        return self.forward(X)[0][-1]

    def loss(self, X, y, reg=True):
        p = self.predict_proba(X)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)))
        return nll + (0.5 * self.l2 * sum((W ** 2).sum() for W in self.W) if reg else 0.0)

    def gradients(self, X, y):
        acts, pre = self.forward(X)
        n = X.shape[0]
        delta = acts[-1].copy()
        delta[np.arange(n), y] -= 1.0       # softmax + log cancel: dJ/dz = p - onehot
        delta /= n
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (pre[i - 1] > 0)
        return gW, gb

    def get_params(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def set_params(self, params):
        self.W, self.b = [w.copy() for w in params[0]], [b.copy() for b in params[1]]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mhat = m / (1 - self.b1 ** self.t)
            vhat = v / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def train(model, X, y, Xv=None, yv=None, lr=1e-3, epochs=200, batch=256, patience=15, seed=0):
    """mini-batch adam. early-stops on val log loss if (Xv, yv) given"""
    rng = np.random.default_rng(seed)
    opt = Adam(model.W + model.b, lr)
    hist = {"train": [], "val": []}
    best, best_ep, best_params, wait = np.inf, epochs, None, 0
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            bi = idx[s:s + batch]
            gW, gb = model.gradients(X[bi], y[bi])
            opt.step(model.W + model.b, gW + gb)
        hist["train"].append(model.loss(X, y, reg=False))
        if Xv is not None:
            v = model.loss(Xv, yv, reg=False)
            hist["val"].append(v)
            if v < best - 1e-5:
                best, best_ep, best_params, wait = v, ep, model.get_params(), 0
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_params is not None:
        model.set_params(best_params)
    return hist, best_ep


def gradient_check(seed=0, eps=1e-5):
    """worst relative error, backprop vs central finite differences"""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(20, 6)), rng.integers(0, 3, 20)
    m = MLP([6, 5, 4, 3], l2=1e-3, seed=seed)
    # first try gave 0.47 (!). a sample had every layer-1 unit dead, so its layer-2
    # pre-activation was exactly 0 = right on the relu kink. random biases fix it
    m.b = [rng.normal(0, 0.5, b.shape) for b in m.b]
    gW, gb = m.gradients(X, y)
    worst = 0.0
    for P, G in zip(m.W + m.b, gW + gb):
        for ix in np.ndindex(P.shape):
            old = P[ix]
            P[ix] = old + eps
            lp = m.loss(X, y)
            P[ix] = old - eps
            lm = m.loss(X, y)
            P[ix] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - G[ix]) / max(1e-8, abs(num) + abs(G[ix])))
    return worst


# ----------------------------------------------------------------------------
# 4. Evaluation
# ----------------------------------------------------------------------------
def score(p, y):
    n = len(y)
    onehot = np.eye(3)[y]
    cum = np.cumsum(p, axis=1) - np.cumsum(onehot, axis=1)
    return {
        "n": n,
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "log_loss": float(-np.mean(np.log(np.clip(p[np.arange(n), y], 1e-12, None)))),
        "brier": float(np.mean(((p - onehot) ** 2).sum(axis=1))),
        "rps": float(np.mean((cum[:, :2] ** 2).sum(axis=1) / 2.0)),  # ranked probability score, r=3
    }


def ece(p, y, bins=10):
    """top-label expected calibration error: bin by max prob, |accuracy - confidence|"""
    conf, correct = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def predict_symmetric(model, std, X, neutral, cols):
    """neutral venue -> average f(x) and the flipped f(swapped x), so listing order can't matter"""
    p = model.predict_proba(std.transform(X[cols]))
    if neutral.any():
        Xm, _ = mirror(X[neutral])
        pm = model.predict_proba(std.transform(Xm[cols]))[:, ::-1]
        p = p.copy()
        p[neutral] = 0.5 * (p[neutral] + pm)
    return p


def base_rate(y_train, neutral_train, neutral_eval):
    """class frequencies, split by home vs neutral (neutral made symmetric)"""
    out = np.zeros((len(neutral_eval), 3))
    for flag in (False, True):
        f = np.bincount(y_train[neutral_train == flag], minlength=3) / max(1, (neutral_train == flag).sum())
        if flag:
            f = np.array([(f[0] + f[2]) / 2, f[1], (f[0] + f[2]) / 2])
        out[neutral_eval == flag] = f
    return out


def permutation_importance(model, std, X, y, neutral, cols, seed=0, repeats=5):
    rng = np.random.default_rng(seed)
    base = score(predict_symmetric(model, std, X, neutral, cols), y)["log_loss"]
    groups = {"Elo difference": ["elo_diff"], "Elo level": ["elo_mean"], "Venue (home)": ["is_home"],
              "Recent form (GF/GA/PPG)": [c for c in cols if c.endswith(("_gf", "_ga", "_ppg"))],
              "Elo trend": [c for c in cols if c.endswith("_elo_trend")],
              "Rest days": [c for c in cols if c.endswith("_rest")],
              "Experience": [c for c in cols if c.endswith("_exp")],
              "Match type": [c for c in cols if c.startswith("cat_")]}
    out = {}
    for name, g in groups.items():
        g = [c for c in g if c in cols]
        if not g:
            continue
        deltas = []
        for _ in range(repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[g] = X[g].values[perm]
            deltas.append(score(predict_symmetric(model, std, Xp, neutral, cols), y)["log_loss"] - base)
        out[name] = float(np.mean(deltas))
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def plot_curves(hist, best_ep, path):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(range(1, len(hist["train"]) + 1), hist["train"], label="Train")
    ax.plot(range(1, len(hist["val"]) + 1), hist["val"], label="Validation (2022–Jun 2026)")
    ax.axvline(best_ep, ls="--", c="gray", lw=1, label=f"Early stop (epoch {best_ep})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log loss")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(p, y, path, title):
    cm = np.zeros((3, 3), dtype=int)
    for t, q in zip(y, p.argmax(axis=1)):
        cm[t, q] += 1
    labels = ["Team 1 win", "Draw", "Team 2 win"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), labels, fontsize=8)
    ax.set_yticks(range(3), labels, fontsize=8)
    ax.set_xlabel("Predicted (argmax)")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(p, y, path, bins=10):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    edges = np.linspace(0, 1, bins + 1)
    for k, name in enumerate(["Team 1 win", "Draw", "Team 2 win"]):
        pk, yk = p[:, k], (y == k).astype(float)
        idx = np.clip(np.digitize(pk, edges) - 1, 0, bins - 1)
        xs, ys = [], []
        for b in range(bins):
            mask = idx == b
            if mask.sum() >= 20:
                xs.append(pk[mask].mean())
                ys.append(yk[mask].mean())
        ax.plot(xs, ys, marker="o", ms=3, label=name)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Reliability on validation set", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_importance(imp, path):
    names, vals = list(imp)[::-1], list(imp.values())[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(names, vals, color="#2F5496")
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, "%.4f" % v, va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Increase in validation log loss when shuffled")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")   # label was getting clipped without this
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Main experiment
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS_URL)
    ap.add_argument("--worldcup", default=WORLDCUP_URL)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.quick:
        args.seeds = 2

    print(f"Gradient check, max relative error: {gradient_check():.2e} (should be < 1e-6)")

    df = load_results(args.results)
    X, y, final_elo = build_features(df)
    neutral = df["neutral"].values
    print(f"Matches with scores: {len(df):,} ({df.date.min().date()} to {df.date.max().date()})")

    tr = ((df.date >= TRAIN_START) & (df.date < VAL_START)).values
    va = ((df.date >= VAL_START) & (df.date < TEST_START)).values
    te = ((df.tournament == "FIFA World Cup") & (df.date >= TEST_START) & (df.date <= TEST_END)).values
    print(f"Train {tr.sum():,} | Validation {va.sum():,} | Test (2026 World Cup) {te.sum()}")
    if te.sum() == 0:
        raise SystemExit("No 2026 World Cup matches in results.csv. Download a current copy.")
    if te.sum() != 104:
        print(f"WARNING: expected 104 World Cup matches, found {te.sum()}.")

    # Cross-check the test set against openfootball and attach stage labels
    stage = np.array(["unknown"] * te.sum(), dtype=object)
    n_pens = None
    try:
        wc = load_openfootball(args.worldcup)
        test_df = df[te].reset_index(drop=True)
        n_match, mismatches, n_pens = 0, [], 0
        for i, r in test_df.iterrows():
            cand = wc[(abs((wc.date - r.date).dt.days) <= 1)
                      & (((wc.team1 == r.home_team) & (wc.team2 == r.away_team))
                         | ((wc.team1 == r.away_team) & (wc.team2 == r.home_team)))]
            if len(cand):
                c = cand.iloc[np.argmin(np.abs((cand.date - r.date).dt.days.values))]
                n_match += 1
                stage[i] = c.stage
                n_pens += int(isinstance(c.penalties, list))
                s = (c.score1, c.score2) if c.team1 == r.home_team else (c.score2, c.score1)
                if s != (r.home_score, r.away_score):
                    mismatches.append(f"{r.date.date()} {r.home_team}-{r.away_team}: "
                                      f"martj42 {r.home_score}-{r.away_score} vs openfootball {s[0]}-{s[1]}")
        teams_m = set(test_df.home_team) | set(test_df.away_team)
        teams_o = set(wc.team1) | set(wc.team2)
        print(f"openfootball cross-check: matched {n_match}/{len(test_df)}; score mismatches: {len(mismatches)}")
        for m in mismatches:
            print("   ", m)
        if teams_o - teams_m:
            print("    openfootball names not found in martj42 (add to NAME_MAP):", sorted(teams_o - teams_m))
    except Exception as e:  # don't kill the whole run over the cross-check
        print(f"openfootball cross-check skipped: {e}")

    # Training data with neutral-venue mirroring
    Xtr_raw, ytr = augment(X[tr].reset_index(drop=True), y[tr], neutral[tr])
    ntr_aug = np.concatenate([neutral[tr], np.ones(neutral[tr].sum(), dtype=bool)])
    std = Standardizer().fit(Xtr_raw[FEATURES])
    Xtr, Xva = std.transform(Xtr_raw[FEATURES]), std.transform(X[va][FEATURES])
    yva, yte = y[va], y[te]

    rows, test_preds = [], {}
    trva = tr | va
    Xall_raw, yall = augment(X[trva].reset_index(drop=True), y[trva], neutral[trva])
    nall_aug = np.concatenate([neutral[trva], np.ones(neutral[trva].sum(), dtype=bool)])

    # Baseline 1: base rates (validation: fit on train; test: fit on train+validation)
    rows.append({"model": "Base rate", "split": "validation",
                 **score(base_rate(ytr, ntr_aug, neutral[va]), yva)})
    test_preds["Base rate"] = base_rate(yall, nall_aug, neutral[te])
    rows.append({"model": "Base rate", "split": "test", **score(test_preds["Base rate"], yte)})

    # Baseline 2: Elo-only multinomial logistic regression (an MLP with no hidden layer),
    # early-stopped on validation, then refit on train+validation like the MLP
    elo_cols = ["elo_diff", "is_home"]
    std_e = Standardizer().fit(Xtr_raw[elo_cols])
    lr_model = MLP([2, 3], l2=1e-4, seed=0)
    _, ep_e = train(lr_model, std_e.transform(Xtr_raw[elo_cols]), ytr,
                    std_e.transform(X[va][elo_cols]), yva, lr=1e-2, epochs=100)
    rows.append({"model": "Elo-only logistic", "split": "validation",
                 **score(predict_symmetric(lr_model, std_e, X[va], neutral[va], elo_cols), yva)})
    std_e2 = Standardizer().fit(Xall_raw[elo_cols])
    lr_final = MLP([2, 3], l2=1e-4, seed=0)
    train(lr_final, std_e2.transform(Xall_raw[elo_cols]), yall, lr=1e-2, epochs=ep_e)
    test_preds["Elo-only logistic"] = predict_symmetric(lr_final, std_e2, X[te], neutral[te], elo_cols)
    rows.append({"model": "Elo-only logistic", "split": "test", **score(test_preds["Elo-only logistic"], yte)})

    # Hyperparameter selection on validation log loss
    grid = ([{"hidden": [16], "l2": 1e-4}] if args.quick else
            [{"hidden": h, "l2": l2} for h in ([16], [32, 16], [64, 32]) for l2 in (1e-4, 1e-3)])
    best_cfg, best_val = None, np.inf
    for cfg in grid:
        m = MLP([len(FEATURES), *cfg["hidden"], 3], l2=cfg["l2"], seed=0)
        hist, _ = train(m, Xtr, ytr, Xva, yva, epochs=60 if args.quick else 200)
        v = min(hist["val"])
        print(f"  hidden={cfg['hidden']!s:9} l2={cfg['l2']:.0e}  best val log loss={v:.4f}")
        if v < best_val:
            best_cfg, best_val = cfg, v
    print(f"Selected: {best_cfg}")

    # Multi-seed training: early stop on validation, then refit on train+validation
    std_all = Standardizer().fit(Xall_raw[FEATURES])
    Xall = std_all.transform(Xall_raw[FEATURES])
    val_scores, val_probs, test_scores, test_probs = [], [], [], []
    for seed in range(args.seeds):
        m = MLP([len(FEATURES), *best_cfg["hidden"], 3], l2=best_cfg["l2"], seed=seed)
        hist, best_ep = train(m, Xtr, ytr, Xva, yva, epochs=60 if args.quick else 200, seed=seed)
        pv = predict_symmetric(m, std, X[va], neutral[va], FEATURES)
        val_scores.append(score(pv, yva))
        val_probs.append(pv)
        if seed == 0:
            ep0, ece0 = best_ep, ece(pv, yva)
            plot_curves(hist, best_ep, os.path.join(args.out, "fig_loss_curves.png"))
            plot_calibration(pv, yva, os.path.join(args.out, "fig_calibration_val.png"))
            imp = permutation_importance(m, std, X[va].reset_index(drop=True), yva, neutral[va], FEATURES)
            plot_importance(imp, os.path.join(args.out, "fig_permutation_importance.png"))
        mf = MLP([len(FEATURES), *best_cfg["hidden"], 3], l2=best_cfg["l2"], seed=seed)
        train(mf, Xall, yall, epochs=best_ep, seed=seed)
        pt = predict_symmetric(mf, std_all, X[te], neutral[te], FEATURES)
        test_scores.append(score(pt, yte))
        test_probs.append(pt)

    for split, sc in (("validation", val_scores), ("test", test_scores)):
        row = {"model": f"MLP {best_cfg['hidden']} (mean over {args.seeds} seeds)", "split": split, "n": sc[0]["n"]}
        for k in ("accuracy", "log_loss", "brier", "rps"):
            vals = [s[k] for s in sc]
            row[k], row[k + "_sd"] = float(np.mean(vals)), float(np.std(vals))
        rows.append(row)
    p_ens = np.mean(test_probs, axis=0)
    rows.append({"model": f"MLP ensemble ({args.seeds} seeds)", "split": "validation",
                 **score(np.mean(val_probs, axis=0), yva)})
    rows.append({"model": f"MLP ensemble ({args.seeds} seeds)", "split": "test", **score(p_ens, yte)})
    test_preds["MLP ensemble"] = p_ens

    # Stage breakdown on the test set
    for st in ("group", "knockout"):
        mask = stage == st
        if mask.any():
            for name, p in test_preds.items():
                rows.append({"model": name, "split": f"test: {st} stage", **score(p[mask], yte[mask])})

    # Save outputs
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    plot_confusion(p_ens, yte, os.path.join(args.out, "fig_confusion_test.png"),
                   "MLP ensemble, 2026 World Cup (n=%d)" % len(yte))
    test_df = df[te].reset_index(drop=True)
    pred = test_df[["date", "home_team", "away_team", "home_score", "away_score", "neutral"]].copy()
    pred["stage"] = stage
    pred["actual"] = [CLASSES[k] for k in yte]
    for k, c in enumerate(["p_team1_win", "p_draw", "p_team2_win"]):
        pred[c] = p_ens[:, k]
    pred.to_csv(os.path.join(args.out, "predictions_wc2026.csv"), index=False)
    top = sorted(final_elo.items(), key=lambda kv: kv[1], reverse=True)[:15]
    pd.DataFrame(top, columns=["team", "elo"]).to_csv(os.path.join(args.out, "elo_top15.csv"), index=False)
    with open(os.path.join(args.out, "run_summary.json"), "w") as f:
        json.dump({"selected_config": best_cfg, "permutation_importance": imp,
                   "test_outcome_counts": np.bincount(yte, minlength=3).tolist(),
                   "predicted_argmax_counts": np.bincount(p_ens.argmax(1), minlength=3).tolist()},
                  f, indent=2)

    # ---- Table 1, laid out exactly like the report
    def cellfmt(model, split, k):
        r = res[(res.model == model) & (res.split == split)].iloc[0]
        v = 100 * r[k] if k == "accuracy" else r[k]
        txt = "%.1f%%" % v if k == "accuracy" else "%.4f" % v
        sd = r.get(k + "_sd")
        if sd is not None and not pd.isna(sd):
            txt += " ± " + ("%.1f" % (100 * sd) if k == "accuracy" else "%.4f" % sd)
        return txt
    mlp_mean = f"MLP {best_cfg['hidden']} (mean over {args.seeds} seeds)"
    mlp_ens = f"MLP ensemble ({args.seeds} seeds)"
    t1 = []
    for label, model in (("Base rate (no model)", "Base rate"), ("Elo-only logistic regression", "Elo-only logistic"),
                         (f"MLP, mean ± SD over {args.seeds} seeds", mlp_mean), (f"MLP, {args.seeds}-seed ensemble", mlp_ens)):
        t1.append([label] + [cellfmt(model, sp, k) for sp in ("validation", "test")
                             for k in ("accuracy", "log_loss", "rps")])
    t1.append(["Bayesian hierarchical model"] + ["(Bowen)"] * 6)
    pd.DataFrame(t1, columns=["model", "val_acc", "val_logloss", "val_rps", "test_acc", "test_logloss", "test_rps"]
                 ).to_csv(os.path.join(args.out, "table1.csv"), index=False)

    # ---- fill-in sheet: one line per [R#] placeholder in the report
    def get(model, split, k):
        sub = res[(res.model == model) & (res.split == split)]
        return float(sub.iloc[0][k]) if len(sub) else float("nan")
    imp_names = list(imp)
    counts_true, counts_pred = np.bincount(yte, minlength=3), np.bincount(p_ens.argmax(1), minlength=3)
    rps_sd = float(np.std([s["rps"] for s in test_scores]))
    diff = get(mlp_ens, "test", "rps") - get("Elo-only logistic", "test", "rps")
    fill = [
        ("R1", "selected hidden layers", str(best_cfg["hidden"])),
        ("R2", "selected L2 strength (lambda)", "%.0e" % best_cfg["l2"]),
        ("R3", "early-stopping epoch (seed 0)", str(ep0)),
        ("R4", "MLP ensemble test RPS", "%.4f" % get(mlp_ens, "test", "rps")),
        ("R5", "MLP ensemble test accuracy (%)", "%.1f" % (100 * get(mlp_ens, "test", "accuracy"))),
        ("R6", "Elo-only test RPS", "%.4f" % get("Elo-only logistic", "test", "rps")),
        ("R7", "Elo-only test accuracy (%)", "%.1f" % (100 * get("Elo-only logistic", "test", "accuracy"))),
        ("R8", "base-rate test RPS", "%.4f" % get("Base rate", "test", "rps")),
        ("R9", "test RPS, MLP ensemble minus Elo-only (negative = MLP better)", "%+.4f" % diff),
        ("R10", "SD of test RPS across seeds", "%.4f" % rps_sd),
        ("R11", "most important feature group", imp_names[0]),
        ("R12", "its increase in validation log loss", "%.4f" % imp[imp_names[0]]),
        ("R13", "2nd feature group", imp_names[1] if len(imp_names) > 1 else "-"),
        ("R14", "3rd feature group", imp_names[2] if len(imp_names) > 2 else "-"),
        ("R15", "draws picked by MLP argmax (test)", str(counts_pred[1])),
        ("R16", "actual draws (test)", str(counts_true[1])),
        ("R17", "MLP ensemble RPS, knockout stage", "%.4f" % get("MLP ensemble", "test: knockout stage", "rps")),
        ("R18", "knockout matches matched", str(int((stage == "knockout").sum()))),
        ("R19", "MLP ensemble RPS, group stage", "%.4f" % get("MLP ensemble", "test: group stage", "rps")),
        ("R20", "group matches matched", str(int((stage == "group").sum()))),
        ("R21", "validation matches", str(int(va.sum()))),
        ("R22", "top-label ECE on validation (MLP seed 0)", "%.4f" % ece0),
        ("R23", "2026 WC matches decided on penalties", "-" if n_pens is None else str(n_pens)),
        ("R24", "training matches (before mirroring)", str(int(tr.sum()))),
    ]
    with open(os.path.join(args.out, "fill_in.txt"), "w", encoding="utf-8") as f:
        for code, what, val in fill:
            f.write("%-4s %-62s %s\n" % (code, what, val))
        f.write("\nverdict hint for R9: seed SD is %.4f, so |R9| < %.4f is basically a tie\n" % (rps_sd, 2 * rps_sd))

    pd.set_option("display.width", 140)
    print("\n", res[["model", "split", "n", "accuracy", "log_loss", "brier", "rps"]].round(4).to_string(index=False))
    print(f"\nTest outcomes (T1 win/draw/T2 win): {counts_true.tolist()}; MLP argmax picks: {counts_pred.tolist()}")
    print("Permutation importance (validation):", {k: round(v, 4) for k, v in imp.items()})
    print("\n---- fill_in.txt ----")
    print(open(os.path.join(args.out, "fill_in.txt"), encoding="utf-8").read())
    print(f"Outputs written to {args.out}/")


if __name__ == "__main__":
    main()
