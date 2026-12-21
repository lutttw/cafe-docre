# -*- coding: utf-8 -*-
"""consensus_lib.py -- 共识/认可率加权的公共函数（文档内口径，配合 docwise_lib）"""
import random
from collections import defaultdict

import numpy as np

from docwise_lib import counts, f1_of

GRID = [0.5, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0]      # effective votes needed (of N voters)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def support_of(fam, docs, keep=None):
    """{doc: {triple: [voters]}} restricted to voters in `keep`"""
    sup = {}
    for d in docs:
        s = defaultdict(list)
        for t in fam:
            if keep is not None and t not in keep:
                continue
            for x in fam[t].get(d, ()):
                s[x].append(t)
        sup[d] = s
    return sup


def endorsement(fam, sup, docs):
    """gold-free reliability: share of a voter's triples that other voters also emit"""
    N = len(fam)
    num = defaultdict(float)
    den = defaultdict(int)
    for d in docs:
        for x, ts in sup[d].items():
            for t in ts:
                num[t] += (len(ts) - 1) / (N - 1)
                den[t] += 1
    return {t: (num[t] / den[t] if den[t] else 0.0) for t in fam}


def norm(w):
    tot = sum(w.values()) or 1.0
    return {t: v / tot for t, v in w.items()}


def vote_p(sup, docs, wn, eff):
    """keep a triple if the normalised weight of its voters >= eff / N"""
    thr = eff / len(wn) - 1e-12
    return {d: {x for x, ts in sup[d].items() if sum(wn[t] for t in ts) >= thr} for d in docs}


def crossfit(sup, gold, wn, seeds=5, K=5, predict=False):
    """pick the threshold on 4 document folds, score on the held-out fold"""
    docs = sorted(gold)
    vals, effs, pred = [], [], {}
    for seed in range(seeds):
        perm = docs[:]
        random.Random(seed).shuffle(perm)
        folds = [perm[i::K] for i in range(K)]
        TP = FP = FN = 0
        for k in range(K):
            tr = [d for i in range(K) if i != k for d in folds[i]]
            best = max(GRID, key=lambda e: f1_of(*counts(vote_p(sup, tr, wn, e), gold, tr)))
            effs.append(best)
            p = vote_p(sup, folds[k], wn, best)
            if seed == 0:
                pred.update(p)
            tp, fp, fn = counts(p, gold, folds[k])
            TP += tp
            FP += fp
            FN += fn
        vals.append(f1_of(TP, FP, FN))
    return sum(vals) / len(vals), (max(vals) - min(vals)) / 2, effs[len(effs) // 2], pred


def boot_ci(pred_a, pred_b, gold, B=500, seed=0):
    """doc-level bootstrap 95% CIs of F1(a), F1(b) and the paired difference"""
    docs = sorted(gold)
    rng = random.Random(seed)
    fa, fb, fd = [], [], []
    for _ in range(B):
        samp = [docs[rng.randrange(len(docs))] for _ in docs]
        a, b = f1_of(*counts(pred_a, gold, samp)), f1_of(*counts(pred_b, gold, samp))
        fa.append(a)
        fb.append(b)
        fd.append(a - b)
    q = lambda v: (sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v))])
    return q(fa), q(fb), (min(q(fd)), max(q(fd)))


def dawid_skene(fam, docs, iters=60):
    """Dawid-Skene over (model, view) voters: EM for sensitivity s_i / false-positive rate f_i,
    prior pi; returns {doc: {triple: posterior}}, fitted (s, f) per voter, pi."""
    voters = sorted(fam, key=str)
    vid = {v: n for n, v in enumerate(voters)}
    items, meta = [], []
    for d in docs:
        for x, ts in support_of(fam, [d])[d].items():
            items.append([vid[t] for t in ts])
            meta.append((d, x))
    votes = np.zeros((len(voters), len(items)))
    for j, v in enumerate(items):
        votes[v, j] = 1.0
    p = np.array([0.7 if len(v) >= 2 else 0.2 for v in items])
    s = f = pi = None
    for _ in range(iters):
        pos = p.sum()
        s = np.clip((votes * p).sum(1) / max(pos, 1e-9), 1e-5, 1 - 1e-5)
        f = np.clip((votes * (1 - p)).sum(1) / max(len(p) - pos, 1e-9), 1e-5, 1 - 1e-5)
        pi = float(p.mean())
        w = np.log(s / f) - np.log((1 - s) / (1 - f))
        c = np.log(pi / (1 - pi)) + np.log((1 - s) / (1 - f)).sum()
        new = 1 / (1 + np.exp(-(c + w @ votes)))
        done = np.abs(new - p).max() < 1e-6
        p = new
        if done:
            break
    out = {d: {} for d in docs}
    for (d, x), pj in zip(meta, p):
        out[d][x] = float(pj)
    return out, {v: (float(a), float(b)) for v, a, b in zip(voters, s, f)}, pi
