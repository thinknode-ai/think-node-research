"""Can shuffled still frames tell which way time runs?
The analysis (line_up, trace_rule, entropy_rule) only receives the shuffled frames.
The true order is used for scoring only. Code written by Claude (Anthropic).
Run: python arrow_test.py   (needs numpy)
"""
import csv
from multiprocessing import Pool
import numpy as np

# grid size, frames, black cells, runs per world, cells added/removed per step
G, F, M, RUNS, K = 32, 80, 300, 200, 4
BURN = 2000   # burn-in. A first run used 400/300, which was too short, so it was extended (rules unchanged)

# ---------- analysis: knows nothing about the worlds ----------
def line_up(imgs):
    """Order frames by similarity. Similarity = shared black cells / black cells in either frame
    (Jaccard). Each frame keeps its 8 most similar frames, then spectral ordering.
    Gives an order, but not which end is first."""
    a = imgs.reshape(len(imgs), -1).astype(float)
    inter = a @ a.T; s = a.sum(1)
    sim = inter / np.maximum(s[:, None] + s[None] - inter, 1)
    w = np.where(sim >= np.sort(sim, 1)[:, -9][:, None], sim, 0)
    w = np.maximum(w, w.T) + 1e-6
    d = w.sum(1)
    L = np.eye(len(a)) - w / np.sqrt(d[:, None] * d[None])
    return np.argsort(np.linalg.eigh(L)[1][:, 1] / np.sqrt(d))

def clump(x):
    """Adjacent pairs among the changed cells / number of changed cells. High = clustered, low = scattered."""
    pairs = (x[:, 1:] & x[:, :-1]).sum() + (x[:, :, 1:] & x[:, :, :-1]).sum()
    return pairs / max(x.sum(), 1)

def trace_rule(f):
    """clump(cells that appeared) - clump(cells that vanished). Positive = this order runs earlier -> later."""
    return clump(f[1:] & ~f[:-1]) - clump(f[:-1] & ~f[1:])

def entropy_rule(f):
    """Coarse-grained entropy on 8x8 blocks. Positive = entropy grows along this order."""
    b = f.reshape(len(f), 8, G // 8, 8, G // 8).sum((2, 4)).reshape(len(f), -1)
    p = b / b.sum(1, keepdims=True)
    h = -(p * np.log(np.where(p > 0, p, 1))).sum(1)
    return np.corrcoef(h, np.arange(len(f)))[0, 1]

# ---------- worlds ----------
def near(mask, c, k):
    yx = np.argwhere(mask)
    return yx[np.argsort(np.abs(yx - c).max(1) + np.abs(yx - c).sum(1) * .01, kind="stable")[:k]]

def marks(rng, appear, vanish, phase="after removing", skip=1):
    g = np.zeros(G * G, bool); g[rng.choice(G * G, M, False)] = True
    g = g.reshape(G, G); p = rng.integers(0, G, 2); out = []
    for t in range(BURN + F * skip):           # drop the first BURN steps
        k = K
        burn = None
        if vanish == "fire":                 # the whole connected cluster burns
            s = tuple(rng.permutation(np.argwhere(g))[0]); burn = {s}; todo = [s]
            while todo:
                y, x = todo.pop()
                for q in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                    if 0 <= q[0] < G and 0 <= q[1] < G and g[q] and q not in burn:
                        burn.add(q); todo.append(q)
            k = len(burn)
        old = g.copy()
        if appear == "footprints":
            p = np.clip(p + rng.integers(-2, 3, 2), 0, G - 1); new = near(~g, p, k)
        elif appear == "colony":
            new = near(~g, rng.permutation(np.argwhere(g))[0], k)
        else:
            new = rng.permutation(np.argwhere(~g))[:k]
        g[tuple(new.T)] = True
        mid = g.copy()
        if burn: gone = np.array(list(burn))
        elif vanish == "wipe": gone = near(old, rng.permutation(np.argwhere(old))[0], k)
        else: gone = rng.permutation(np.argwhere(old))[:k]
        g[tuple(gone.T)] = False
        if t >= BURN and (t - BURN) % skip == 0: out.append(mid if phase == "after adding" else g.copy())
    return np.array(out)

def hop(rng):            # symmetric hops to neighbouring empty cells
    g = np.zeros(G * G, bool); g[rng.choice(G * G, M, False)] = True; g = g.reshape(G, G); out = []
    for _ in range(F):
        for _ in range(12):
            a = rng.integers(0, G, 2); b = a + [(0, 1), (1, 0), (0, -1), (-1, 0)][rng.integers(4)]
            if (b >= 0).all() and (b < G).all():
                a, b = tuple(a), tuple(b); g[a], g[b] = g[b], g[a]
        out.append(g.copy())
    return np.array(out)

def balls(rng, start):   # free flight with reflecting walls, time-reversible
    n = 400
    x = rng.random((n, 2)) if start == "equilibrium" else .5 + rng.uniform(-.12, .12, (n, 2))
    v = rng.normal(0, .005, (n, 2)); out = []
    for t in np.arange(F) - (F / 2 - .5 if start == "middle" else 0):
        y = (x + v * t) % 2; y = np.where(y > 1, 2 - y, y)
        c = np.minimum((y * G).astype(int), G - 1)
        im = np.zeros((G, G), bool); im[c[:, 0], c[:, 1]] = True; out.append(im)
    return np.array(out)

def closed(rng, bath, check=False):
    """Footprints plus the reservoir they fade into. Only swaps, so exactly reversible."""
    T = BURN + F
    g = rng.random((G, G)) < .5
    ink, blank = np.ones((T, 4), bool), np.zeros((T, 4), bool)
    if bath == "mixed": ink, blank = rng.random((T, 4)) < .5, rng.random((T, 4)) < .5
    p = rng.integers(0, G - 1, 2); plan = []
    for _ in range(T):
        p = np.clip(p + rng.integers(-2, 3, 2), 0, G - 2)
        plan.append((p[0] + np.array([0, 0, 1, 1]), p[1] + np.array([0, 1, 0, 1]),
                     *np.unravel_index(rng.choice(G * G, 4, False), (G, G))))
    g0, out = g.copy(), []
    def sw(y, x, b): g[y, x], b[:] = b.copy(), g[y, x].copy()
    for t, (a, b, c, d) in enumerate(plan):
        sw(a, b, ink[t]); sw(c, d, blank[t])
        if t >= BURN: out.append(g.copy())
    if check:
        for t in range(T)[::-1]:
            a, b, c, d = plan[t]; sw(c, d, blank[t]); sw(a, b, ink[t])
        return bool((g == g0).all())
    return np.array(out)

# ---------- experiment ----------
def wilson(k, n):
    p, z = k / n, 1.96; c = (p + z*z/2/n) / (1 + z*z/n)
    h = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n); return c - h, c + h

def run(make, seed):
    rng = np.random.default_rng(seed); tr = en = 0; co = []
    for _ in range(RUNS):
        film = make(rng); perm = rng.permutation(F); o = line_up(film[perm]); s = film[perm][o]
        r = np.corrcoef(perm[o], np.arange(F))[0, 1]; co.append(abs(r))
        tr += (trace_rule(s) > 0) == (r > 0); en += (entropy_rule(s) > 0) == (r > 0)
    return np.mean(co), tr, en

W = [
 ("Footprints, fade at random", "irreversible", lambda r: marks(r, "footprints", "random")),
 ("Colonies spread, die at random", "irreversible", lambda r: marks(r, "colony", "random")),
 ("Rain falls, wiper clears", "irreversible", lambda r: marks(r, "random", "wipe")),
 ("Trees grow, fires burn", "irreversible", lambda r: marks(r, "random", "fire")),
 ("Footprints, played backwards", "irreversible", lambda r: marks(r, "footprints", "random")[::-1]),
 ("Symmetric hopping", "reversible", hop),
 ("Bouncing particles, spread out", "reversible", lambda r: balls(r, "equilibrium")),
 ("Bouncing particles, clumped start", "reversible, special start", lambda r: balls(r, "clump")),
 ("Closed world, ordered reservoir", "reversible, special start", lambda r: closed(r, "ordered")),
 ("Closed world, mixed reservoir", "reversible", lambda r: closed(r, "mixed")),
 ("Footprints (frame taken after adding)", "frame timing", lambda r: marks(r, "footprints", "random", "after adding")),
 ("Rain and wiper (frame taken after adding)", "frame timing", lambda r: marks(r, "random", "wipe", "after adding")),
 ("Footprints, 1 frame per 5 steps", "thinning", lambda r: marks(r, "footprints", "random", skip=5)),
 ("Footprints, 1 frame per 20 steps", "thinning", lambda r: marks(r, "footprints", "random", skip=20)),
 ("Footprints, 1 frame per 80 steps", "thinning", lambda r: marks(r, "footprints", "random", skip=80)),
]
def job(i):
    name, kind, make = W[i]; c, t, e = run(make, 5000 + i)   # seeds of the posted figure
    return (name, kind, c, t / RUNS, *wilson(t, RUNS), e / RUNS, *wilson(e, RUNS))

if __name__ == "__main__":
    assert all(closed(np.random.default_rng(i), b, True) for i in range(20) for b in ("ordered", "mixed"))
    print("closed world: exactly reversed in all 40 checks")
    with Pool() as pool:
        rows = pool.map(job, range(len(W)), chunksize=1)
    for r in rows:
        print(f"{r[0]}\t{r[1]}\torder {r[2]:.2f}\ttrace {r[3]:.1%} [{r[4]:.0%}-{r[5]:.0%}]\tentropy {r[6]:.1%}")
    # clump in the middle of the movie: does each half point away from it?
    rng = np.random.default_rng(77); res = {"trace": [], "entropy": []}; co = []
    for _ in range(RUNS):
        f = balls(rng, "middle"); perm = rng.permutation(F); o = line_up(f[perm]); s = f[perm][o]
        co.append(abs(np.corrcoef(perm[o], np.arange(F))[0, 1]))
        for k, rule in (("trace", trace_rule), ("entropy", entropy_rule)):
            res[k].append((rule(s[:F//2][::-1]) > 0, rule(s[F//2:]) > 0))
    for k, v in res.items():
        v = np.array(v); print("clump in the middle", k, f"order {np.mean(co):.2f} both outward {v.all(1).mean():.1%} both inward {(~v).all(1).mean():.1%} split {(v[:,0]!=v[:,1]).mean():.1%}")
    with open("results.csv", "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows([("world", "type", "order agreement", "trace rule", "low", "high", "entropy rule", "low", "high"), *rows])
