"""Figures for the paper on distance laws of random planar Cantor sets.

Every random picture uses the seed printed in SEED.  The transform of the
level-N atomic approximation is computed from the histogram of all pairwise
distances by a fast Fourier transform.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261230
plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
KW = dict(bbox_inches="tight", metadata={"CreationDate": None})


def tree(schedule, rng):
    """Integer coordinates of the retained squares, uniform m-subsets."""
    pts = np.zeros((1, 2), dtype=np.int64)
    levels = [pts]
    kids = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    for m in schedule:
        order = np.argsort(rng.random((len(pts), 4)), axis=1)[:, :m]
        pts = (2 * pts[:, None, :] + kids[order]).reshape(-1, 2)
        levels.append(pts)
    return levels


def transform(pts, N, gauge, fine=16):
    """|rho^(xi)| for xi = 0, 1, 2, ..., from the binned distance histogram."""
    size = 2 ** N * fine * 2
    hist = np.zeros(size)
    for i in range(0, len(pts), 256):
        d = np.abs(pts[i:i + 256, None, :] - pts[None, :, :]).astype(float)
        r = d.max(axis=2) if gauge == "sup" else np.sqrt((d ** 2).sum(axis=2))
        hist += np.bincount(np.rint(r * fine).astype(np.int64).ravel(), minlength=size)
    hist /= hist.sum()
    # bin spacing 1/(2^N fine), total length 2: output spacing is 1/2
    return np.abs(np.fft.rfft(hist))[::2]


def fig_sets(rng):
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.2))
    for a, (m, N, t) in zip(ax, [([2] * 7, 7, r"$m_j=2$, $d=1$"),
                                 ([3] * 6, 6, r"$m_j=3$, $d=\log_2 3$"),
                                 ([1, 3] * 4, 8, r"$m_j=1,3,1,3,\ldots$, $d=\frac{1}{2}\log_2 3$")]):
        p = tree(m, rng)[-1]
        s = 2.0 ** -N
        for x, y in p * s:
            a.add_patch(plt.Rectangle((x, y), s, s, color="black", lw=0))
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_title(t, fontsize=8)
    fig.savefig("fig_sets.pdf", **KW); plt.close(fig)


def fig_split():
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7))
    a = ax[0]
    a.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=1))
    a.plot([.5, .5], [0, 1], "k-", lw=.5); a.plot([0, 1], [.5, .5], "k-", lw=.5)
    a.add_patch(plt.Rectangle((0, 0), .5, .5, color="0.85"))
    a.add_patch(plt.Rectangle((.5, .5), .5, .5, color="0.85"))
    a.plot([.18, .71], [.3, .83], "ko", ms=3); a.plot([.18, .71], [.3, .83], "k--", lw=.7)
    a.text(.12, .19, "$x$"); a.text(.75, .85, "$y$")
    a.text(.53, .06, "last common\nsquare $U$", fontsize=8)
    a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03); a.set_aspect("equal"); a.axis("off")
    b = ax[1]
    j = np.arange(0, 17); d = 1.0; T = 2.0 ** 9
    a_ = np.minimum(1, 1 / (T * 2.0 ** (-j - 1)))
    b.semilogy(j, 2.0 ** (-d * j) * a_ ** 2 * T ** d, "k-o", ms=3, lw=.8, label="mean")
    b.semilogy(j, 2.0 ** (-1.5 * d * j) * a_ ** d * T ** d, "k--s", ms=3, lw=.8, mfc="white", label="fluctuation")
    b.set_xlabel("depth $j$ of the last common square"); b.set_ylabel("contribution $\\times\\,T^{d}$")
    b.legend(frameon=False, fontsize=8); b.set_ylim(1e-6, 5)
    fig.tight_layout(); fig.savefig("fig_split.pdf", **KW); plt.close(fig)


def fig_domain():
    al, be, r = 0.8, 2.0, 0.5
    fig, a = plt.subplots(figsize=(4.2, 2.6))
    c = np.array([0., -1.])

    def tangent(p, sign):
        v = c - p; D = np.hypot(*v); th = np.arcsin(r / D); L = np.sqrt(D * D - r * r)
        ang = np.arctan2(v[1], v[0]) + sign * th
        return p + L * np.array([np.cos(ang), np.sin(ang)])
    pa = tangent(np.array([al, 0.]), -1); pb = tangent(np.array([be, 0.]), +1)
    ta = np.arctan2(*(pa - c)[::-1]); tb = np.arctan2(*(pb - c)[::-1])
    if tb < ta:
        tb += 2 * np.pi
    th = np.linspace(ta, tb, 200)
    X = np.concatenate([[al], c[0] + r * np.cos(th), [be]])
    Y = np.concatenate([[0], c[1] + r * np.sin(th), [0]])
    a.fill(X, Y, color="0.9"); a.plot(X, Y, "k--", lw=1); a.plot([al, be], [0, 0], "k-", lw=2.5)
    a.plot([-1, 2.6], [0, 0], "k-", lw=.6); a.plot([0], [-1], "ko", ms=3)
    a.text(.06, -1.08, r"$-\mathrm{i}$"); a.text(1.35, .08, "$I$"); a.text(.75, -.75, r"$\Omega$")
    a.text(1.45, -.75, r"$\Gamma$"); a.text(-.95, .08, r"$\mathbb{R}$")
    a.text(al - .1, .08, r"$\alpha$"); a.text(be - .02, .08, r"$\beta$")
    a.set_aspect("equal"); a.axis("off")
    fig.savefig("fig_domain.pdf", **KW); plt.close(fig)


def fig_cone():
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7))
    a = ax[0]
    a.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, lw=.8))
    for t in (.25, .5, .75):
        a.plot([t, t], [0, 1], "k-", lw=.3); a.plot([0, 1], [t, t], "k-", lw=.3)
    a.add_patch(plt.Rectangle((0, 0), .25, .25, color="0.85")); a.add_patch(plt.Rectangle((.75, 0), .25, .25, color="0.85"))
    a.text(.125, .125, "$Q$", ha="center", va="center"); a.text(.875, .125, "$Q'$", ha="center", va="center")
    a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03); a.set_aspect("equal"); a.axis("off")
    b = ax[1]
    g = np.linspace(-1.1, 1.1, 3)
    b.fill([-1.1, 0, -1.1], [-1.1, 0, 1.1], color="0.92"); b.fill([1.1, 0, 1.1], [-1.1, 0, 1.1], color="0.92")
    b.plot(g, g, "k-", lw=.5); b.plot(g, -g, "k-", lw=.5)
    b.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], "k-", lw=1)
    for s in (1, -1):
        b.add_patch(plt.Rectangle((.5 if s > 0 else -1, -.25), .5, .5, color="0.55"))
    b.text(.75, 0, "$Q'-Q$", ha="center", va="center", fontsize=8); b.text(-.75, 0, "$Q-Q'$", ha="center", va="center", fontsize=8)
    b.text(0, .75, r"$\phi_\infty(z)=|z_2|$", ha="center", fontsize=8); b.text(.72, .38, r"$|z_1|$", ha="center", fontsize=8)
    b.set_aspect("equal"); b.axis("off")
    fig.savefig("fig_cone.pdf", **KW); plt.close(fig)


def study(rng, N=10, reps=40):
    out = {}
    for g in ("sup", "euclid"):
        out[g] = []
    first = {}
    for r in range(reps):
        p = tree([2] * N, rng)[-1]
        for g in out:
            f = transform(p, N, g)
            if r == 0:
                first[g] = f
            row = []
            for n in range(1, N - 2):
                L = 2 ** n; x = np.arange(L, 2 * L + 1); v = f[L:2 * L + 1] * x
                row.append((np.sqrt(np.mean(v ** 2)), v.max(), np.exp(np.mean(np.log(np.maximum(v, 1e-300))))))
            out[g].append(row)
    return first, {g: np.array(v) for g, v in out.items()}


def fig_numbers(first, out, N=10):
    top = 2 ** (N - 2)
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 3.8), sharex=True)
    for a, g, t in zip(ax, ("sup", "euclid"), (r"$\phi_\infty$", "Euclidean distance")):
        x = np.arange(1, top + 1)
        a.semilogx(x, first[g][1:top + 1] * x, "k-", lw=.5); a.set_title(t, fontsize=8, pad=3)
        a.set_ylabel(r"$|\xi|\,|\widehat{\rho_\phi}(\xi)|$")
    ax[1].set_xlabel(r"$\xi$"); fig.tight_layout(); fig.savefig("fig_one.pdf", **KW); plt.close(fig)

    n = np.arange(1, N - 2)
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
    for a, g, t in zip(ax, ("sup", "euclid"), (r"$\phi_\infty$", "Euclidean distance")):
        q = out[g][:, :, 0]
        a.fill_between(n, q.min(0), q.max(0), color="0.85"); a.plot(n, np.median(q, 0), "k-o", ms=3, lw=.8)
        a.plot(n, np.median(out[g][:, :, 2], 0), "k--s", ms=3, lw=.8, mfc="white")
        a.set_title(t, fontsize=8); a.set_xlabel(r"$n$, with $L=2^n$"); a.set_yscale("log")
    ax[0].set_ylabel(r"$L^{d}\times$ mean over $[L,2L]$"); fig.tight_layout()
    fig.savefig("fig_means.pdf", **KW); plt.close(fig)

    fig, a = plt.subplots(figsize=(4.2, 2.6))
    for g, st, t in (("sup", "k-o", r"$\phi_\infty$"), ("euclid", "k--s", "Euclidean")):
        a.errorbar(n, out[g][:, :, 1].mean(0), 2 * out[g][:, :, 1].std(0) / np.sqrt(len(out[g])), fmt=st, ms=3, lw=.8,
                   mfc="white" if g == "euclid" else "black", capsize=2, label=t)
    a.set_xlabel(r"$n$, with $L=2^n$"); a.set_ylabel(r"$\max_{[L,2L]}|\xi|\,|\widehat{\rho_\phi}(\xi)|$")
    a.legend(frameon=False, fontsize=8); fig.savefig("fig_max.pdf", **KW); plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    fig_sets(rng); fig_split(); fig_domain(); fig_cone()
    first, out = study(rng)
    fig_numbers(first, out)
    rec = {g: {"rms_min": v[:, :, 0].min(0).round(3).tolist(), "rms_median": np.median(v[:, :, 0], 0).round(3).tolist(),
               "geo_min": v[:, :, 2].min(0).round(3).tolist(),
               "max_mean": v[:, :, 1].mean(0).round(3).tolist()} for g, v in out.items()}
    json.dump(rec, open("numbers.json", "w"), indent=1)
    print(json.dumps(rec))
