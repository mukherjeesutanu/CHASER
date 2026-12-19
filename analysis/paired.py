"""Paired receptor bootstrap of pooled metrics and receptor-averaged precision."""

import numpy as np, json, hashlib
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "outputs"
for name in [
    "atlas_dataset.json",
    "atlas_uniprot_full.json",
    "lftm_masks.npz",
    "preds_ankh_large.npz",
    "rev1_local_oof.npz",
]:
    f = p / name
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
a = json.loads((p / "atlas_dataset.json").read_text())
u = {
    r["pdb_id"]: r["uniprot_id"]
    for r in json.loads((p / "atlas_uniprot_full.json").read_text())
}
g, idx = np.unique([u[r["pdb_id"]] for r in a], return_inverse=True)
y = np.concatenate([r["labels"] for r in a])
ids = np.repeat(idx, [len(r["labels"]) for r in a])
lf = np.load(p / "lftm_masks.npz")["atlas_lftm"].astype(bool)
scores = [
    np.load(p / (f + ".npz"))[k]
    for f, k in [("preds_ankh_large", "ft_oof"), ("rev1_local_oof", "oof_3d_env_rf")]
]
assert len(g) == 35 and all(x.shape == y.shape and np.isfinite(x).all() for x in scores)
W = np.random.default_rng(20261219).multinomial(35, np.ones(35) / 35, 10000)


def metrics(mask, x):
    i = np.flatnonzero(mask)
    i = i[np.argsort(-x[i])]
    end = np.r_[np.flatnonzero(np.diff(x[i])), len(i) - 1]
    ans = []
    for w in np.array_split(np.vstack([np.ones(35), W]), 101):
        z = w[:, ids[i]]
        t = np.cumsum(z * y[i], axis=1)[:, end]
        n = np.cumsum(z, axis=1)[:, end]
        ap = (np.diff(t, prepend=0, axis=1) * t / np.maximum(n, 1)).sum(1) / t[:, -1]
        auc = (
            np.diff(n - t, prepend=0, axis=1) * (2 * t - np.diff(t, prepend=0, axis=1))
        ).sum(1) / (2 * t[:, -1] * (n[:, -1] - t[:, -1]))
        ans.extend(zip(auc, ap))
    return np.array(ans)


def report(A, B):
    d = A - B
    print(
        "Ankh, RF, difference, percentile limits",
        A[0],
        B[0],
        d[0],
        np.percentile(d[1:], [2.5, 97.5], axis=0),
    )


for m in [np.ones(len(y), bool), lf]:
    print("n, positives", m.sum(), y[m].sum())
    report(*(metrics(m, x) for x in scores))
for k in [5, 10, 25]:

    def precision(x):
        vals = []
        off = 0
        for r in a:
            stop = off + len(r["labels"])
            vals.append(y[off:stop][np.argsort(-x[off:stop], kind="stable")[:k]].mean())
            off = stop
        return (
            np.vstack([np.ones(35), W])
            @ (np.bincount(idx, weights=vals) / np.bincount(idx))
            / 35
        )

    print("precision", k)
    report(*(precision(x) for x in scores))
