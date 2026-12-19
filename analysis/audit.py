"""Macro-average by accession and check wild-type mapping and fold separation."""

from pathlib import Path
import numpy as np, json


# Group tied predictions before accumulating precision or ROC area.
def curve(y, x):
    assert np.isfinite(x).all()
    i = np.argsort(-x)
    n = np.r_[np.flatnonzero(np.diff(x[i])) + 1, len(x)]
    t = np.cumsum(y[i])[n - 1]
    return t / y.sum(), (n - t) / (len(y) - y.sum()), t / n


def roc_auc_score(y, x):
    r, f, _ = curve(y, x)
    return np.sum(np.diff(np.r_[0, f]) * (r + np.r_[0, r[:-1]]) / 2)


def average_precision_score(y, x):
    r, _, precision = curve(y, x)
    return np.diff(np.r_[0, r]) @ precision


p = Path(__file__).resolve().parent.parent / "outputs"
a = json.loads((p / "atlas_dataset.json").read_text())
u = {
    r["pdb_id"]: r["uniprot_id"]
    for r in json.loads((p / "atlas_uniprot_full.json").read_text())
}
y = np.concatenate([r["labels"] for r in a])
ids = np.concatenate([[u[r["pdb_id"]]] * len(r["labels"]) for r in a])
groups = np.unique(ids)
assert all(
    len({r["super_fold"] for r in a if u[r["pdb_id"]] == g}) == 1 for g in groups
)
lf = np.load(p / "lftm_masks.npz")["atlas_lftm"].astype(bool)
s = [
    np.load(p / (f + ".npz"))[k]
    for f, k in [("preds_ankh_large", "ft_oof"), ("rev1_local_oof", "oof_3d_env_rf")]
]
print(len(a), len(groups))
for mask in [np.ones(len(y), bool), lf]:
    print(mask.sum(), y[mask].sum())
    for fun in [roc_auc_score, average_precision_score]:

        def scores(m):
            return np.array([fun(y[m], x[m]) for x in s])

        z = np.array(
            [
                scores(m)
                for g in groups
                if len(np.unique(y[m := (ids == g) & mask])) == 2
            ]
        )
        d = z[:, 0] - z[:, 1]
        print(
            fun.__name__,
            scores(mask),
            len(z),
            z.mean(0),
            sum(d > 0),
            d.mean(),
            np.percentile(
                np.random.default_rng(42).choice(d, (10000, len(d))).mean(1),
                [2.5, 97.5],
            ),
        )

wt = json.loads((p / "atlas_uniprot_full.json").read_text())
for g in groups:
    assert len({r["sequence"] for r in wt if r["uniprot_id"] == g}) == 1


def union(k):
    return np.concatenate(
        [np.max([r[k] for r in wt if r["uniprot_id"] == g], axis=0) for g in groups]
    )


lab, mapped = union("labels"), union("mapped_mask")
assert np.all(lab <= mapped)
print(
    "WT total, mapped, positive, percent full, percent mapped",
    len(lab),
    mapped.sum(),
    lab.sum(),
    100 * lab.mean(),
    100 * lab.sum() / mapped.sum(),
)
if (p.parent / "data" / "atlas").is_dir():
    for r in a:
        d = p.parent / "data" / "atlas" / r["pdb_id"]
        file = d / (r["pdb_id"] + "_hot_spots.pdb")
        positives = {
            int(x[22:26])
            for x in file.read_text().splitlines()
            if x.startswith("ATOM") and x[17:20].strip() != "DUM"
        }
        assert [int(int(i) in positives) for i in r["resids"]] == r["labels"]
    print("Construct labels match source files")
else:
    print("Raw Atlas PDB check skipped (optional data/atlas directory absent)")
