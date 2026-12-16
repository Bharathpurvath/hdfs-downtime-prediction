"""Merge the per-file sparse chunks into one matrix per variant.

Keeps only templates that appear in at least MIN_BLOCKS block traces (measured on
full traces) so that both variants share one, comparable column space.

Run: python src/merge_features.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ORDER = ["train-00000-of-00003", "train-00001-of-00003", "train-00002-of-00003",
         "dev-00000-of-00001", "test-00000-of-00001"]
MIN_BLOCKS = 20


def load_chunk(path: Path) -> csr_matrix:
    z = np.load(path)
    return csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))


def chunk_json(sub: str, name: str, early: bool) -> dict:
    suffix = "_early" if early else ""
    return json.loads((DATA / sub / f"{name}{suffix}.json").read_text())


def main() -> None:
    vocab: list[str] = []
    seen: set[str] = set()
    for name in ORDER:
        for t in chunk_json("chunks", name, False)["templates"]:
            if t not in seen:
                seen.add(t)
                vocab.append(t)
    pos = {t: i for i, t in enumerate(vocab)}

    blocks = np.zeros(len(vocab), dtype=np.int64)
    anoms = np.zeros(len(vocab), dtype=np.int64)
    for name in ORDER:
        m = chunk_json("chunks", name, False)
        for t, b, a in zip(m["templates"], m["blocks_per_template"], m["anomalous_blocks_per_template"]):
            blocks[pos[t]] += b
            anoms[pos[t]] += a

    keep = sorted([i for i, b in enumerate(blocks) if b >= MIN_BLOCKS], key=lambda i: vocab[i])
    global_col = {vi: gi for gi, vi in enumerate(keep)}
    print(f"templates seen: {len(vocab)}   kept (>= {MIN_BLOCKS} blocks): {len(keep)}")

    metas = []
    for variant, sub, early in (("full", "chunks", False), ("early", "chunks_early", True)):
        mats = []
        for name in ORDER:
            suffix = "_early" if early else ""
            X = load_chunk(DATA / sub / f"{name}{suffix}.npz")
            cmap = np.full(X.shape[1], -1, dtype=np.int64)
            for j, t in enumerate(chunk_json(sub, name, early)["templates"]):
                gi = global_col.get(pos[t])
                if gi is not None:
                    cmap[j] = gi
            rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
            cols = cmap[X.indices]
            mask = cols >= 0
            M = csr_matrix((X.data[mask], (rows[mask], cols[mask])), shape=(X.shape[0], len(keep)))
            M.sort_indices()
            mats.append(M)
            if not early:
                metas.append(pd.read_parquet(DATA / sub / f"{name}.meta.parquet"))
        Xall = vstack(mats).tocsr()
        np.savez_compressed(DATA / f"features_{variant}.npz", data=Xall.data,
                            indices=Xall.indices, indptr=Xall.indptr, shape=np.array(Xall.shape))
        print(f"{variant}: matrix {Xall.shape} nnz={Xall.nnz:,}")

    meta = pd.concat(metas, ignore_index=True)
    meta.to_parquet(DATA / "meta.parquet", index=False)
    tmpl = pd.DataFrame({
        "template": [vocab[i] for i in keep],
        "blocks": [int(blocks[i]) for i in keep],
        "anomalous_blocks": [int(anoms[i]) for i in keep],
    })
    tmpl["share_of_blocks"] = tmpl.blocks / len(meta)
    tmpl["anomaly_rate_when_present"] = tmpl.anomalous_blocks / tmpl.blocks
    tmpl.to_csv(DATA / "templates.csv", index=False)
    print(f"meta rows {len(meta):,}  anomalies {int(meta.label.sum()):,}")
    print(f"splits: {meta.groupby('split').size().to_dict()}")
    print(f"anomalies by split: {meta.groupby('split').label.sum().to_dict()}")


if __name__ == "__main__":
    main()
