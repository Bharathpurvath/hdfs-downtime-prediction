"""Parse one HDFS_v1 parquet chunk into a sparse template-count matrix.

Usage: python src/parse_chunks.py data/test-00000-of-00001.parquet [--early]

--early keeps only the first 20 lines of each block trace, which turns the task
into early warning: can the failure be called before the trace has finished.

Writes data/chunks/<name>.npz  (CSR: rows=blocks, cols=templates for that chunk)
       data/chunks/<name>.meta.parquet (block_id, split, label, n_lines, n_templates)
       data/chunks/<name>.json  (template strings in column order + per-template counts)

Memory-frugal on purpose: the whole dataset is 11.2M log lines and this box has 1 GB.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "chunks"
EARLY = 20

COMBINED = re.compile(r"blk_-?\d+|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?|0x[0-9a-fA-F]+|/[^\s,;)]*|\d+")


def _repl(m: re.Match) -> str:
    s = m.group(0)
    if s.startswith("blk"):
        return "<BLOCK>"
    if s.startswith("0x"):
        return "<HEX>"
    if s.startswith("/"):
        return "<PATH>"
    if s.count(".") == 3:
        return "<IP>"
    return "<NUM>"


def template_of(line: str) -> str:
    head, sep, msg = line.partition(":")
    if not sep:
        return "unknown | " + line.strip()
    # head looks like "081110 215858 15494 INFO dfs.DataNode$DataXceiver"
    parts = head.split()
    component = parts[4] if len(parts) >= 5 else head.strip()
    msg = COMBINED.sub(_repl, msg)
    return component + " | " + " ".join(msg.split())


def main(path_str: str, early: bool = False) -> None:
    path = Path(path_str)
    global OUT
    if early:
        OUT = ROOT / "data" / "chunks_early"
    split = path.name.split("-")[0]
    OUT.mkdir(parents=True, exist_ok=True)

    vocab: dict[str, int] = {}
    indptr = [0]
    indices: list[int] = []
    data: list[int] = []
    block_ids: list[str] = []
    labels: list[int] = []
    n_lines_list: list[int] = []
    tmpl_blocks: list[int] = []
    tmpl_anom: list[int] = []

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=20000, columns=["block_id", "text", "label"]):
        df = batch.to_pandas()
        for block_id, text, label in zip(df.block_id, df.text, df.label):
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if early:
                lines = lines[:EARLY]
            counts: dict[int, int] = {}
            for ln in lines:
                t = template_of(ln)
                tid = vocab.get(t)
                if tid is None:
                    tid = len(vocab)
                    vocab[t] = tid
                    tmpl_blocks.append(0)
                    tmpl_anom.append(0)
                counts[tid] = counts.get(tid, 0) + 1
            lab = int(label)
            for tid, c in counts.items():
                indices.append(tid)
                data.append(c)
                tmpl_blocks[tid] += 1
                if lab == 1:
                    tmpl_anom[tid] += 1
            indptr.append(len(indices))
            block_ids.append(block_id)
            labels.append(lab)
            n_lines_list.append(len(lines))

    X = csr_matrix(
        (np.asarray(data, dtype=np.int32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
        shape=(len(block_ids), len(vocab)),
    )
    name = path.stem + ("_early" if early else "")
    np.savez_compressed(OUT / f"{name}.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape))
    meta = pd.DataFrame(
        {
            "block_id": block_ids,
            "split": split,
            "label": np.asarray(labels, dtype=np.int8),
            "n_lines": np.asarray(n_lines_list, dtype=np.int32),
            "n_templates": np.diff(X.indptr),
        }
    )
    meta.to_parquet(OUT / f"{name}.meta.parquet", index=False)
    (OUT / f"{name}.json").write_text(
        json.dumps(
            {
                "templates": list(vocab.keys()),
                "blocks_per_template": tmpl_blocks,
                "anomalous_blocks_per_template": tmpl_anom,
                "rows": int(X.shape[0]),
                "anomalies": int(sum(labels)),
            }
        )
    )
    print(f"{name}: rows={X.shape[0]:,} templates={X.shape[1]:,} nnz={X.nnz:,} anomalies={sum(labels):,}")


if __name__ == "__main__":
    main(sys.argv[1], early="--early" in sys.argv)
