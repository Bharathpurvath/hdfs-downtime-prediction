"""Download HDFS_v1 block traces and check they are the real benchmark.

The dataset is HDFS_v1 from Loghub (https://github.com/logpai/loghub), the
labelled Hadoop log set used in the log-anomaly literature. The original files
are distributed through Zenodo (record 8196385, file HDFS_v1.zip). This script
pulls a block-level mirror of the same data from the Hugging Face dataset
shawhin/HDFS_v1_blocks, then verifies the counts against the published
statistics: 575,061 block traces, 16,838 of them anomalous (2.93%).

If the numbers do not match, stop: you are not looking at HDFS_v1.

Run: python src/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASE = "https://huggingface.co/datasets/shawhin/HDFS_v1_blocks/resolve/main/data"
FILES = [
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
    "dev-00000-of-00001.parquet",
    "test-00000-of-00001.parquet",
]
EXPECTED_BLOCKS = 575_061
EXPECTED_ANOMALIES = 16_838


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        out = DATA / name
        if out.exists() and out.stat().st_size > 1_000_000:
            print(f"have {name} ({out.stat().st_size/1e6:.1f} MB)")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(f"{BASE}/{name}", out)
        print(f"  {out.stat().st_size/1e6:.1f} MB")

    blocks = anomalies = 0
    for name in FILES:
        t = pq.read_table(DATA / name, columns=["label"])
        blocks += t.num_rows
        anomalies += int(pd.Series(t.column("label").to_numpy()).sum())
    print(f"blocks={blocks:,} anomalies={anomalies:,} ({anomalies/blocks:.2%})")
    if blocks != EXPECTED_BLOCKS or anomalies != EXPECTED_ANOMALIES:
        sys.exit("counts do not match the published HDFS_v1 statistics - do not use this data")
    print("counts match the published HDFS_v1 statistics")


if __name__ == "__main__":
    main()
