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
BASE = "https://huggingface.co/datasets/shawhin/HDFS_v1_blo
