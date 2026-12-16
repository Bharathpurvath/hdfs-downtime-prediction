# Predicting system downtime from logs

A rebuild of a 2023 data-science internship project, done on a public dataset with the
numbers recorded this time. It asks one question: **can a machine tell from a block of
Hadoop log lines that the write is going to fail, before it fails?**

Everything here is new work on public data. It does not use, and does not claim, the
company data or results from the 2023 internship.

- Dataset: **HDFS_v1** from Loghub, the labelled Hadoop log set used across the
  log-anomaly literature.
- Result: on 57,507 held-out block traces, a gradient-boosting model over per-block log
  event counts catches **all 1,684 failures with 11 false alarms** (precision 0.994,
  recall 1.000, F1 0.997) when it sees the whole trace.
- The interesting number: when the model is allowed to see **only the first 20 log lines**
  of each trace, it still catches **1,389 of 1,684 failures (82.5%) with 22 false alarms**
  (precision 0.984, F1 0.898).

## The data

| | |
|---|---|
| Source | HDFS_v1, [Loghub](https://github.com/logpai/loghub) (LogPAI) |
| Original distribution | Zenodo record 8196385, `HDFS_v1.zip` (186.6 MB) |
| What was used here | block-level mirror of the same data, Hugging Face dataset `shawhin/HDFS_v1_blocks` (211 MB, 5 parquet files) |
| Verified counts | 575,061 block traces, 16,838 anomalous (2.93%), 11,175,629 log lines |
| Splits | train 460,048 / dev 57,506 / test 57,507, as published |
| Licence | free for research or academic work, with attribution to the Loghub repository and citation of the Loghub paper (Zhu et al., ISSRE 2023). The dataset derives from Xu et al., "Detecting Large-Scale System Problems by Mining Console Logs", SOSP 2009 |

`src/download_data.py` downloads the mirror and **checks those counts**. If they do not
match, it stops: a different file is not HDFS_v1.

Each row is one block trace: every log line that mentions one HDFS block id, plus a label
saying whether that block's write ended in a failure. The task is exactly the one in the
literature: given the trace, call the failure.

## Method

1. **Parse.** Split each log line into component and message, then replace numbers, block
   ids, IP addresses, hex values and paths with placeholders. `INFO dfs.FSDataset |
   Unexpected error trying to delete block blk_-123` becomes `INFO dfs.FSDataset |
   Unexpected error trying to delete block <BLOCK>`. That string is a *template*.
2. **Count.** For each block, count how often each template appears in its trace. 54
   distinct templates appear; 31 are kept (seen in at least 20 blocks). That is the
   feature vector: 31 numbers per block.
3. **Two variants.** `full` uses the whole trace. `early` uses only the first 20 lines,
   which is the version that can actually warn you in advance.
4. **Baselines.** Always-normal (what a naive system does), and a one-template rule: flag
   a block if it contains a template that never appears in a normal training block.
5. **Models.** Logistic regression, histogram gradient boosting, random forest. All class-
   weighted, because failures are 2.9% of blocks.
6. **Evaluation.** Thresholds picked on the dev split (max F1), then applied unchanged to
   test. Reported: precision, recall, F1, PR-AUC, ROC-AUC, false alarms, alerts per 1,000
   blocks. Accuracy is reported only to show why it is the wrong metric here.

## Results (test split, 57,507 traces, 1,684 failures)

Whole trace:

| Model | Precision | Recall | F1 | False alarms | PR-AUC |
|---|---|---|---|---|---|
| Always normal | 0.000 | 0.000 | 0.000 | 0 | 0.029 (accuracy 0.971) |
| One-template rule | 1.000 | 0.221 | 0.362 | 0 | 0.244 |
| Logistic regression | 0.955 | 0.999 | 0.977 | 79 | 0.981 |
| Random forest | 0.968 | 0.971 | 0.970 | 54 | 0.991 |
| **Gradient boosting** | **0.994** | **1.000** | **0.997** | **11** | **0.9999** |

First 20 log lines only:

| Model | Precision | Recall | F1 | Caught | False alarms | PR-AUC |
|---|---|---|---|---|---|---|
| One-template rule | 1.000 | 0.444 | 0.615 | 748 | 0 | 0.461 |
| Logistic regression | 0.980 | 0.825 | 0.896 | 1,390 | 28 | 0.901 |
| Random forest | 0.887 | 0.882 | 0.885 | 1,486 | 189 | 0.858 |
| **Gradient boosting** | **0.984** | **0.825** | **0.898** | **1,389** | **22** | **0.907** |

The single strongest signal in the data is a warning that reads
`WARN dfs.FSDataset | Unexpected error trying to delete block <BLOCK>`. It appears in
5,345 blocks, and 95.9% of those blocks failed. That is the kind of thing the model is
learning, and it is visible to a person reading the log too.

Figures: `figures/template_signal.png` (which events come with failure),
`figures/pr_curve_full.png` and `figures/pr_curve_early.png` (precision vs recall for every
model), `figures/confusion_full.png`, `figures/confusion_early.png`.

## In plain words

Hadoop writes files in blocks, and it writes a line of text to a log every time it does
something with a block: start receiving it, copy it to another machine, finish it, or hit an
error. Some block writes end in failure. The question this project asks is whether you can
tell from the log lines alone, before the write finishes, that this one is going to fail.

The approach is deliberately simple and is the standard one in this field. Every log line is
stripped of the parts that change each time (block ids, IP addresses, numbers, file paths)
so that thousands of lines collapse into a few dozen message types. Each block then becomes
a row of counts: how many times each message type appeared in its trace. A classifier learns
which combinations of counts come with failure.

The result depends on how much of the log you allow the model to see. Given the whole trace,
the model is close to perfect: it caught all 1,684 failing blocks in the test set and raised
only 11 false alarms out of 57,507. Given only the first 20 lines, it caught 82.5% of them
with 22 false alarms. That second number is the honest one for a warning system, because it
is the only version where the model is guessing before the outcome is already in the log.

What this shows and what it does not: the model learns real, readable signals, and one
warning line alone is a strong predictor. But it learns them from one system's logs, in a
benchmark where traces from the same jobs can appear in both training and test data, so the
near-perfect number is a ceiling, not a promise. On a new system the same method would need
retraining on that system's own logs, and the honest expectation is well below 0.99.

## Layout

```
data/          downloaded parquet (not committed), chunk matrices, features, templates.csv
src/download_data.py    download + verify the dataset
src/parse_chunks.py     parse one parquet file into a sparse template-count matrix
src/merge_features.py   merge chunks into one matrix per variant, keep templates >= 20 blocks
src/train_evaluate.py   baselines, models, metrics, PR and confusion figures
src/make_figures.py     the "which events come with failure" chart
results/       metrics_full.json, metrics_early.json, test predictions
figures/       the four charts
```

## Run it

```bash
python -m pip install -r requirements.txt
python src/download_data.py                      # ~211 MB, verifies the counts
for f in train-00000-of-00003 train-00001-of-00003 train-00002-of-00003 \
         dev-00000-of-00001 test-00000-of-00001; do
  python src/parse_chunks.py data/$f.parquet
  python src/parse_chunks.py data/$f.parquet --early
done
python src/merge_features.py
python src/train_evaluate.py full
python src/train_evaluate.py early
python src/make_figures.py
```

Written for Python 3.10 with the versions in `requirements.txt` (pandas 2.3.3,
scikit-learn 1.7.2, pyarrow 25.0.1). The whole pipeline runs in about four minutes on one
CPU core and needs about 1 GB of memory; the model fits take under a minute each.

## Limits

- Whole-trace results are detection, not prediction: the failure evidence is often already
  in the trace. The first-20-lines variant is the predictive one and should be quoted as
  such.
- The published split is random over traces, so traces from the same job or time window can
  sit in both train and test. That flatters every model here, including the baselines.
- Labels are per block trace and were assigned by hand-written rules, so they mark "this
  trace contains an anomaly", not "this block failed at 14:32".
- One system, one workload. Nothing here transfers to another system without retraining.
- Template extraction is a small hand-written normaliser, not a learned parser; a different
  normaliser would produce a different (probably similar) feature set.
