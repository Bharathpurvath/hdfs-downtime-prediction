"""Train and evaluate block-failure predictors on the HDFS_v1 features.

Usage: python src/train_evaluate.py full|early

Two experiments, same models:
  full   - the whole block trace (the standard benchmark setting)
  early  - only the first 20 log lines of the trace (early warning)

Models: always-normal baseline, a single-template rule baseline, logistic
regression, histogram gradient boosting, random forest. Failures are 2.9% of
blocks, so accuracy is reported only to show why it is useless here. Decisions
are made on precision, recall, F1 and PR-AUC, plus alerts per 1,000 blocks.

Thresholds: 0.5, and the threshold that maximises F1 on the dev split, applied
unchanged to the test split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
FPR_BUDGET = 0.01


def load(variant: str):
    z = np.load(DATA / f"features_{variant}.npz")
    X = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    X = np.asarray(X.todense(), dtype=np.float32)
    meta = pd.read_parquet(DATA / "meta.parquet")
    return X, meta


def metrics_at(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alerts_per_1000_blocks": float(1000 * (tp + fp) / len(y)),
        "share_of_normal_flagged": float(fp / max(1, (y == 0).sum())),
    }


def dev_threshold(y_dev, score_dev):
    """Threshold that maximises F1 on the dev split. Tuned on dev, applied to test."""
    p, r, t = precision_recall_curve(y_dev, score_dev)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(t[min(int(np.argmax(f1)), len(t) - 1)])


def main(variant: str) -> None:
    X, meta = load(variant)
    tr = (meta.split == "train").to_numpy()
    dv = (meta.split == "dev").to_numpy()
    te = (meta.split == "test").to_numpy()
    y = meta.label.to_numpy()
    Xtr, Xdv, Xte = X[tr], X[dv], X[te]
    ytr, ydv, yte = y[tr], y[dv], y[te]
    tmpl = pd.read_csv(DATA / "templates.csv")
    res = {"variant": variant, "n_train": int(tr.sum()), "n_dev": int(dv.sum()),
           "n_test": int(te.sum()), "anomaly_rate_test": float(yte.mean()),
           "n_features": int(X.shape[1]), "models": {}, "pr_curves": {}}

    res["models"]["always_normal"] = {
        "accuracy": float((yte == 0).mean()), "precision": 0.0, "recall": 0.0, "f1": 0.0,
        "note": "predicts normal for every block: high accuracy, catches no failure",
    }

    normal_train = Xtr[ytr == 0].sum(axis=0)
    suspicious = np.where(normal_train == 0)[0]
    rule = lambda M: (M[:, suspicious].sum(axis=1) > 0).astype(float)
    s_rule_dv, s_rule_te = rule(Xdv), rule(Xte)
    res["models"]["template_rule"] = metrics_at(yte, s_rule_te, 0.5)
    res["models"]["template_rule"].update({
        "accuracy": float((s_rule_te == yte).mean()),
        "pr_auc": float(average_precision_score(yte, s_rule_te)),
        "roc_auc": float(roc_auc_score(yte, s_rule_te)),
        "templates_used": [tmpl.template[i] for i in suspicious],
    })

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                            random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                                                class_weight="balanced_subsample", n_jobs=1,
                                                random_state=0),
    }
    scores = {"template_rule": (s_rule_dv, s_rule_te)}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        sdv = model.predict_proba(Xdv)[:, 1]
        ste = model.predict_proba(Xte)[:, 1]
        scores[name] = (sdv, ste)
        entry = {
            "at_0.5": metrics_at(yte, ste, 0.5),
            "at_dev_best_f1": metrics_at(yte, ste, dev_threshold(ydv, sdv)),
            "pr_auc": float(average_precision_score(yte, ste)),
            "roc_auc": float(roc_auc_score(yte, ste)),
            "accuracy_at_0.5": float(((ste >= 0.5).astype(int) == yte).mean()),
        }
        if name == "random_forest":
            imp = np.asarray(model.feature_importances_)
            top = np.argsort(imp)[::-1][:8]
            entry["top_templates"] = [
                {"template": tmpl.template[i], "importance": float(imp[i]),
                 "blocks": int(tmpl.blocks[i]),
                 "anomaly_rate_when_present": float(tmpl.anomaly_rate_when_present[i])}
                for i in top
            ]
        res["models"][name] = entry

    for name, (_, ste) in scores.items():
        p, r, _ = precision_recall_curve(yte, ste)
        res["pr_curves"][name] = {"precision": p[::25].tolist(), "recall": r[::25].tolist()}

    best = max(models, key=lambda n: res["models"][n]["pr_auc"])
    res["best_model"] = best
    ste = scores[best][1]
    m = res["models"][best]["at_dev_best_f1"]
    pd.DataFrame({"block_id": meta.block_id[te].to_numpy(), "label": yte, "score": ste,
                  "pred": (ste >= m["threshold"]).astype(int)}).to_csv(
        RES / f"test_predictions_{variant}.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name in ("template_rule", "logistic_regression", "gradient_boosting", "random_forest"):
        p, r, _ = precision_recall_curve(yte, scores[name][1])
        ax.plot(r, p, label=name.replace("_", " "))
    ax.axhline(yte.mean(), ls=":", c="grey", lw=1)
    ax.text(0.02, yte.mean() + 0.02, f"random guessing ({yte.mean():.1%} failures)", fontsize=8, c="grey")
    ax.scatter([m["recall"]], [m["precision"]], s=45, zorder=5, c="k")
    ax.annotate(f"operating point\nprecision {m['precision']:.2f} / recall {m['recall']:.2f}",
                (m["recall"], m["precision"]), textcoords="offset points", xytext=(-14, -34),
                ha="right", fontsize=8)
    ax.set_xlabel("recall (share of failing blocks caught)")
    ax.set_ylabel("precision (share of alerts that were real)")
    ax.set_title(f"HDFS block-failure prediction, {variant} traces")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / f"pr_curve_{variant}.png", dpi=160); plt.close(fig)

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks([0, 1], ["predicted normal", "predicted failure"])
    ax.set_yticks([0, 1], ["actually normal", "actually failing"])
    ax.set_title(f"{best.replace('_', ' ')}, {variant} traces\nat the dev-tuned threshold", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"confusion_{variant}.png", dpi=160); plt.close(fig)

    (RES / f"metrics_{variant}.json").write_text(json.dumps(res, indent=2))

    print(f"\n== {variant} traces (test n={res['n_test']:,}, failures {res['anomaly_rate_test']:.2%})")
    print(f"  always_normal        accuracy {res['models']['always_normal']['accuracy']:.4f}  recall 0.000")
    for name, mm in res["models"].items():
        if name == "always_normal":
            continue
        a, b = mm.get("at_0.5"), mm.get("at_dev_best_f1")
        head = f"  {name:20s} PR-AUC {mm['pr_auc']:.4f}"
        if "roc_auc" in mm:
            head += f" ROC-AUC {mm['roc_auc']:.4f}"
        if a:
            head += f" | @0.5 P {a['precision']:.3f} R {a['recall']:.3f}"
            head += f" | @devF1 P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f} alerts/1k {b['alerts_per_1000_blocks']:.1f}"
        else:
            head += f" | P {mm['precision']:.3f} R {mm['recall']:.3f} F1 {mm['f1']:.3f} alerts/1k {mm['alerts_per_1000_blocks']:.1f}"
        print(head)
    print(f"  best model: {best}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
