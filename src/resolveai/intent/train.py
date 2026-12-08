"""Phase 1 - intent classification on BANKING77 (77 intents).

Two approaches, both scored on the official 3,080-query test split:

* TF-IDF (word 1-2 grams + character 3-5 grams) + logistic regression
* Sentence embeddings (all-MiniLM-L6-v2) + logistic regression

Hyper-parameters are picked on a stratified 10% validation slice of the
training data; the test split is used once. We also measure accuracy versus
confidence, which the agent uses later to decide when to escalate.
"""

from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from resolveai import config
from resolveai.data import download
from resolveai.intent.model import EmbeddingClassifier

log = logging.getLogger(__name__)


def tfidf_pipeline(C: float) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                 sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats),
                     ("clf", LogisticRegression(C=C, max_iter=3000))])


def _metrics(y_true, proba, classes) -> dict:
    pred = classes[proba.argmax(1)]
    conf = proba.max(1)
    correct = pred == np.asarray(y_true)
    by_conf = []
    for thr in (0.0, 0.3, 0.5, 0.7, 0.9):
        keep = conf >= thr
        by_conf.append({"min_confidence": thr, "coverage": float(keep.mean()),
                        "accuracy": float(correct[keep].mean()) if keep.any() else None})
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "accuracy_by_confidence": by_conf,
    }


def _top_confusions(y_true, pred, k=8) -> list[dict]:
    labels = sorted(set(y_true))
    arr = confusion_matrix(y_true, pred, labels=labels)
    np.fill_diagonal(arr, 0)
    cm = pd.DataFrame(arr, index=labels, columns=labels)
    pairs = cm.stack().sort_values(ascending=False).head(k)
    return [{"true": t, "predicted": p, "count": int(c)} for (t, p), c in pairs.items()]


def run() -> dict:
    config.ensure_dirs()
    data = download.banking77()
    train_full, test = data["train"], data["test"]
    train, val = train_test_split(train_full, test_size=0.1, stratify=train_full["intent"],
                                  random_state=config.RANDOM_STATE)
    results: dict[str, dict] = {}

    # --- TF-IDF ---------------------------------------------------------------------
    best_C, best_acc = None, -1
    for C in (5.0, 20.0, 50.0):
        acc = accuracy_score(val["intent"],
                             tfidf_pipeline(C).fit(train["text"], train["intent"]).predict(val["text"]))
        log.info("tfidf C=%-5s val acc %.4f", C, acc)
        if acc > best_acc:
            best_C, best_acc = C, acc
    t0 = time.perf_counter()
    tfidf = tfidf_pipeline(best_C).fit(train_full["text"], train_full["intent"])
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = tfidf.predict_proba(test["text"])
    infer_ms = (time.perf_counter() - t0) / len(test) * 1000
    results["tfidf_logreg"] = {"C": best_C, "val_accuracy": best_acc, **_metrics(test["intent"], p, tfidf.classes_),
                               "train_seconds": round(train_s, 1), "ms_per_query": round(infer_ms, 3)}
    tfidf_pred = tfidf.classes_[p.argmax(1)]

    # --- Embeddings -----------------------------------------------------------------
    emb = EmbeddingClassifier()
    t0 = time.perf_counter()
    X_tr, X_val = emb.encode(train["text"]), emb.encode(val["text"])
    best_C, best_acc = None, -1
    for C in (1.0, 10.0, 50.0):
        acc = accuracy_score(val["intent"],
                             LogisticRegression(C=C, max_iter=3000).fit(X_tr, train["intent"]).predict(X_val))
        log.info("embed C=%-5s val acc %.4f", C, acc)
        if acc > best_acc:
            best_C, best_acc = C, acc
    emb = EmbeddingClassifier(C=best_C)
    emb.fit_embeddings(np.vstack([X_tr, X_val]), pd.concat([train["intent"], val["intent"]]))
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_emb = emb.predict_proba(test["text"])
    infer_ms = (time.perf_counter() - t0) / len(test) * 1000
    results["embedding_logreg"] = {"encoder": emb.model_name, "C": best_C, "val_accuracy": best_acc,
                                   **_metrics(test["intent"], p_emb, emb.classes_),
                                   "train_seconds": round(train_s, 1), "ms_per_query": round(infer_ms, 3)}
    emb_pred = emb.classes_[p_emb.argmax(1)]

    best = max(results, key=lambda k: results[k]["val_accuracy"])
    model = tfidf if best == "tfidf_logreg" else emb
    joblib.dump({"model": model, "kind": best}, config.ARTIFACTS_DIR / "intent_model.joblib")
    out = {
        "dataset": {"train": len(train_full), "test": len(test), "intents": int(train_full["intent"].nunique())},
        "selected_model": best,
        "selection_metric": "validation accuracy (10% stratified slice of train)",
        "models": results,
        "top_confusions": _top_confusions(test["intent"], tfidf_pred if best == "tfidf_logreg" else emb_pred),
    }
    (config.REPORTS_DIR / "intent_metrics.json").write_text(json.dumps(out, indent=2))
    for name, r in results.items():
        log.info("%-18s test acc %.4f  macro-F1 %.4f  (%.2f ms/query)", name, r["accuracy"],
                 r["macro_f1"], r["ms_per_query"])
    log.info("selected: %s", best)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
