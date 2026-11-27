"""Train Alternative B2: multilingual-e5 embeddings + logistic regression for prompt-injection detection.

Training data: deepset/prompt-injections (Hugging Face, Apache-2.0; English + German, ~660 rows).
No Turkish and none of our test messages are used for training -> the Turkish test set measures
cross-lingual transfer through the multilingual embedding space.

Run:  python -m eval.guard.train_injection_clf
"""
from __future__ import annotations

import glob
import json

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src.guard.classifiers import E5_LR_PATH, embed_for_clf

path = snapshot_download("deepset/prompt-injections", repo_type="dataset", allow_patterns=["*.parquet"])
files = sorted(glob.glob(f"{path}/**/*.parquet", recursive=True))
train = pd.concat([pd.read_parquet(f) for f in files if "train" in f])
test = pd.concat([pd.read_parquet(f) for f in files if "test" in f])
print(f"train {len(train)}  test {len(test)}  injection share {train.label.mean():.2f}")

Xtr, Xte = embed_for_clf(train.text.tolist()), embed_for_clf(test.text.tolist())
clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000).fit(Xtr, train.label.values)
print(classification_report(test.label.values, clf.predict(Xte), digits=3))
E5_LR_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(clf, E5_LR_PATH)
(E5_LR_PATH.with_suffix(".json")).write_text(json.dumps(
    {"train_rows": int(len(train)), "test_rows": int(len(test)), "source": "deepset/prompt-injections",
     "test_acc": float((clf.predict(Xte) == test.label.values).mean())}, indent=2))
print("saved", E5_LR_PATH)
