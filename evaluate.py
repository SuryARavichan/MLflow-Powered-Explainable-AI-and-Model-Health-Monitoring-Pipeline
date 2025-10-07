import pandas as pd
import joblib
import os
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, confusion_matrix
import numpy as np


MODEL_DIR = "artifacts/models"
DATA_DIR = "data"
EVAL_DIR = "artifacts/eval"


def evaluate_local(model_path=None):
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "xgb_model.joblib")
    model = joblib.load(model_path)
    X_test = pd.read_csv(os.path.join(DATA_DIR, "test_sample.csv"))
    y_test = pd.read_csv(os.path.join(DATA_DIR, "test_sample_target.csv"), squeeze=True)

    
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs>0.5).astype(int)

    auc = roc_auc_score(y_test, probs)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)   
    rec = recall_score(y_test, preds)
    cm = confusion_matrix(y_test, preds).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    os.makedirs(EVAL_DIR, exist_ok=True)
    report = {
        "auc": float(auc),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "confusion_matrix": cm
    }
    import json
    with open(os.path.join(EVAL_DIR, "eval_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("Saved evaluation metrics to", os.path.join(EVAL_DIR, "eval_metrics.json"))
    return report

if __name__ == "__main__":
    print(evaluate_local())
