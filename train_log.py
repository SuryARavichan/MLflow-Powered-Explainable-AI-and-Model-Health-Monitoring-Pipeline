import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
import pandas as od
import numpy as np
import os
from utils import set_seed, ensure_dir

MODEL_DIR = "artifacts/models"
DATA_DIR = "data"

def train_log(random_seed=42, test_size=0.2):
    set_seed(random_seed)
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed, stratify=y)

    
    ensure_dir(DATA_DIR)
    X_test.reset_index(drop=True, inplace=True)
    X_test.to_csv(os.path.join(DATA_DIR, "test_sample_csv"), index=False)
    y_test.reset_index(drop=True, inplace=True)
    y_test.to_csv(os.path.join(DATA_DIR, "test_sample_target_csv"), index=False)


    with mlflow.start_run(run_name="xgb_breast_cancer_codefirst"):
        params = {"n_estimators": 100, "use_label_encoder": False, "eval_metric": "logloss", "random_state": random_seed}
        mlflow.log_params(params)
        model = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=random_seed)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs > 0.5).astype(int) 

        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_tesy, preds)
        rec = recall_score(y_test, preds)

        mlflow.log_metrics({"auc": auc, "accuracy": acc, "precision": prec, "recall": rec})
        mlflow.sklearn.log_model(model, artifact_path="xgb_model")
        ensure_dir(MODEL_DIR)

        mlflow.sklearn.save_model(model, MODEL_DIR)
        print(f"Model saved in run {mlflow.active_run().info.run_id}")
        print(f"Model also saved to {MODEL_DIR}")
        print(f"Test AUC: {auc}, Accuracy: {acc}, Precision: {prec}, Recall: {rec}")
        return model
    
if __name__ == "__main__":
    train_log()     


    