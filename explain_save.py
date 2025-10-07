# explain_and_save.py
import mlflow
import mlflow.sklearn
import pandas as pd
import shap
import os
import numpy as np
from utils import ensure_dir, save_pickle, set_seed
import matplotlib.pyplot as plt

ARTIFACT_DIR = "artifacts/explain"
DATA_DIR = "data"

def compute_and_save_shap():
    set_seed(42)
    # Load latest run model from mlflow (simple approach: take most recent run in experiment 0)
    client = mlflow.tracking.MlflowClient()
    exps = client.list_experiments()
    # find default experiment id 0 or pick the first non-empty
    exp_id = "0"
    runs = client.search_runs(experiment_ids=[exp_id], order_by=["attributes.start_time DESC"], max_results=5)
    if not runs:
        raise RuntimeError("No MLflow runs found. Run train_and_log.py first.")
    run = runs[0]
    model_uri = f"runs:/{run.info.run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)

    X_test = pd.read_csv(os.path.join(DATA_DIR, "test_sample.csv"))
    ensure_dir(ARTIFACT_DIR)

    # Use TreeExplainer for tree-based models
    explainer = shap.Explainer(model)
    shap_values = explainer(X_test)

    # Save shap values and baseline
    shap_obj = {"values": shap_values.values, "base_values": shap_values.base_values, "data": X_test}
    save_pickle(shap_obj, os.path.join(ARTIFACT_DIR, "shap_values.joblib"))

    # Global summary plot (bar)
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "shap_summary_bar.png"), dpi=150)
    plt.close()

    # Summary dot plot
    plt.figure(figsize=(10,6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "shap_summary_dot.png"), dpi=150)
    plt.close()

    # Save first 5 local force plots as PNG (using waterfall plot fallback)
    for i in range(min(5, X_test.shape[0])):
        plt.figure(figsize=(8,4))
        shap.plots.waterfall(shap.Explanation(values=shap_values.values[i], base_values=shap_values.base_values[i], data=X_test.iloc[i]), show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(ARTIFACT_DIR, f"shap_local_{i}.png"), dpi=150)
        plt.close()

    print("Saved SHAP artifacts to", ARTIFACT_DIR)

if __name__ == "__main__":
    compute_and_save_shap()
