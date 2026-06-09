"""
Modelling for MLProject CI Pipeline
Heart Failure Prediction - Binary Classification
Nama: haidar_aditya_baran_J3OD
"""

import pandas as pd
import numpy as np
import argparse
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, log_loss
)
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    # Load data
    train_df = pd.read_csv("heart_failure_preprocessing_train.csv")
    test_df = pd.read_csv("heart_failure_preprocessing_test.csv")

    X_train = train_df.drop("DEATH_EVENT", axis=1)
    y_train = train_df["DEATH_EVENT"]
    X_test = test_df.drop("DEATH_EVENT", axis=1)
    y_test = test_df["DEATH_EVENT"]

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    with mlflow.start_run():
        # Train
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state
        )
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        auc = roc_auc_score(y_test, y_prob)

        # Log params
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("random_state", args.random_state)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision_weighted", prec)
        mlflow.log_metric("recall_weighted", rec)
        mlflow.log_metric("f1_weighted", f1)
        mlflow.log_metric("roc_auc", auc)

        # Log model
        signature = infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(model, "model", signature=signature)

        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        cm_path = "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        mlflow.log_artifact(cm_path)
        os.remove(cm_path)

        # Log classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        report_path = "classification_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(report_path)
        os.remove(report_path)

        # Tags
        mlflow.set_tag("student", "haidar_aditya_baran_J3OD")
        mlflow.set_tag("dataset", "heart_failure")
        mlflow.set_tag("pipeline", "CI")

        print(f"\nResults:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall: {rec:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  ROC AUC: {auc:.4f}")
        print(f"  Run ID: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    main()
