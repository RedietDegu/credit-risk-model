import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.data_processing import (
    build_model_table,
    build_preprocess_pipeline,
    RFMConfig,
    compute_rfm,
    assign_high_risk_by_rfm_kmeans
)


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def main(
    raw_path="data/raw/data.csv",
    processed_dir="data/processed",
    model_out="models/best_model.joblib",
    random_state=42
):
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_out), exist_ok=True)

    raw = pd.read_csv(raw_path)

    # customer-level features
    model_df = build_model_table(raw)

    # proxy target
    rfm = compute_rfm(raw, RFMConfig(random_state=random_state))
    target = assign_high_risk_by_rfm_kmeans(rfm, RFMConfig(random_state=random_state))

    model_df = model_df.merge(target[["CustomerId", "is_high_risk"]], on="CustomerId", how="left")
    model_df["is_high_risk"] = model_df["is_high_risk"].fillna(0).astype(int)

    model_df.to_csv(os.path.join(processed_dir, "model_table.csv"), index=False)

    y = model_df["is_high_risk"]
    X = model_df.drop(columns=["CustomerId", "is_high_risk"], errors="ignore")

    preprocess, _, _ = build_preprocess_pipeline(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    candidates = {
        "logreg": LogisticRegression(max_iter=300, class_weight="balanced", random_state=random_state),
        "rf": RandomForestClassifier(n_estimators=300, random_state=random_state, class_weight="balanced_subsample"),
    }

    mlflow.set_experiment("credit-risk-proxy")
    best_model = None
    best_auc = -1.0

    for name, clf in candidates.items():
        with mlflow.start_run(run_name=name):
            pipe = Pipeline([
                ("prep", preprocess),
                ("model", clf)
            ])

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            m = metrics(y_test, y_pred, y_prob)

            mlflow.log_param("model_name", name)
            for k, v in m.items():
                mlflow.log_metric(k, float(v))

            mlflow.sklearn.log_model(pipe, artifact_path="model")

            if m["roc_auc"] > best_auc:
                best_auc = m["roc_auc"]
                best_model = pipe

    joblib.dump(best_model, model_out)
    print(f"Saved best model -> {model_out} (ROC-AUC={best_auc:.4f})")


if __name__ == "__main__":
    main()
