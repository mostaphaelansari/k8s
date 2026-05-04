"""
=============================================================================
 Kubeflow Pipelines Local Tutorial -- Credit Card Fraud Detection
=============================================================================

This script demonstrates how to build and run a complete ML pipeline using
the Kubeflow Pipelines (KFP) SDK v2 in LOCAL mode -- no Kubernetes cluster
required.

Pipeline Steps:
  1. Data Ingestion     -> Generate synthetic credit card transaction data
  2. Feature Engineering -> Create fraud-relevant features
  3. Model Training      -> Train a Random Forest classifier
  4. Model Evaluation    -> Evaluate precision, recall, F1, accuracy

Usage:
  pip install -r requirements.txt
  python fraud_detection_pipeline.py
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics


# =============================================================================
# Step 1: Data Ingestion
# =============================================================================
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.2.3", "numpy==2.2.5", "scikit-learn==1.6.1"],
)
def ingest_data(
    n_samples: int,
    fraud_ratio: float,
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
):
    """
    Generate synthetic credit card transaction data.

    Creates a realistic dataset with features like transaction amount,
    time of day, merchant category, distance from home, and more.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    np.random.seed(42)
    print(f"[DATA] Generating {n_samples} synthetic transactions (fraud ratio: {fraud_ratio:.1%})...")

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # --- Legitimate transactions ---
    legit = pd.DataFrame({
        "amount": np.random.lognormal(mean=3.5, sigma=1.0, size=n_legit),
        "hour_of_day": np.random.choice(range(7, 23), size=n_legit),
        "day_of_week": np.random.randint(0, 7, size=n_legit),
        "merchant_category": np.random.choice(
            ["grocery", "gas", "restaurant", "online", "retail", "travel"],
            size=n_legit,
            p=[0.25, 0.15, 0.20, 0.20, 0.15, 0.05],
        ),
        "distance_from_home_km": np.abs(np.random.normal(5, 3, size=n_legit)),
        "transaction_count_last_24h": np.random.poisson(3, size=n_legit),
        "avg_amount_last_30d": np.random.lognormal(mean=3.5, sigma=0.5, size=n_legit),
        "is_international": np.random.choice([0, 1], size=n_legit, p=[0.95, 0.05]),
        "is_fraud": 0,
    })

    # --- Fraudulent transactions (different statistical profile) ---
    fraud = pd.DataFrame({
        "amount": np.random.lognormal(mean=5.5, sigma=1.5, size=n_fraud),
        "hour_of_day": np.random.choice(range(0, 6), size=n_fraud),
        "day_of_week": np.random.randint(0, 7, size=n_fraud),
        "merchant_category": np.random.choice(
            ["grocery", "gas", "restaurant", "online", "retail", "travel"],
            size=n_fraud,
            p=[0.05, 0.05, 0.05, 0.50, 0.15, 0.20],
        ),
        "distance_from_home_km": np.abs(np.random.normal(50, 30, size=n_fraud)),
        "transaction_count_last_24h": np.random.poisson(8, size=n_fraud),
        "avg_amount_last_30d": np.random.lognormal(mean=3.0, sigma=0.5, size=n_fraud),
        "is_international": np.random.choice([0, 1], size=n_fraud, p=[0.60, 0.40]),
        "is_fraud": 1,
    })

    data = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)

    train_df, test_df = train_test_split(data, test_size=0.2, random_state=42, stratify=data["is_fraud"])

    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

    print(f"   [OK] Training set: {len(train_df)} samples ({train_df['is_fraud'].sum()} fraud)")
    print(f"   [OK] Test set:     {len(test_df)} samples ({test_df['is_fraud'].sum()} fraud)")


# =============================================================================
# Step 2: Feature Engineering
# =============================================================================
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.2.3", "numpy==2.2.5"],
)
def engineer_features(
    train_input: Input[Dataset],
    test_input: Input[Dataset],
    train_processed: Output[Dataset],
    test_processed: Output[Dataset],
):
    """
    Create fraud-relevant features from raw transaction data.

    New features:
    - amount_to_avg_ratio: How unusual is this amount vs. the user's average?
    - is_night_transaction: Transactions between midnight and 6 AM
    - high_frequency_flag: More than 5 transactions in the last 24 hours
    - amount_log: Log-transformed amount for better model performance
    - risk_score: Composite risk indicator
    """
    import numpy as np
    import pandas as pd

    print("[FEATURES] Engineering features...")

    def process(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Encode merchant category
        merchant_map = {"grocery": 0, "gas": 1, "restaurant": 2, "online": 3, "retail": 4, "travel": 5}
        df["merchant_encoded"] = df["merchant_category"].map(merchant_map)

        # Amount ratio: current transaction vs. user's 30-day average
        df["amount_to_avg_ratio"] = df["amount"] / (df["avg_amount_last_30d"] + 1e-6)

        # Night transaction flag (00:00 - 06:00)
        df["is_night_transaction"] = (df["hour_of_day"] < 6).astype(int)

        # High-frequency flag
        df["high_frequency_flag"] = (df["transaction_count_last_24h"] > 5).astype(int)

        # Log-transformed amount
        df["amount_log"] = np.log1p(df["amount"])

        # Composite risk score
        df["risk_score"] = (
            df["amount_to_avg_ratio"] * 0.3
            + df["is_night_transaction"] * 0.2
            + df["high_frequency_flag"] * 0.2
            + df["is_international"] * 0.15
            + (df["distance_from_home_km"] / 100) * 0.15
        )

        # Weekend flag
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # Drop raw categorical column
        df = df.drop(columns=["merchant_category"])

        return df

    train_df = process(pd.read_csv(train_input.path))
    test_df = process(pd.read_csv(test_input.path))

    train_df.to_csv(train_processed.path, index=False)
    test_df.to_csv(test_processed.path, index=False)

    feature_cols = [c for c in train_df.columns if c != "is_fraud"]
    print(f"   [OK] Engineered {len(feature_cols)} features: {feature_cols}")


# =============================================================================
# Step 3: Model Training
# =============================================================================
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.2.3", "numpy==2.2.5", "scikit-learn==1.6.1"],
)
def train_model(
    train_dataset: Input[Dataset],
    n_estimators: int,
    max_depth: int,
    model_artifact: Output[Model],
):
    """
    Train a Random Forest classifier for fraud detection.

    Uses class_weight='balanced' to handle the imbalanced dataset.
    The trained model is serialized with pickle and saved as a KFP Model artifact.
    """
    import pickle

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    print(f"[TRAIN] Training Random Forest (n_estimators={n_estimators}, max_depth={max_depth})...")

    train_df = pd.read_csv(train_dataset.path)
    feature_cols = [c for c in train_df.columns if c != "is_fraud"]
    X_train = train_df[feature_cols].values
    y_train = train_df["is_fraud"].values

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Feature importance ranking
    importance = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\n   [IMPORTANCE] Top 5 Most Important Features:")
    for fname, score in importance[:5]:
        bar = "#" * int(score * 50)
        print(f"      {fname:30s} {score:.4f} {bar}")

    # Save model
    model_artifact.metadata["framework"] = "scikit-learn"
    model_artifact.metadata["algorithm"] = "RandomForest"
    model_artifact.metadata["n_estimators"] = n_estimators
    model_artifact.metadata["max_depth"] = max_depth

    with open(model_artifact.path, "wb") as f:
        pickle.dump({"model": model, "feature_cols": feature_cols}, f)

    print(f"\n   [OK] Model trained and saved to {model_artifact.path}")


# =============================================================================
# Step 4: Model Evaluation
# =============================================================================
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.2.3", "numpy==2.2.5", "scikit-learn==1.6.1"],
)
def evaluate_model(
    test_dataset: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[Metrics],
) -> float:
    """
    Evaluate the trained model on the hold-out test set.

    Reports: Accuracy, Precision, Recall, F1 Score, and AUC-ROC.
    Also logs a confusion matrix.
    """
    import pickle

    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    print("[EVAL] Evaluating model on test set...")

    # Load model
    with open(model_artifact.path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    # Load test data
    test_df = pd.read_csv(test_dataset.path)
    X_test = test_df[feature_cols].values
    y_test = test_df["is_fraud"].values

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc_roc = roc_auc_score(y_test, y_proba)

    # Log metrics to KFP
    metrics.log_metric("accuracy", round(accuracy, 4))
    metrics.log_metric("precision", round(precision, 4))
    metrics.log_metric("recall", round(recall, 4))
    metrics.log_metric("f1_score", round(f1, 4))
    metrics.log_metric("auc_roc", round(auc_roc, 4))

    # Print results
    cm = confusion_matrix(y_test, y_pred)
    print("\n" + "=" * 60)
    print("                  MODEL EVALUATION RESULTS")
    print("=" * 60)
    print(f"\n   Accuracy:   {accuracy:.4f}")
    print(f"   Precision:  {precision:.4f}")
    print(f"   Recall:     {recall:.4f}")
    print(f"   F1 Score:   {f1:.4f}")
    print(f"   AUC-ROC:    {auc_roc:.4f}")
    print(f"\n   Confusion Matrix:")
    print(f"      {'':15s} Predicted")
    print(f"      {'':15s} Legit   Fraud")
    print(f"      Actual Legit  {cm[0][0]:6d}  {cm[0][1]:6d}")
    print(f"      Actual Fraud  {cm[1][0]:6d}  {cm[1][1]:6d}")
    print("\n" + "=" * 60)
    print("\n   Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    return f1


# =============================================================================
# Pipeline Definition
# =============================================================================
@dsl.pipeline(
    name="credit-card-fraud-detection",
    description="End-to-end ML pipeline for credit card fraud detection. "
                "Generates synthetic data, engineers features, trains a "
                "Random Forest classifier, and evaluates performance.",
)
def fraud_detection_pipeline(
    n_samples: int = 10000,
    fraud_ratio: float = 0.05,
    n_estimators: int = 200,
    max_depth: int = 15,
):
    """
    Credit Card Fraud Detection Pipeline.

    Args:
        n_samples:    Total number of synthetic transactions to generate.
        fraud_ratio:  Fraction of transactions that are fraudulent (0.0 to 1.0).
        n_estimators: Number of trees in the Random Forest.
        max_depth:    Maximum depth of each tree.
    """
    # Step 1: Ingest data
    ingest_task = ingest_data(
        n_samples=n_samples,
        fraud_ratio=fraud_ratio,
    )

    # Step 2: Feature engineering
    feature_task = engineer_features(
        train_input=ingest_task.outputs["train_dataset"],
        test_input=ingest_task.outputs["test_dataset"],
    )

    # Step 3: Train model
    train_task = train_model(
        train_dataset=feature_task.outputs["train_processed"],
        n_estimators=n_estimators,
        max_depth=max_depth,
    )

    # Step 4: Evaluate model
    eval_task = evaluate_model(
        test_dataset=feature_task.outputs["test_processed"],
        model_artifact=train_task.outputs["model_artifact"],
    )


# =============================================================================
# Main -- Run
# =============================================================================
if __name__ == "__main__":
    import argparse
    from kfp import compiler, Client

    parser = argparse.ArgumentParser(description="Run the Credit Card Fraud Detection Pipeline")
    parser.add_argument("--local", action="store_true", help="Run the pipeline locally instead of on the K8s cluster")
    args = parser.parse_args()

    if args.local:
        import kfp.local

        print("=" * 60)
        print("  Kubeflow Pipelines -- Local Execution Mode")
        print("  Pipeline: Credit Card Fraud Detection")
        print("=" * 60)
        print()

        # Initialize KFP local runner
        kfp.local.init(runner=kfp.local.SubprocessRunner())

        # Run the pipeline with default parameters
        result = fraud_detection_pipeline(
            n_samples=10000,
            fraud_ratio=0.05,
            n_estimators=200,
            max_depth=15,
        )

        print()
        print("=" * 60)
        print("  Pipeline completed successfully in local mode!")
        print("=" * 60)
    else:
        print("=" * 60)
        print("  Kubeflow Pipelines -- Cluster Execution Mode")
        print("  Pipeline: Credit Card Fraud Detection")
        print("=" * 60)
        print()
        
        # Compile the pipeline
        yaml_file = "fraud_detection_pipeline.yaml"
        compiler.Compiler().compile(
            pipeline_func=fraud_detection_pipeline,
            package_path=yaml_file
        )
        print(f"  [OK] Pipeline compiled to {yaml_file}")
        
        # Connect to KFP Standalone via port-forward
        # Assumes `kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80` is running
        try:
            client = Client(host="http://localhost:8081")
            
            run = client.create_run_from_pipeline_func(
                fraud_detection_pipeline,
                arguments={
                    "n_samples": 10000,
                    "fraud_ratio": 0.05,
                    "n_estimators": 200,
                    "max_depth": 15,
                },
                experiment_name="fraud-detection-experiment"
            )
            print(f"\n  [OK] Pipeline run submitted to cluster!")
            print(f"  --> View it in the UI: http://localhost:8081/#/runs/details/{run.run_id}")
            print("\n" + "=" * 60)
        except Exception as e:
            print(f"\n  [ERROR] Failed to connect to Kubeflow cluster: {e}")
            print("  Did you forget to run port-forward?")
            print("  Run: kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80")
            print("=" * 60)
