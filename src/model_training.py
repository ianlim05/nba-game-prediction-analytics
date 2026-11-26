import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "nba_model_dataset.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)
df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


# Identify pre-game features only
feature_columns = [
    column for column in df.columns
    if (
        column.startswith("HOME_") or
        column.startswith("AWAY_")
    )
    and column not in ["HOME_WIN", "AWAY_WIN"]
]

target_column = "HOME_WIN"

X = df[feature_columns]
y = df[target_column]

print("Dataset shape:", df.shape)
print("Total records:", len(df))
print("Number of features:", len(feature_columns))
print("Features:", feature_columns)


# Define model factory
def create_models():

    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            ))
        ])
    }


# Define chronological evaluation periods
evaluation_periods = [
    {
        "name": "Evaluation 1",
        "train_seasons": ["2022-23", "2023-24", "2024-25"],
        "test_season": "2025-26"
    },
    {
        "name": "Evaluation 2",
        "train_seasons": [
            "2022-23",
            "2023-24",
            "2024-25",
            "2025-26"
        ],
        "test_season": "2026-27"
    }
]


all_results = []


# Train and evaluate models
for period in evaluation_periods:

    train = df[df["SEASON"].isin(period["train_seasons"])].copy()
    test = df[df["SEASON"] == period["test_season"]].copy()

    X_train = train[feature_columns]
    y_train = train[target_column]

    X_test = test[feature_columns]
    y_test = test[target_column]

    print("\n" + "=" * 60)
    print(period["name"])
    print("=" * 60)

    print("Training seasons:", period["train_seasons"])
    print("Testing season:", period["test_season"])
    print("Training records:", len(train))
    print("Testing records:", len(test))

    # Simple baseline: always predict a home win
    baseline_accuracy = (y_test == 1).mean()
    print(f"Home-win baseline accuracy: {baseline_accuracy:.4f}")

    models = create_models()

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, probabilities)

        all_results.append({
            "Evaluation": period["name"],
            "Training Seasons": ", ".join(period["train_seasons"]),
            "Testing Season": period["test_season"],
            "Model": name,
            "Training Records": len(train),
            "Testing Records": len(test),
            "Baseline Accuracy": baseline_accuracy,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": roc_auc
        })

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, predictions))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))


# Save detailed evaluation results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    REPORT_DIR / "model_evaluation_results.csv",
    index=False
)


# Compare average ROC-AUC across both evaluation periods
summary_df = (
    results_df.groupby("Model")
    .agg(
        Average_ROC_AUC=("ROC-AUC", "mean"),
        Average_Accuracy=("Accuracy", "mean"),
        Average_F1=("F1 Score", "mean")
    )
    .reset_index()
    .sort_values("Average_ROC_AUC", ascending=False)
)

summary_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)


print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print("\nDetailed results:")
print(results_df.to_string(index=False))

print("\nAverage performance:")
print(summary_df.to_string(index=False))


# Select the model with the highest average ROC-AUC
best_model_name = summary_df.iloc[0]["Model"]

print("\nSelected model:", best_model_name)


# Train final model using completed seasons only
completed_seasons = [
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26"
]

final_train = df[df["SEASON"].isin(completed_seasons)].copy()

X_final = final_train[feature_columns]
y_final = final_train[target_column]

print("\nRetraining selected model using completed seasons only...")
print("Training seasons:", completed_seasons)
print("Final training records:", len(X_final))

final_model = create_models()[best_model_name]
final_model.fit(X_final, y_final)


# Save final model and feature column order
joblib.dump(
    final_model,
    MODEL_DIR / "best_nba_model.pkl"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl"
)


print("\nFinal model training completed!")
print("Selected model:", best_model_name)
print("Training seasons:", completed_seasons)
print("Final training records:", len(X_final))
print("Final features:", len(feature_columns))
print("Model saved to:", MODEL_DIR / "best_nba_model.pkl")
print("Feature columns saved to:", MODEL_DIR / "feature_columns.pkl")
print("Evaluation reports saved to:", REPORT_DIR)