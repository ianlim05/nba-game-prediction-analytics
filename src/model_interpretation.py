import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_nba_model.pkl"
FEATURE_PATH = ROOT_DIR / "models" / "feature_columns.pkl"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model and feature names
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

# Extract Logistic Regression coefficients
classifier = model.named_steps["model"]

coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Coefficient": coefficients,
    "Absolute_Importance": abs(coefficients)
})

importance = importance.sort_values(
    "Absolute_Importance",
    ascending=False
)

print("\nTOP 15 MOST INFLUENTIAL FEATURES")
print(
    importance[
        ["Feature", "Coefficient"]
    ].head(15).to_string(index=False)
)

# Save feature importance
importance.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance.head(15).sort_values(
    "Absolute_Importance"
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Coefficient",
    y="Feature"
)

plt.axvline(0, color="black", linewidth=0.8)

plt.title("Top 15 Logistic Regression Coefficients")
plt.xlabel("Standardised Coefficient")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature interpretation completed!")
print("Saved feature importance CSV and chart in:", REPORT_DIR)