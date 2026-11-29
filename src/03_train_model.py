import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load cleaned data (drop Driver_Experience because it's 0.92 correlated with Driver_Age)
df = pd.read_csv("data/processed/cleaned_data.csv")
num_cols = ["Traffic_Density", "Speed_Limit", "Number_of_Vehicles", "Driver_Alcohol", "Driver_Age"]
cat_cols = ["Weather", "Road_Type", "Time_of_Day", "Road_Condition", "Vehicle_Type", "Road_Light_Condition"]

X = df[num_cols + cat_cols]
y = df["Accident"]

# 2. Preprocessing pipeline (scale numbers + one-hot encode categories)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

# 3. Models to compare with 5-fold stratified cross-validation
models = {
    "Logistic Regression": LogisticRegression(C=0.5, max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
    "Gaussian Naive Bayes": GaussianNB(),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
oof_probs = {}

for name, clf in models.items():
    pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
    probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs[name] = probs

    # Use 0.50 for class-balanced RF, and 0.30 (matching ~30% accident rate) for others
    thresh = 0.50 if name == "Random Forest" else 0.30
    preds = (probs >= thresh).astype(int)

    results.append({
        "Model": name,
        "Threshold": thresh,
        "ROC_AUC": round(roc_auc_score(y, probs), 3),
        "Accuracy": round(accuracy_score(y, preds), 3),
        "Precision": round(precision_score(y, preds, zero_division=0), 3),
        "Recall": round(recall_score(y, preds, zero_division=0), 3),
        "F1": round(f1_score(y, preds, zero_division=0), 3),
    })

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
print("\n=== 5-Fold Cross-Validation Results ===")
print(results_df.to_string(index=False))
results_df.to_csv("outputs/model_comparison.csv", index=False)

# 4. Fit the top model on all data and save it for predictions
best_name = results_df.iloc[0]["Model"]
best_thresh = float(results_df.iloc[0]["Threshold"])
best_pipe = Pipeline([("pre", preprocessor), ("clf", models[best_name])])
best_pipe.fit(X, y)

joblib.dump({"model": best_pipe, "name": best_name, "threshold": best_thresh}, "outputs/accident_model.joblib")
print(f"\nSaved best model ({best_name}) to: outputs/accident_model.joblib")

# 5. Save ROC curves & Confusion Matrix chart
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
for name, probs in oof_probs.items():
    fpr, tpr, _ = roc_curve(y, probs)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, probs):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("5-Fold CV ROC Curves")
axes[0].legend(fontsize=8)

cm = confusion_matrix(y, (oof_probs[best_name] >= best_thresh).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1])
axes[1].set_xticklabels(["Pred: No (0)", "Pred: Yes (1)"])
axes[1].set_yticklabels(["Actual: No (0)", "Actual: Yes (1)"], rotation=0)
axes[1].set_title(f"Confusion Matrix: {best_name}")

plt.tight_layout()
plt.savefig("outputs/model_evaluation.png", dpi=150)
print("Saved evaluation chart to: outputs/model_evaluation.png")