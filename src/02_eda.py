import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the cleaned dataset
df = pd.read_csv("data/processed/cleaned_data.csv")
baseline = df["Accident"].mean() * 100
print(f"Rows: {len(df)} | Overall Accident Rate: {baseline:.1f}%\n")

# 2. Check numeric correlations with Accident (and Age vs Experience)
num_cols = [
    "Traffic_Density", "Speed_Limit", "Number_of_Vehicles",
    "Driver_Alcohol", "Driver_Age", "Driver_Experience", "Accident"
]
corr = df[num_cols].corr()
print("Numeric correlations with Accident:")
print(corr["Accident"].sort_values(ascending=False).round(3))
print(f"\nCorrelation between Driver_Age & Driver_Experience: {corr.loc['Driver_Age', 'Driver_Experience']:.3f}")

# 3. Print accident rate by Weather and Road Condition
for col in ["Weather", "Road_Condition", "Road_Type"]:
    print(f"\nAccident rate (%) by {col}:")
    summary = df.groupby(col)["Accident"].agg(["count", "mean"])
    summary["mean"] = (summary["mean"] * 100).round(1)
    print(summary.rename(columns={"mean": "accident_rate_%"}))

# 4. Create & save a 2-panel EDA figure for your GitHub README
fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

# Left panel: Correlation heatmap
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Numeric Correlation Heatmap")

# Right panel: Accident rate by Weather
w_rates = df.groupby("Weather")["Accident"].mean().sort_values() * 100
w_rates.plot(kind="barh", color="#2563EB", ax=axes[1])
axes[1].axvline(baseline, color="red", linestyle="--", label=f"Baseline ({baseline:.1f}%)")
axes[1].set_xlabel("Accident Rate (%)")
axes[1].set_title("Accident Rate by Weather")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/eda_charts.png", dpi=150)
print("\nSaved chart to: outputs/eda_charts.png")