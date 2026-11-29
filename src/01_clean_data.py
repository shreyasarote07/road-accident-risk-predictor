import pandas as pd

# 1. Load the raw dataset
df = pd.read_csv("data/raw/dataset_traffic_accident_prediction1.csv")
print("Raw shape:", df.shape)

# 2. Remove exact duplicates and rows where the target (Accident) is missing
df = df.drop_duplicates()
df = df.dropna(subset=["Accident"]).reset_index(drop=True)
df["Accident"] = df["Accident"].astype(int)

# 3. Drop Accident_Severity (only known after a crash, so it would cause data leakage)
df = df.drop(columns=["Accident_Severity"])

# 4. Fill missing feature values (median for numbers, most common value for categories)
num_cols = [
    "Traffic_Density", "Speed_Limit", "Number_of_Vehicles",
    "Driver_Alcohol", "Driver_Age", "Driver_Experience"
]
cat_cols = [
    "Weather", "Road_Type", "Time_of_Day",
    "Road_Condition", "Vehicle_Type", "Road_Light_Condition"
]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# 5. Cap extreme outliers
df["Speed_Limit"] = df["Speed_Limit"].clip(upper=120)
df["Number_of_Vehicles"] = df["Number_of_Vehicles"].clip(upper=5)

# 6. Save cleaned dataset
df.to_csv("data/processed/cleaned_data.csv", index=False)

print("Cleaned shape:", df.shape)
print("Total missing values left:", df.isna().sum().sum())
print("\nAccident class counts:\n", df["Accident"].value_counts())