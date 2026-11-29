import joblib
import pandas as pd

# 1. Load your saved model bundle
bundle = joblib.load("outputs/accident_model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]

print(f"=== Road Accident Risk Predictor ({bundle['name']}) ===")
print("Press Enter to use the default value in brackets.\n")

# 2. Collect scenario inputs from the user
weather = input("Weather [Clear/Rainy/Foggy/Snowy/Stormy] (Stormy): ") or "Stormy"
road_type = input("Road Type [Highway/City Road/Rural Road/Mountain Road] (Rural Road): ") or "Rural Road"
time_of_day = input("Time of Day [Morning/Afternoon/Evening/Night] (Night): ") or "Night"
road_condition = input("Road Condition [Dry/Wet/Icy/Under Construction] (Wet): ") or "Wet"
vehicle_type = input("Vehicle Type [Car/Truck/Motorcycle/Bus] (Car): ") or "Car"
light = input("Lighting [Daylight/Artificial Light/No Light] (No Light): ") or "No Light"
traffic = float(input("Traffic Density [0=Low, 1=Medium, 2=High] (2): ") or 2)
speed = float(input("Speed Limit [30-120] (80): ") or 80)
vehicles = float(input("Number of Vehicles [1-5] (3): ") or 3)
alcohol = int(input("Driver Alcohol [0=No, 1=Yes] (0): ") or 0)
age = float(input("Driver Age [18-70] (30): ") or 30)

# 3. Build a 1-row DataFrame matching training columns
sample = pd.DataFrame([{
    "Traffic_Density": traffic,
    "Speed_Limit": min(speed, 120),
    "Number_of_Vehicles": min(vehicles, 5),
    "Driver_Alcohol": alcohol,
    "Driver_Age": age,
    "Weather": weather,
    "Road_Type": road_type,
    "Time_of_Day": time_of_day,
    "Road_Condition": road_condition,
    "Vehicle_Type": vehicle_type,
    "Road_Light_Condition": light,
}])

# 4. Predict probability and risk level
prob = model.predict_proba(sample)[0, 1]
prediction = "YES (Accident Risk)" if prob >= threshold else "NO (Lower Risk)"
risk_band = "High" if prob >= 0.40 else ("Moderate" if prob >= 0.25 else "Low")

print("\n--- Prediction Result ---")
print(f"Predicted Outcome:   {prediction}")
print(f"Accident Probability: {prob * 100:.1f}%")
print(f"Risk Band:           {risk_band}")