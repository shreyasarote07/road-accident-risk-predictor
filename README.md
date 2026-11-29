# Road Accident Risk Predictor

An end-to-end Python machine learning pipeline that cleans traffic accident data, runs exploratory data analysis (EDA), benchmarks classification models with 5-fold stratified cross-validation, and predicts road accident risk via a CLI script.

## How to Run
```bash
pip install -r requirements.txt
python src/01_clean_data.py
python src/02_eda.py
python src/03_train_model.py
python src/04_predict.py
```

## Key Findings
- Removed 14 duplicate rows and 42 rows missing the `Accident` label (784 modeling rows; 70.2% No Accident vs. 29.8% Accident).
- Dropped `Accident_Severity` to prevent target leakage and dropped `Driver_Experience` due to strong multicollinearity with `Driver_Age` (`r = 0.923`).
- Across Logistic Regression, Random Forest, Gradient Boosting, and Naive Bayes, 5-fold CV ROC-AUC hovers near `~0.50`, reflecting weak predictive signal in the underlying synthetic dataset.

## Visuals
[outputs/eda_charts.png]
[outputs/model_evaluation.png]