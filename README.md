# Petra Telecom: Operational Churn Prediction Tool

A production-ready CLI application designed to predict customer churn and optimize business intervention strategies.

## Core Functionalities
- **Automated Data Pipeline**: Handles end-to-end preprocessing using `ColumnTransformer` with `StandardScaler` for numeric features and `OneHotEncoder` for categorical data.
- **Model Evaluation**: Compares `Logistic Regression` and `Random Forest` performance using K-Fold Cross-Validation.
- **Threshold Sweep (Tier 1 Extension)**: Implements a probability sweep (0.1 to 0.9) to align model predictions with real-world operational constraints.
- **Business Constraint Handling**: Automatically selects the optimal decision threshold to ensure the retention team stays within their **150-call monthly capacity**.

##  Key Results & Insights
- **Champion Model**: Logistic Regression with **85.00%** Accuracy.
- **Optimal Threshold**: **0.65**
- **Business Impact**: By setting the threshold to 0.65, we maximize churn detection while generating approximately **55-56 alerts per 10k customers**, safely adhering to the 150-call limit.

##  Output Artifacts
The tool generates the following in the `/results` directory:
- `model_comparison.csv`: Accuracy metrics for the evaluated models.
- `threshold_sweep.png`: Visualization of the Recall vs. Precision vs. Capacity trade-offs.
- `threshold_recommendation.txt`: Technical summary of the recommended operational parameters.

## Execution
Run the full pipeline using default settings:
```bash
python compare_models.py