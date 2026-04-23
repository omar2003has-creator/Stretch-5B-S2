#  Petra Telecom: Churn Prediction & Operational Optimization

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen.svg)]()

##  Project Overview
This project provides a production-grade Command Line Interface (CLI) tool to predict customer churn for **Petra Telecom**. Beyond simple classification, the tool implements a **Tier 1 Optimization Strategy** to align machine learning outputs with real-world business constraints, specifically the operational capacity of the retention team.

##  Technical Implementation
The tool implements a structured Machine Learning pipeline:
* **Data Validation**: Automated integrity checks for input CSVs.
* **Feature Engineering**: 
    * `StandardScaler` for numerical features.
    * `OneHotEncoder` for categorical variables.
* **Model Comparison**: Evaluates `Logistic Regression` vs `Random Forest` using K-Fold Cross-Validation.
* **CLI Functionality**: Built using `argparse` with support for custom paths and a `--dry-run` mode for configuration testing.

## Tier 1: Threshold Optimization (Honors Track)
In a real business environment, Petra Telecom's retention team can only contact **150 customers per month**. 

To solve this, I implemented a **Threshold Sweep (0.1 to 0.9)** logic that:
1.  Calculates Precision and Recall at every 0.05 step.
2.  Estimates the number of alerts per 10,000 customers.
3.  **Optimization Goal**: Maximize Recall while ensuring the volume of alerts stays within the 150-call capacity.

### Key Results:
* **Winning Model**: Logistic Regression (Accuracy: 85%).
* **Optimal Threshold**: **0.65**
* **Operational Impact**: This threshold ensures we target high-probability churners effectively without overwhelming the support team.

##  How to Run

1.  **Clone the repository**:
    ```bash
    git clone <your-repo-link>
    cd Stretch-5B-S2
    ```

2.  **Run with default settings** (Uses `data/telecom_churn.csv`):
    ```bash
    python compare_models.py
    ```

3.  **Custom Execution**:
    ```bash
    python compare_models.py --data-path data/my_data.csv --output-dir ./results --n-folds 5
    ```

##  Visualizations
The script automatically generates a threshold optimization plot in the output folder:
* **`results/threshold_sweep.png`**: Visualizes the trade-off between model sensitivity and operational budget.
* **`results/threshold_recommendation.txt`**: Detailed summary of the chosen operational parameters.

##  Author
**Omar Al-akhras**
*Computer Engineering Graduate | AI & ML Enthusiast*