import argparse
import logging
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score

# 1. Configure logging for production tracking
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

def build_pipeline(model, numeric_features, categorical_features):
    """Build a robust machine learning pipeline including scaling and encoding."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    return Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])

def optimize_threshold(model, X, y, output_dir):
    """
    Tier 1 Extension: Sweep thresholds from 0.1 to 0.9.
    Identifies the best threshold to maximize recall while staying under
    the business constraint of 150 alerts per 10,000 customers.
    """
    logger.info("Starting professional Threshold Sweep (0.1 to 0.9)...")
    
    # Split data for threshold validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    
    # Obtain prediction probabilities for the positive class
    probs = model.predict_proba(X_val)[:, 1]
    
    thresholds = np.arange(0.1, 0.95, 0.05)
    results = []

    for t in thresholds:
        preds = (probs >= t).astype(int)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)
        
        # Calculate expected alerts scaled to a population of 10,000
        alerts_per_10k = (np.sum(preds) / len(y_val)) * 10000
        
        results.append({
            'threshold': round(t, 2),
            'precision': prec,
            'recall': rec,
            'alerts_per_10k': alerts_per_10k
        })

    res_df = pd.DataFrame(results)
    
    # Generate the Threshold Sweep visualization
    plt.figure(figsize=(10, 6))
    plt.plot(res_df['threshold'], res_df['recall'], label='Recall', marker='o', color='blue')
    plt.plot(res_df['threshold'], res_df['precision'], label='Precision', marker='x', color='orange')
    # Threshold for the 150-alert capacity constraint
    plt.axhline(y=0.15, color='red', linestyle='--', label='Budget Limit (150 alerts)') 
    plt.title('Threshold Optimization: Recall vs. Operational Capacity')
    plt.xlabel('Probability Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "threshold_sweep.png"))
    
    # Filter thresholds that respect the 150-alert budget
    safe_zones = res_df[res_df['alerts_per_10k'] <= 150]
    
    if not safe_zones.empty:
        # Pick the threshold with the highest recall within budget
        best_row = safe_zones.sort_values('recall', ascending=False).iloc[0]
        logger.info(f"Optimized Threshold found: {best_row['threshold']}")
        return best_row
    else:
        logger.warning("No threshold met the 150-alert budget; selecting the most restrictive.")
        return res_df.sort_values('alerts_per_10k').iloc[0]

def main():
    # Initialize CLI with default values for ease of use
    parser = argparse.ArgumentParser(description="Production-Ready Model Comparison Tool")
    
    parser.add_argument("--data-path", default="data/telecom_churn.csv", help="Input dataset path")
    parser.add_argument("--output-dir", default="./results", help="Directory for saving artifacts")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of Cross-Validation folds")
    parser.add_argument("--dry-run", action="store_true", help="Validate setup without training")

    args = parser.parse_args()

    # Create results directory if missing
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Load dataset
    if not os.path.exists(args.data_path):
        logger.error(f"Dataset not found at {args.data_path}")
        return

    df = pd.read_csv(args.data_path)
    logger.info(f"Successfully loaded dataset with {df.shape[0]} samples.")

    # Feature Engineering: Dropping targets and IDs
    X = df.drop(['churned', 'customer_id'], axis=1, errors='ignore')
    y = df['churned']
    
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    if args.dry_run:
        logger.info("Dry-run validation successful. Configuration is valid.")
        return

    # Baseline Model Comparison
    models = {
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random_Forest": RandomForestClassifier(random_state=42)
    }

    comparison_list = []
    for name, model in models.items():
        pipe = build_pipeline(model, num_cols, cat_cols)
        scores = cross_val_score(pipe, X, y, cv=args.n_folds)
        logger.info(f"Model: {name} | Cross-Val Accuracy: {scores.mean():.4f}")
        comparison_list.append({"Model": name, "Accuracy": scores.mean()})

    # Save comparison metrics
    pd.DataFrame(comparison_list).to_csv(os.path.join(args.output_dir, "model_comparison.csv"), index=False)

    # Execute Tier 1 Challenge: Optimization on the recommended model (Logistic Regression)
    best_pipe = build_pipeline(LogisticRegression(max_iter=1000), num_cols, cat_cols)
    best_t = optimize_threshold(best_pipe, X, y, args.output_dir)

    # Document business recommendations
    with open(os.path.join(args.output_dir, "threshold_recommendation.txt"), "w") as f:
        f.write("=== Petra Telecom Operational Recommendation ===\n")
        f.write(f"Chosen Decision Threshold: {best_t['threshold']}\n")
        f.write(f"Expected Recall: {best_t['recall']:.4f}\n")
        f.write(f"Expected Precision: {best_t['precision']:.4f}\n")
        f.write(f"Projected Monthly Alerts: {best_t['alerts_per_10k']:.1f} per 10k customers\n")
        f.write("\nBusiness Logic: This configuration maximizes churn detection within the 150-alert capacity.\n")

    logger.info(f"Workflow complete. Results exported to: {args.output_dir}")

if __name__ == "__main__":
    main()