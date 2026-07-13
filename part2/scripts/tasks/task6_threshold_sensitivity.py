import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

def run_task(y_test, y_prob):
    print("\n--- Task 6: Threshold Sensitivity Analysis ---")
    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
    metrics = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        metrics.append({
            'Threshold': t,
            'Precision': precision_score(y_test, preds),
            'Recall': recall_score(y_test, preds),
            'F1': f1_score(y_test, preds)
        })
    metrics_df = pd.DataFrame(metrics)
    print(metrics_df.to_string(index=False))
