import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def run_task(X_train_scaled, X_test_scaled, y_train, y_test, y_prob_baseline):
    print("\n--- Task 7: Bootstrap Confidence Interval for AUC difference ---")
    
    # Fit C=0.01 model
    log_reg_reg = LogisticRegression(max_iter=1000, class_weight='balanced', C=0.01, random_state=42)
    log_reg_reg.fit(X_train_scaled, y_train)
    y_prob_strong = log_reg_reg.predict_proba(X_test_scaled)[:, 1]
    
    np.random.seed(42)
    n_iters = 500
    n_samples = len(y_test)
    diffs = []
    
    for _ in range(n_iters):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_test_sub = y_test.iloc[indices]
        
        if len(y_test_sub.unique()) < 2:
            continue
            
        auc_baseline = roc_auc_score(y_test_sub, y_prob_baseline[indices])
        auc_strong = roc_auc_score(y_test_sub, y_prob_strong[indices])
        diffs.append(auc_baseline - auc_strong)
        
    mean_diff = np.mean(diffs)
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    
    print(f"Mean AUC difference (C=1.0 minus C=0.01): {mean_diff:.4f}")
    print(f"95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
