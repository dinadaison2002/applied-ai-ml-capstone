from sklearn.metrics import roc_auc_score

def run_task(best_pipeline, X_train_raw, X_test_raw, y_train, y_test):
    print("\n--- Task 6b: Manual Learning Curve ---")
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    
    # Learning curve evaluates against raw data since pipeline handles scaling
    for f in fractions:
        n = int(f * len(X_train_raw))
        X_sub = X_train_raw.iloc[:n]
        y_sub = y_train.iloc[:n]
        
        best_pipeline.fit(X_sub, y_sub)
        
        train_prob = best_pipeline.predict_proba(X_sub)[:, 1]
        test_prob = best_pipeline.predict_proba(X_test_raw)[:, 1]
        
        print(f"Fraction: {f:.1f} | Train AUC: {roc_auc_score(y_sub, train_prob):.4f} | Test AUC: {roc_auc_score(y_test, test_prob):.4f}")
