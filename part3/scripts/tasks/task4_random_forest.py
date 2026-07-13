import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def run_task(X_cols, X_train, X_test, y_train, y_test):
    print("\n--- Task 4: Random Forest Classifier ---")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    
    y_prob = rf.predict_proba(X_test)[:, 1]
    print(f"Train Accuracy: {rf.score(X_train, y_train):.4f}")
    print(f"Test Accuracy: {rf.score(X_test, y_test):.4f}")
    print(f"Test AUC: {roc_auc_score(y_test, y_prob):.4f}")
    
    importances = pd.DataFrame({'Feature': X_cols, 'Importance': rf.feature_importances_})
    importances = importances.sort_values(by='Importance', ascending=False)
    print("\nTop 5 Feature Importances:")
    print(importances.head(5))
    
    return importances
