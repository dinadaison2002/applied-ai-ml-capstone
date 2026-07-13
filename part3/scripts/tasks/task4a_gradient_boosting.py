from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def run_task(X_train, X_test, y_train, y_test):
    print("\n--- Task 4a: Gradient Boosting Classifier ---")
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gb.fit(X_train, y_train)
    
    y_prob = gb.predict_proba(X_test)[:, 1]
    print(f"Train Accuracy: {gb.score(X_train, y_train):.4f}")
    print(f"Test Accuracy: {gb.score(X_test, y_test):.4f}")
    print(f"Test AUC: {roc_auc_score(y_test, y_prob):.4f}")
