from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

def run_task(importance_df, X_train_raw, X_test_raw, y_train, y_test):
    print("\n--- Task 4b: Feature Ablation Study ---")
    
    lowest_5 = importance_df.tail(5)['Feature'].tolist()
    print("5 Lowest Importance features being removed:", lowest_5)
    
    X_train_red = X_train_raw.drop(columns=lowest_5)
    X_test_red = X_test_raw.drop(columns=lowest_5)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_red)
    X_test_scaled = scaler.transform(X_test_red)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_prob = rf.predict_proba(X_test_scaled)[:, 1]
    print(f"Ablated Model ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
