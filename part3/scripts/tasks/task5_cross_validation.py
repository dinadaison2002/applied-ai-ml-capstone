from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

def run_task(X_train, y_train):
    print("\n--- Task 5: 5-Fold Cross Validation Comparison ---")
    
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Controlled DT': DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    }
    
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv_strat, scoring='roc_auc', n_jobs=-1)
        print(f"  {name:20} | Mean AUC: {scores.mean():.4f} | Std: {scores.std():.4f}")
