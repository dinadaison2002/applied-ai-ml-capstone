from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

def run_task(X_train_raw, y_train):
    print("\n--- Task 6: Hyperparameter Tuning via GridSearchCV ---")
    
    pipe = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        RandomForestClassifier(random_state=42)
    )
    
    param_grid = {
        'randomforestclassifier__n_estimators': [50, 100, 200],
        'randomforestclassifier__max_depth': [5, 10, None],
        'randomforestclassifier__min_samples_leaf': [1, 5]
    }
    
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipe, param_grid, cv=cv_strat, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train_raw, y_train)
    
    print("Best params:", grid.best_params_)
    print(f"Best CV ROC-AUC Score: {grid.best_score_:.4f}")
    
    return grid.best_estimator_
