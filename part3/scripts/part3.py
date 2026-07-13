import sys
import os

# Set Python Path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tasks import (
    task0_prepare_data,
    task1_dt_baseline,
    task2_dt_controlled,
    task3_dt_gini_entropy,
    task4_random_forest,
    task4a_gradient_boosting,
    task4b_feature_ablation,
    task5_cross_validation,
    task6_gridsearch,
    task6b_learning_curve,
    task7_serialize_model
)

def main():
    print("=== STARTING PART 3 PIPELINE ===")
    
    # Load and prepare data splits locally
    X_train_raw, X_test_raw, X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf, X_cols = task0_prepare_data.prepare_data()
     
    task1_dt_baseline.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    task2_dt_controlled.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    task3_dt_gini_entropy.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    
    importances = task4_random_forest.run_task(X_cols, X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    task4a_gradient_boosting.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    
    task4b_feature_ablation.run_task(importances, X_train_raw, X_test_raw, y_train_clf, y_test_clf)
    
    task5_cross_validation.run_task(X_train_clf_scaled, y_train_clf)
    
    # GridSearchCV on raw training features (handles preprocessing inside)
    best_pipe = task6_gridsearch.run_task(X_train_raw, y_train_clf)
    
    task6b_learning_curve.run_task(best_pipe, X_train_raw, X_test_raw, y_train_clf, y_test_clf)
    task7_serialize_model.run_task(best_pipe, X_train_raw, y_train_clf, X_cols)
    
    print("=== PART 3 PIPELINE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
