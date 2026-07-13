import sys
import os

# Set Python Path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tasks import (
    task1_prepare_targets,
    task2_encoding,
    task3_split_scaling,
    task4_linear_regression,
    task5_logistic_regression,
    task6_threshold_sensitivity,
    task7_bootstrap_ci
)

def main():
    print("=== STARTING PART 2 PIPELINE ===")
    X_raw, y_reg, y_clf = task1_prepare_targets.run_task()
    X_encoded = task2_encoding.run_task(X_raw)
    
    (X_train, X_test, 
     X_train_reg_scaled, X_test_reg_scaled, y_train_reg, y_test_reg,
     X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf) = task3_split_scaling.run_task(X_encoded, y_reg, y_clf)
     
    task4_linear_regression.run_task(X_encoded.columns, X_train_reg_scaled, X_test_reg_scaled, y_train_reg, y_test_reg)
    
    log_reg_model, y_prob_baseline = task5_logistic_regression.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
    
    task6_threshold_sensitivity.run_task(y_test_clf, y_prob_baseline)
    
    task7_bootstrap_ci.run_task(X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf, y_prob_baseline)
    
    print("=== PART 2 PIPELINE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
