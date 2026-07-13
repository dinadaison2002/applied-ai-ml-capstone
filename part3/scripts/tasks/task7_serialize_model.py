import os
import joblib
import pandas as pd

def run_task(best_pipeline, X_train_raw, y_train, X_cols):
    print("\n--- Task 7: Serializing the Best Model Pipeline ---")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part3_root = os.path.dirname(os.path.dirname(script_dir))
    workspace_root = os.path.dirname(part3_root)
    
    # Save in part3 output
    p3_output_path = os.path.join(part3_root, "data", "output", "best_model.pkl")
    best_pipeline.fit(X_train_raw, y_train)
    joblib.dump(best_pipeline, p3_output_path)
    print(f"Model serialized and saved in Part 3 to: {p3_output_path}")
    
    # Copy model to Part 4 data folder
    p4_data_path = os.path.join(workspace_root, "part4", "data", "best_model.pkl")
    joblib.dump(best_pipeline, p4_data_path)
    print(f"Model saved in Part 4 to: {p4_data_path}")
    
    # Reload and predict test block
    loaded_pipe = joblib.load(p4_data_path)
    
    # Create two handcrafted test rows
    test_df = pd.DataFrame(0, index=[0, 1], columns=X_cols)
    test_df.loc[0, 'experience_level'] = 2 # Senior
    test_df.loc[0, '2016_overtime_pay'] = 500.0
    if 'department_HHS' in test_df.columns:
        test_df.loc[0, 'department_HHS'] = 1
        
    test_df.loc[1, 'experience_level'] = 0 # Junior
    test_df.loc[1, '2016_overtime_pay'] = 25000.0
    if 'gender_M' in test_df.columns:
        test_df.loc[1, 'gender_M'] = 1
    if 'assignment_category_Parttime-Regular' in test_df.columns:
        test_df.loc[1, 'assignment_category_Parttime-Regular'] = 1
    if 'department_POL' in test_df.columns:
        test_df.loc[1, 'department_POL'] = 1
        
    preds = loaded_pipe.predict(test_df)
    probs = loaded_pipe.predict_proba(test_df)[:, 1]
    
    print("\nVerification of serialized pipeline load:")
    for i, (p, pr) in enumerate(zip(preds, probs)):
        print(f"  Handcrafted Row {i} | Pred Class: {p} | Prob (>100k): {pr:.4f}")
