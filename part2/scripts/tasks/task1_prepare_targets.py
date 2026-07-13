import os
import pandas as pd

def run_task():
    print("\n--- Task 1: Defining Target Labels ---")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part2_root = os.path.dirname(os.path.dirname(script_dir))
    data_path = os.path.join(part2_root, "data", "original", "cleaned_data.csv")
    
    df = pd.read_csv(data_path)
    
    # Define experience level based on hire year
    def get_exp(year):
        if year > 2015:
            return 'Junior'
        elif 2000 <= year <= 2015:
            return 'Mid'
        else:
            return 'Senior'
    df['experience_level'] = df['year_first_hired'].apply(get_exp)
    
    y_reg = df['current_annual_salary']
    y_clf = (df['current_annual_salary'] > 100000).astype(int)
    
    X_raw = df[['gender', 'department', 'assignment_category', 'experience_level', '2016_overtime_pay']].copy()
    
    print("Classification Target Distribution:")
    print(y_clf.value_counts(normalize=True))
    
    return X_raw, y_reg, y_clf
