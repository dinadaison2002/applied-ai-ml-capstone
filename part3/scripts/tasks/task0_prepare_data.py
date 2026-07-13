import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part3_root = os.path.dirname(os.path.dirname(script_dir))
    workspace_root = os.path.dirname(part3_root)
    
    # Load cleaned data from Part 1
    data_path = os.path.join(workspace_root, "part1", "data", "output", "cleaned_data.csv")
    df = pd.read_csv(data_path)
    
    # Recreate experience level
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
    
    # Encoding
    exp_map = {'Junior': 0, 'Mid': 1, 'Senior': 2}
    X_raw['experience_level'] = X_raw['experience_level'].map(exp_map)
    X_encoded = pd.get_dummies(X_raw, columns=['gender', 'assignment_category', 'department'], drop_first=True, dtype=int)
    
    # Splitting and scaling
    X_train, X_test, y_train_reg, y_test_reg = train_test_split(X_encoded, y_reg, test_size=0.2, random_state=42)
    _, _, y_train_clf, y_test_clf = train_test_split(X_encoded, y_clf, test_size=0.2, random_state=42)
    
    scaler_clf = StandardScaler()
    X_train_clf_scaled = scaler_clf.fit_transform(X_train)
    X_test_clf_scaled = scaler_clf.transform(X_test)
    
    return X_train, X_test, X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf, X_encoded.columns
