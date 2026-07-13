import pandas as pd

def run_task(X):
    print("\n--- Task 2: Encoding Categorical Columns ---")
    
    # Ordinal Experience Level
    exp_map = {'Junior': 0, 'Mid': 1, 'Senior': 2}
    X['experience_level'] = X['experience_level'].map(exp_map)
    
    # One-hot encode nominal categories
    X_encoded = pd.get_dummies(X, columns=['gender', 'assignment_category', 'department'], drop_first=True, dtype=int)
    print("Encoded features matrix shape:", X_encoded.shape)
    
    return X_encoded
