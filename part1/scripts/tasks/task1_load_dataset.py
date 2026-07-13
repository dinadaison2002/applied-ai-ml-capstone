import os
import pandas as pd

def run_task():
    # Resolve path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part1_root = os.path.dirname(os.path.dirname(script_dir))
    data_path = os.path.join(part1_root, "data", "original", "employee_salary.csv")
    
    print("\n--- Task 1: Loading Dataset ---")
    df = pd.read_csv(data_path)
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nFirst 5 rows:\n", df.head(5))
    return df
