import pandas as pd
import numpy as np

def run_task(df):
    print("\n--- Task 2: Null Value Analysis ---")
    null_counts = df.isnull().sum()
    null_percentages = (null_counts / len(df)) * 100
    null_df = pd.DataFrame({
        'Null Count': null_counts,
        'Null Percentage': null_percentages
    })
    print(null_df)
    
    high_nulls = null_percentages[null_percentages > 20.0].index.tolist()
    print(f"Columns exceeding 20% null rate: {high_nulls}")
    
    # Impute gross pay (below 20%) with median
    if '2016_gross_pay_received' in df.columns:
        median_val = df['2016_gross_pay_received'].median()
        df['2016_gross_pay_received'] = df['2016_gross_pay_received'].fillna(median_val)
        print(f"Imputed '2016_gross_pay_received' below 20% nulls with median: {median_val}")
        
    return df
