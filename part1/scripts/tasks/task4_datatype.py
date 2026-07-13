import pandas as pd
import numpy as np

def run_task(df):
    print("\n--- Task 4: Ingestion Typo Correction & Categorical Conversion ---")
    
    # Check memory before
    mem_before = df.memory_usage(deep=True).sum()
    
    # 2016_overtime_pay correction
    # Clean overtime pay by coercing string typos (e.g. '?' introduced in raw ingestion) to NaN
    df['2016_overtime_pay'] = pd.to_numeric(df['2016_overtime_pay'].replace('?', np.nan), errors='coerce')
    
    # Convert assignment_category to category
    df['assignment_category'] = df['assignment_category'].astype('category')
    
    # Check memory after
    mem_after = df.memory_usage(deep=True).sum()
    print(f"Memory usage before category conversion: {mem_before} bytes")
    print(f"Memory usage after category conversion: {mem_after} bytes")
    print(f"Memory reduction: {mem_before - mem_after} bytes ({((mem_before - mem_after)/mem_before)*100:.2f}% savings)")
    
    return df
