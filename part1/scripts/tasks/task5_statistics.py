import numpy as np

def run_task(df):
    print("\n--- Task 5: Descriptive Statistics & Skewness ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(df[numeric_cols].describe())
    
    skewness = df[numeric_cols].skew()
    print("\nSkewness values:")
    print(skewness)
    
    highest_skew = skewness.abs().idxmax()
    print(f"Column with highest absolute skewness: '{highest_skew}' (Skewness: {skewness[highest_skew]:.4f})")
    
    return df, highest_skew
