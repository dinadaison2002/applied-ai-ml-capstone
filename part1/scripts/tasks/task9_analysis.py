import pandas as pd
import numpy as np

def run_task(df, pearson_matrix):
    print("\n--- Task 9: Advanced Exploration & Analysis ---")
    
    # 9a: Imputation strategy comparison
    skewness = df.select_dtypes(include=[np.number]).skew()
    top_skewed = skewness.abs().nlargest(2).index.tolist()
    
    print("Task 9a: Imputation Strategy Comparison for top skewed columns:")
    for col in top_skewed:
        print(f"Column '{col}' | Mean: {df[col].mean():.4f} | Median: {df[col].median():.4f}")
        # Apply median imputation to remaining nulls
        df[col] = df[col].fillna(df[col].median())
        
    # Impute other remaining numeric columns
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())
    # Impute gender mode
    if 'gender' in df.columns:
        df['gender'] = df['gender'].fillna(df['gender'].mode()[0])
        
    print("Null counts after imputation:")
    print(df.isnull().sum())
    
    # 9b: Spearman correlation
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    spearman_matrix = numeric_df.corr(method='spearman')
    
    diff_matrix = (spearman_matrix - pearson_matrix).abs()
    print("\nDifference table showing top differences:")
    diff_unstacked = diff_matrix.unstack().sort_values(ascending=False)
    # Filter self-correlations and duplicate pairs
    diff_unstacked = diff_unstacked[diff_unstacked > 1e-9]
    seen = set()
    unique_diffs = []
    for idx, val in diff_unstacked.items():
        pair = tuple(sorted(idx))
        if pair not in seen:
            seen.add(pair)
            unique_diffs.append((pair, val))
            if len(unique_diffs) == 3:
                break
    for p, v in unique_diffs:
        print(f"Pair: {p} | |Spearman - Pearson| Diff: {v:.4f}")
        
    # 9c: Grouped Aggregation
    print("\nTask 9c: Grouped Aggregation (Current Salary grouped by Gender):")
    grouped = df.groupby('gender')['current_annual_salary'].agg(['mean', 'std', 'count'])
    print(grouped)
    
    return df
