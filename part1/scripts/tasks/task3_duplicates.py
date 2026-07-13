def run_task(df):
    print("\n--- Task 3: Duplicate Detection & Removal ---")
    dup_count = df.duplicated().sum()
    print("Duplicate rows count:", dup_count)
    
    null_before = (df.isnull().sum() / len(df)) * 100
    
    df_cleaned = df.drop_duplicates()
    print(f"Rows after duplicate removal: {len(df_cleaned)} (Removed {dup_count} rows)")
    
    null_after = (df_cleaned.isnull().sum() / len(df_cleaned)) * 100
    diff = null_after - null_before
    if diff.abs().sum() > 0:
        print("Duplicate removal changed null percentages.")
    else:
        print("Duplicate removal did not change null percentages.")
        
    return df_cleaned
