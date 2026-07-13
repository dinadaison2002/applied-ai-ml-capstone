def run_task(df):
    print("\n--- Task 6: Outlier Detection with IQR ---")
    for col in ['current_annual_salary', '2016_overtime_pay']:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        print(f"Column '{col}' outlier count: {len(outliers)} ({ (len(outliers)/len(df))*100 :.2f}%)")
        
    return df
