import os
import matplotlib.pyplot as plt
import seaborn as sns

def run_task(df, highest_skew_col):
    print("\n--- Task 7: Generating Explanatory Visualizations ---")
    # Resolve path relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part1_root = os.path.dirname(os.path.dirname(script_dir))
    plot_dir = os.path.join(part1_root, "plots")
    
    sns.set_theme(style="whitegrid")
    
    # 1. Line plot
    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df['current_annual_salary'], color='royalblue', alpha=0.7)
    plt.title('Line Plot of Current Annual Salary by Index', fontsize=14, fontweight='bold')
    plt.xlabel('Row Index')
    plt.ylabel('Current Annual Salary (USD)')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "line_plot.png"), dpi=150)
    plt.close()
    
    # 2. Bar chart
    plt.figure(figsize=(8, 5))
    mean_salary_by_category = df.groupby('assignment_category', observed=False)['current_annual_salary'].mean()
    plt.bar(mean_salary_by_category.index.astype(str), mean_salary_by_category.values, color=['#ff6b6b', '#4ecdc4'])
    plt.title('Mean Salary Across Assignment Categories', fontsize=14, fontweight='bold')
    plt.xlabel('Assignment Category')
    plt.ylabel('Mean Salary (USD)')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "gender_bar.png"), dpi=150)
    plt.close()
    
    # 3. Histogram of most skewed column
    plt.figure(figsize=(8, 5))
    sns.histplot(df[highest_skew_col].dropna(), bins=20, kde=True, color='purple')
    plt.title(f'Histogram of Most Skewed Column: {highest_skew_col}', fontsize=14, fontweight='bold')
    plt.xlabel(highest_skew_col)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "histogram.png"), dpi=150)
    plt.close()
    
    # 4. Scatter plot
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x='2016_gross_pay_received', y='current_annual_salary', alpha=0.6, color='darkorange')
    plt.title('Scatter Plot: Gross Pay Received vs Current Annual Salary', fontsize=14, fontweight='bold')
    plt.xlabel('2016 Gross Pay Received (USD)')
    plt.ylabel('Current Annual Salary (USD)')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "scatter_plot.png"), dpi=150)
    plt.close()
    
    # 5. Box plot
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='gender', y='current_annual_salary', palette='Set2')
    plt.title('Box Plot of Current Annual Salary by Gender', fontsize=14, fontweight='bold')
    plt.xlabel('Gender')
    plt.ylabel('Current Annual Salary (USD)')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "box_plot.png"), dpi=150)
    plt.close()
    
    print(f"Visualizations saved to plots directory: {plot_dir}")
