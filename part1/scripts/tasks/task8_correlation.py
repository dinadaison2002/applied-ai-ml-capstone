import os
import matplotlib.pyplot as plt
import seaborn as sns

def run_task(df):
    print("\n--- Task 8: Pearson Correlation Heatmap ---")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part1_root = os.path.dirname(os.path.dirname(script_dir))
    plot_dir = os.path.join(part1_root, "plots")
    
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    corr_matrix = numeric_df.corr(method='pearson')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".3f", linewidths=.5)
    plt.title('Pearson Correlation Matrix Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "correlation_heatmap.png"), dpi=150)
    plt.savefig(os.path.join(plot_dir, "heatmap.png"), dpi=150)
    plt.close()
    
    print("Correlation matrix:")
    print(corr_matrix)
    return corr_matrix
