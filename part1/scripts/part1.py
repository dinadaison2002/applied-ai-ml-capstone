import sys
import os

# Set Python Path to find tasks modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tasks import (
    task1_load_dataset,
    task2_null_analysis,
    task3_duplicates,
    task4_datatype,
    task5_statistics,
    task6_outliers,
    task7_visualization,
    task8_correlation,
    task9_analysis,
    task10_save_dataset
)

def main():
    print("=== STARTING PART 1 PIPELINE ===")
    df = task1_load_dataset.run_task()
    df = task2_null_analysis.run_task(df)
    df = task3_duplicates.run_task(df)
    df = task4_datatype.run_task(df)
    df, highest_skew = task5_statistics.run_task(df)
    df = task6_outliers.run_task(df)
    task7_visualization.run_task(df, highest_skew)
    pearson_matrix = task8_correlation.run_task(df)
    df = task9_analysis.run_task(df, pearson_matrix)
    task10_save_dataset.run_task(df)
    print("=== PART 1 PIPELINE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
