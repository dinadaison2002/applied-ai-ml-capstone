import os
import shutil

def run_task(df):
    print("\n--- Task 10: Saving Cleaned Dataset ---")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part1_root = os.path.dirname(os.path.dirname(script_dir))
    workspace_root = os.path.dirname(part1_root)
    
    dst_cleaned_p1 = os.path.join(part1_root, "data", "output", "cleaned_data.csv")
    df.to_csv(dst_cleaned_p1, index=False)
    print(f"Cleaned dataset saved in Part 1 to: {dst_cleaned_p1}")
    
    # Copy to Part 2 input directory
    dst_cleaned_p2 = os.path.join(workspace_root, "part2", "data", "original", "cleaned_data.csv")
    shutil.copy(dst_cleaned_p1, dst_cleaned_p2)
    print(f"Copied cleaned dataset to Part 2 at: {dst_cleaned_p2}")
