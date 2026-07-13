# Part 1: Data Acquisition, Cleaning, and Exploratory Analysis

This folder contains the tasks for Part 1 of the capstone project.

## Folder Structure
- `data/original/`: Contains the raw input dataset `employee_salary.csv`.
- `data/output/`: Contains the cleaned output dataset `cleaned_data.csv`.
- `plots/`: Contains all 6 generated visualization PNG plots.
- `scripts/tasks/`: Modular python scripts for each individual task (1 to 10).
- `scripts/part1.py`: Orchestrator script to execute all tasks in sequence.

## How to Run
Open a terminal in the project root and run:
```powershell
python part1/scripts/part1.py
```

## Key Findings
- **Highest Skewness:** `2016_overtime_pay` is highly positive skewed (2.7465), making median imputation more appropriate than mean.
- **Outliers:** 157 salary outliers and 329 overtime outliers detected and retained to capture true variance.
- **Correlation:** Strong linear relationship between salary and gross pay, while overtime is explained by department.
