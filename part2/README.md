# Part 2: Supervised Machine Learning Model - Build, Train, and Evaluate

This folder contains the tasks for Part 2 of the project, establishing regression and classification baselines.

## Folder Structure
- `data/original/`: Contains the cleaned input dataset `cleaned_data.csv`.
- `plots/`: Contains the generated `roc_curve.png` plot.
- `scripts/tasks/`: Modular python scripts for tasks 1 to 7.
- `scripts/part2.py`: Orchestrator script to execute all tasks in sequence.

## How to Run
Open a terminal in the project root and run:
```powershell
python part2/scripts/part2.py
```

## Modeling Decisions & Results
- **Regression:** Predicts continuous `current_annual_salary`. R² is 0.4442 for OLS and 0.4446 for Ridge.
- **Classification:** Predicts high earner status (>100k USD). Handled 16% class imbalance with balanced weights. Achieved ROC-AUC of 0.8177.
- **Bootstrap 95% CI:** The AUC difference between C=1.0 and C=0.01 models is [-0.0008, 0.0019], which includes zero, indicating the baseline model advantage is not statistically significant.
