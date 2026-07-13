# Part 3: Advanced Modeling - Ensembles, Tuning, and Full ML Pipeline

This folder contains Part 3 tasks focused on tree-based ensemble models and pipeline deployment.

## Folder Structure
- `data/output/`: Contains the serialized best model pipeline `best_model.pkl`.
- `scripts/tasks/`: Modular python scripts for tasks 1 to 7.
- `scripts/part3.py`: Orchestrator script to execute all tasks in sequence.

## How to Run
Open a terminal in the project root and run:
```powershell
python part3/scripts/part3.py
```

## Modeling Insights
- **Decision Trees:** Unconstrained tree shows overfitting (93.8% train, 84.1% test). Controlled tree (`max_depth=5`) stabilizes test accuracy at 85.21%.
- **Ensemble AUCs:** Random Forest achieves 0.8547 AUC. Gradient Boosting achieves 0.8644 AUC.
- **GridSearchCV:** Optimized pipeline achieved 0.8766 CV ROC-AUC with parameters: `max_depth=None`, `min_samples_leaf=5`, `n_estimators=200`.
- **Ablation Study:** Dropping the 5 lowest-importance features increased RF ROC-AUC to 0.8577, validating the removal of noise.
