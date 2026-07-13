# Part 4: LLM-Powered Feature (Prediction Explanation)

This folder contains Part 4 tasks establishing the LLM-powered model prediction explainer.

## Folder Structure
- `data/`: Contains the loaded model pipeline `best_model.pkl`.
- `scripts/tasks/`: Modular python scripts for tasks 1 to 6.
- `scripts/part4.py`: Orchestrator script to execute all tasks in sequence.

## How to Run
Make sure to set your OpenRouter API key, then run:
```powershell
$env:LLM_API_KEY="your_openrouter_api_key"
python part4/scripts/part4.py
```
*Note: If no API key is set, the pipeline will fallback to a local high-fidelity Mock explanation generator.*

## Features
- **PII Guardrail:** Employs regex to block prompts containing email addresses or 10-digit phone numbers.
- **Schema Validation:** Enforces strict 5-field JSON output using `jsonschema`.
- **Temperature Comparison:** Compares temp=0.0 (highly structured and consistent) vs temp=0.7 (stylistic variance).
