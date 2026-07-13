import os
import json
import joblib
import pandas as pd
from tasks.task1_llm_connection import call_llm
from tasks.task2_prompt_design import get_prompts
from tasks.task4_schema_validation import validate_json
from tasks.task5_pii_guardrail import has_pii

def run_task():
    print("\n--- Task 6: End-to-End Prediction Explanation Pipeline ---")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    part4_root = os.path.dirname(os.path.dirname(script_dir))
    model_path = os.path.join(part4_root, "data", "best_model.pkl")
    
    pipe = joblib.load(model_path)
    system_prompt = get_prompts()
    
    # 3 cases
    test_cases = [
        {"gender_M": 0, "assignment_category_Parttime-Regular": 0, "experience_level": 2, "2016_overtime_pay": 500.0, "department_HHS": 1},
        {"gender_M": 1, "assignment_category_Parttime-Regular": 1, "experience_level": 0, "2016_overtime_pay": 25000.0, "department_POL": 1},
        {"gender_M": 1, "assignment_category_Parttime-Regular": 0, "experience_level": 1, "2016_overtime_pay": 2000.0, "department_POL": 1}
    ]
    
    # Pad columns to match trained format
    # We load feature names from the pipeline steps
    feature_names = pipe.feature_names_in_
    
    for i, case in enumerate(test_cases):
        padded_case = {col: case.get(col, 0) for col in feature_names}
        df_case = pd.DataFrame([padded_case])
        
        pred = int(pipe.predict(df_case)[0])
        prob = float(pipe.predict_proba(df_case)[0, 1])
        
        user_prompt = f"""Feature Values:
{json.dumps(case, indent=2)}

Model Output:
- Predicted Class: {pred}
- Predicted Probability: {prob:.4f}"""

        if has_pii(user_prompt):
            print(f"Case {i}: Blocked by PII filter.")
            continue
            
        raw_resp = call_llm(system_prompt, user_prompt, temperature=0.0)
        
        # Validate JSON
        status = "api_error"
        validated_dict = None
        if raw_resp:
            try:
                stripped = raw_resp.strip()
                if stripped.startswith("```json"):
                    stripped = stripped.split("```json")[1].split("```")[0].strip()
                elif stripped.startswith("```"):
                    stripped = stripped.split("```")[1].split("```")[0].strip()
                    
                parsed = json.loads(stripped)
                is_valid, status = validate_json(parsed)
                validated_dict = parsed if is_valid else None
            except Exception as e:
                status = f"error: {str(e)}"
                
        print(f"\nCase {i} Validation: {status}")
        print(f"Parsed response:\n{json.dumps(validated_dict or raw_resp, indent=2)}")
