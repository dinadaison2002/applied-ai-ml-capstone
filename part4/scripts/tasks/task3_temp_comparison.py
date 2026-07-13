from tasks.task1_llm_connection import call_llm
from tasks.task2_prompt_design import get_prompts

def run_task():
    print("\n--- Task 3: Temperature A/B Comparison ---")
    system_prompt = get_prompts()
    
    user_prompt = """Feature Values:
- gender_M: 1 (Male)
- assignment_category_Parttime-Regular: 1 (Part-time)
- experience_level: 0 (Junior)
- 2016_overtime_pay: 25000.0 (High Overtime)
- department_POL: 1 (Police Department)

Model Output:
- Predicted Class: 1 (High Earner >100k USD)
- Predicted Probability: 0.8522"""

    resp_0 = call_llm(system_prompt, user_prompt, temperature=0.0)
    resp_7 = call_llm(system_prompt, user_prompt, temperature=0.7)
    
    print("Response at temp=0.0:")
    print(resp_0)
    print("\nResponse at temp=0.7:")
    print(resp_7)
