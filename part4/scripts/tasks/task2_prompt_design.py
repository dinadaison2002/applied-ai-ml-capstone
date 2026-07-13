def get_prompts():
    system_prompt = """You are a machine learning model prediction explainer.
Analyze the provided feature values, predicted class (where 1 indicates high earner >100k USD, 0 indicates standard <=100k USD), and predicted probability.
Provide a clear explanation for the prediction.
You must return only valid JSON matching the following schema. Do not write any explanations before or after the JSON.
{
  "prediction_label": "description of predicted target",
  "confidence_level": "low|medium|high",
  "top_reason": "primary feature contributing to the prediction and why",
  "second_reason": "secondary feature contributing to the prediction and why",
  "next_step": "actionable next step based on this prediction"
}"""
    return system_prompt
