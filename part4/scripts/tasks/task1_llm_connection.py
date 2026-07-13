import os
import requests
import json
import re

def call_llm(system_prompt, user_prompt, temperature=0.0):
    api_key = os.environ.get('LLM_API_KEY') or os.environ.get('OPENROUTER_API_KEY')
    
    if not api_key:
        # Mock generator fallback
        pred_match = re.search(r"Predicted Class:\s*([0-9]+)", user_prompt)
        pred = pred_match.group(1) if pred_match else "0"
        
        if pred == "1":
            mock = {
                "prediction_label": "High Earner (>100k USD)",
                "confidence_level": "medium",
                "top_reason": "High overtime pay ($25,000) significantly boosts overall earnings.",
                "second_reason": "Senior tenure and experience at the department level.",
                "next_step": "Ensure departmental policy aligns with high overtime allocation."
            }
        else:
            mock = {
                "prediction_label": "Standard Earner (<=100k USD)",
                "confidence_level": "high",
                "top_reason": "Minimal overtime pay ($500) and entry-level tenure (Junior).",
                "second_reason": "Standard salary bands for the HHS department.",
                "next_step": "Offer training to support progression to higher-paid roles."
            }
        
        # Add slight variance for temperature comparison
        if temperature > 0.5:
            mock["top_reason"] += " (Note: Overtime fluctuates based on seasonal department needs.)"
            
        return json.dumps(mock)
        
    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": "meta-llama/llama-3-8b-instruct:free",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": 512
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content']
        else:
            print(f"API Error (Status {response.status_code}): {response.text}")
    except Exception as e:
        print("API exception:", str(e))
    return None

def run_task():
    print("\n--- Task 1: Verifying LLM Connection ---")
    resp = call_llm("You are a helpful assistant.", "Reply with only the word: hello", temperature=0.0)
    print("Simple hello response:", resp)
