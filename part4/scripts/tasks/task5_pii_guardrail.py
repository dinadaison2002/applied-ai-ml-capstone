import re

def has_pii(text):
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))

def run_task():
    print("\n--- Task 5: Testing PII Guardrail ---")
    inputs = [
        "Email john.doe@example.com for case query.",
        "Mid experience level, 2000 overtime pay."
    ]
    for inp in inputs:
        if has_pii(inp):
            print(f"Input: '{inp}' -> BLOCKED: PII detected.")
        else:
            print(f"Input: '{inp}' -> ALLOWED (no PII).")
