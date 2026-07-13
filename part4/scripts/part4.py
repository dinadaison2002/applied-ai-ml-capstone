import sys
import os

# Set Python Path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tasks import (
    task1_llm_connection,
    task3_temp_comparison,
    task5_pii_guardrail,
    task6_end_to_end
)

def main():
    print("=== STARTING PART 4 PIPELINE ===")
    task1_llm_connection.run_task()
    task3_temp_comparison.run_task()
    task5_pii_guardrail.run_task()
    task6_end_to_end.run_task()
    print("=== PART 4 PIPELINE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
