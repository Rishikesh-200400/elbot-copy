"""Quick debug script to test generate_answer and see the full traceback."""
import traceback
import sys

try:
    from rag_pipeline import generate_answer
    print("=== Testing info question with session_id ===")
    result = generate_answer("What does the company do?", session_id="debug-session")
    print("SUCCESS:", result["answer"][:200])
except Exception as e:
    print(f"ERROR TYPE: {type(e).__name__}")
    print(f"ERROR MSG: {e}")
    traceback.print_exc()
    sys.exit(1)
