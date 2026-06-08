"""Test script for Staff Augmentation Lead Qualification Workflow with rate limit delay and safe printing."""
import sys
import os
import time

# Ensure we can import modules from backend
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_pipeline import generate_answer

def safe_print(*args):
    text = " ".join(str(a) for a in args)
    # Encode with replacement to handle console encoding limits
    enc = sys.stdout.encoding or 'utf-8'
    print(text.encode(enc, errors='replace').decode(enc))

def call_generate(question, session_id):
    safe_print(f"Waiting to avoid Groq rate limits... calling with: '{question[:30]}'")
    time.sleep(3)  # Sleep 3 seconds between LLM queries to avoid hitting TPM limit
    return generate_answer(question, session_id=session_id)

def run_test():
    safe_print("==================================================")
    safe_print("TEST 1: Step-by-Step Lead Collection and Validation")
    safe_print("==================================================")
    
    session_id = "test-session-1"
    
    # 1. Trigger the workflow
    res1 = call_generate("We need developers", session_id=session_id)
    safe_print("User: We need developers")
    safe_print("Bot:", res1["answer"])
    assert "assist with your staffing requirements" in res1["answer"]
    assert "May I know your name?" in res1["answer"]
    
    # 2. Provide Name
    res2 = call_generate("Alice", session_id=session_id)
    safe_print("\nUser: Alice")
    safe_print("Bot:", res2["answer"])
    assert "company name" in res2["answer"].lower()
    
    # 3. Provide Company
    res3 = call_generate("Google", session_id=session_id)
    safe_print("\nUser: Google")
    safe_print("Bot:", res3["answer"])
    assert "business email address" in res3["answer"].lower()
    
    # 4. Provide invalid email
    res4 = call_generate("invalid-email-address", session_id=session_id)
    safe_print("\nUser: invalid-email-address")
    safe_print("Bot:", res4["answer"])
    assert "valid" in res4["answer"].lower() and "email" in res4["answer"].lower()
    
    # 5. Provide valid email
    res5 = call_generate("alice@google.com", session_id=session_id)
    safe_print("\nUser: alice@google.com")
    safe_print("Bot:", res5["answer"])
    assert "contact number" in res5["answer"].lower() or "phone" in res5["answer"].lower()
    
    # 6. Provide valid phone
    res6 = call_generate("+1 (123) 456-7890", session_id=session_id)
    safe_print("\nUser: +1 (123) 456-7890")
    safe_print("Bot:", res6["answer"])
    assert "skills" in res6["answer"].lower() or "technologies" in res6["answer"].lower()
    
    # 7. Provide Skills
    res7 = call_generate("React, Python, Node.js", session_id=session_id)
    safe_print("\nUser: React, Python, Node.js")
    safe_print("Bot:", res7["answer"])
    assert "experience" in res7["answer"].lower()
    
    # 8. Provide Experience Level
    res8 = call_generate("Senior (5+ years)", session_id=session_id)
    safe_print("\nUser: Senior (5+ years)")
    safe_print("Bot:", res8["answer"])
    assert "how many resources" in res8["answer"].lower() or "resource count" in res8["answer"].lower()
    
    # 9. Provide Resource Count
    res9 = call_generate("3 developers", session_id=session_id)
    safe_print("\nUser: 3 developers")
    safe_print("Bot:", res9["answer"])
    assert "duration" in res9["answer"].lower()
    
    # 10. Provide Duration
    res10 = call_generate("6 months", session_id=session_id)
    safe_print("\nUser: 6 months")
    safe_print("Bot:", res10["answer"])
    assert "confirm your staffing requirements" in res10["answer"].lower()
    assert "Alice" in res10["answer"]
    assert "Google" in res10["answer"]
    assert "alice@google.com" in res10["answer"]
    assert "React, Python, Node.js" in res10["answer"]
    assert "Senior" in res10["answer"]
    assert "3" in res10["answer"]
    assert "6 months" in res10["answer"]
    
    # 11. Confirm and Save
    res11 = call_generate("Yes, correct", session_id=session_id)
    safe_print("\nUser: Yes, correct")
    safe_print("Bot:", res11["answer"])
    assert "thank you for sharing your staffing requirements" in res11["answer"].lower()
    
    safe_print("\nTest 1 passed successfully!\n")

    safe_print("==================================================")
    safe_print("TEST 2: Multi-field Extraction in Single Message")
    safe_print("==================================================")
    
    session_id2 = "test-session-2"
    msg = (
        "We are looking for 5 senior React developers for a 12-month contract. "
        "I am Bob from Microsoft. Reach out to me at bob@microsoft.com or +447123456789."
    )
    
    res_multi = call_generate(msg, session_id=session_id2)
    safe_print("User:", msg)
    safe_print("Bot:", res_multi["answer"])
    
    assert "confirm your staffing requirements" in res_multi["answer"].lower()
    assert "Bob" in res_multi["answer"]
    assert "Microsoft" in res_multi["answer"]
    assert "bob@microsoft.com" in res_multi["answer"]
    assert "+447123456789" in res_multi["answer"]
    assert "React" in res_multi["answer"]
    assert "Senior" in res_multi["answer"]
    assert "5" in res_multi["answer"]
    assert "12-month" in res_multi["answer"] or "12 month" in res_multi["answer"]
    
    # Update field during confirmation
    res_update = call_generate("Wait, change company to LinkedIn and duration to 6 months", session_id=session_id2)
    safe_print("\nUser: Wait, change company to LinkedIn and duration to 6 months")
    safe_print("Bot:", res_update["answer"])
    assert "LinkedIn" in res_update["answer"]
    assert "6 months" in res_update["answer"]
    assert "Microsoft" not in res_update["answer"]
    
    # Submit update
    res_final = call_generate("Yes", session_id=session_id2)
    safe_print("\nUser: Yes")
    safe_print("Bot:", res_final["answer"])
    assert "thank you for sharing your staffing requirements" in res_final["answer"].lower()
    
    safe_print("\nTest 2 passed successfully!\n")

if __name__ == "__main__":
    run_test()
