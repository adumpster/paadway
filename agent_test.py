import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# 1. Setup
load_dotenv()

# We use temperature 0 for logical deduction to keep it deterministic
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

def run_deduction_test(evidence_1, evidence_2, claim):
    # This system prompt defines the 'Reasoning Loop' behavior
    system_instruction = """
    You are a logical deduction agent. 
    You will be given two pieces of evidence and a claim.
    Your goal is to follow these steps:
    1. ANALYZE: Break down what the evidences imply.
    2. DEDUCE: Compare the evidences to the claim.
    3. VERDICT: State if the claim is TRUE, FALSE, or UNCERTAIN.
    
    Format your output clearly with these headers.
    """

    # We structure the user input to clearly separate facts from the claim
    user_input = f"""
    EVIDENCE 1: {evidence_1}
    EVIDENCE 2: {evidence_2}
    
    CLAIM TO TEST: {claim}
    """

    messages = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_input)
    ]

    print("\n--- Agent Reasoning Starting ---\n")
    response = llm.invoke(messages)
    print(response.content)

# 3. Testing the Logic
if __name__ == "__main__":
    # Test Case: A classic syllogism
    ev1 = "All students at IIT Guwahati are proficient in coding."
    ev2 = "Aryan is a student at IIT Guwahati."
    test_claim = "Aryan is proficient in coding."

    run_deduction_test(ev1, ev2, test_claim)