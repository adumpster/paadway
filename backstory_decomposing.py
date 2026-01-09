import os
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List

# 1. Setup Environment & Model
load_dotenv()
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0  # Zero temperature for deterministic logic
)

# 2. Define the Schema for a Claim
class AtomicClaim(BaseModel):
    claim: str = Field(description="A single, standalone fact about the character.")
    category: str = Field(description="Type: e.g., Family, Event, Location, Trait.")

class DecomposedBackstory(BaseModel):
    claims: List[AtomicClaim]

# 3. Create the Agent
def get_backstory_decomposer():
    parser = JsonOutputParser(pydantic_object=DecomposedBackstory)

    system_instruction = """
    You are a Narrative Forensic Agent. 
    Your job is to break a hypothetical backstory into 'Atomic Claims'. 
    An Atomic Claim is a single fact that can be independently verified against a 100k-word novel.
    
    Use the 'Caption' to understand the context of the claims.
    Format your output as a JSON object following the schema provided.
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction + "\n\n{format_instructions}"),
        ("user", "Character: {char}\nCaption: {caption}\nContent: {content}")
    ]).partial(format_instructions=parser.get_format_instructions())

    return prompt | llm | parser

# 4. Testing with your train.csv
def test_on_samples(file_path="train.csv", n=3):
    df = pd.read_csv(file_path)
    agent = get_backstory_decomposer()
    
    for i in range(n):
        row = df.iloc[i]
        # Handle cases where caption is missing
        caption_text = row['caption'] if pd.notna(row['caption']) else "General History"
        
        print(f"--- Processing: {row['char']} (ID: {row['id']}) ---")
        try:
            result = agent.invoke({
                "char": row['char'],
                "caption": caption_text,
                "content": row['content']
            })
            
            for idx, item in enumerate(result['claims']):
                print(f"[{item['category']}] Claim: {item['claim']}")
        except Exception as e:
            print(f"Error: {e}")
        print("\n")

# To run the test:
test_on_samples()