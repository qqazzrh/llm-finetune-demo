"""
demo.py — Try your fine-tuned PM interview coach from the command line.

Usage:
    python demo.py
    python demo.py "How do you measure the ROI of a fine-tuning investment?"
"""

import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL_ID = "ft:gpt-3.5-turbo-0125:personal:pm-interview-coach:DVEU8KqR"

DEFAULT_QUESTION = "Tell me about a time you had to make a build vs. buy decision for an AI feature."

def ask(question: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[{"role": "user", "content": question}],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_QUESTION
    print(f"\nQuestion: {question}\n")
    print("-" * 60)
    print(ask(question))
    print("-" * 60)
