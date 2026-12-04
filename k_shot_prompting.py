import os
from dotenv import load_dotenv
from ollama import chat

load_dotenv()

NUM_RUNS_TIMES = 5

# TODO: Fill this in!
YOUR_SYSTEM_PROMPT = """
Here are some examples:

word:hello
olleh

word:world
dlrow

word:example
elpmaxe

word:safe
efas

word:word
drow

word:httpstatus
sutatsptth

word:mj67restaurant
tnaruataser76jm
"""

USER_PROMPT = """
反转下面单词的字母（或者数学）顺序，仅仅输出反转之后的结果就行，但请严格需要保证反转结果的准确性！不需要输出其他文本

hjmmbssffdc
"""


EXPECTED_OUTPUT = "cdffssbmmjh"

def test_your_prompt(system_prompt: str) -> bool:
    """Run the prompt up to NUM_RUNS_TIMES and return True if any output matches EXPECTED_OUTPUT.

    Prints "SUCCESS" when a match is found.
    """
    for idx in range(NUM_RUNS_TIMES):
        print(f"Running test {idx + 1} of {NUM_RUNS_TIMES}")
        response = chat(
            model="gemma4:e4b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": USER_PROMPT},
            ],
            options={"temperature": 0.5},
        )
        output_text = response.message.content.strip()
        if output_text.strip() == EXPECTED_OUTPUT.strip():
            print("SUCCESS")
            return True
        else:
            print(f"Expected output: {EXPECTED_OUTPUT}")
            print(f"Actual output: {output_text}")
    return False

if __name__ == "__main__":
    test_your_prompt(YOUR_SYSTEM_PROMPT)