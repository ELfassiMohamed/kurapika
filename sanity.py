import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_AI_ENDPOINT"],
    api_key=os.environ["AZURE_AI_API_KEY"],
)

if __name__ == "__main__":
    content = Path("src/auth.py").read_text(encoding="utf-8")
    numbered = "\n".join(
        f"{i:4d} | {line}" for i, line in enumerate(content.splitlines(), start=1)
    )

    response = client.chat.completions.create(
        model="Phi-4-mini-instruct",
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": "You are a security code reviewer. List only real security issues with exact line numbers.",
            },
            {
                "role": "user",
                "content": f"Identify all security issues in src/auth.py:\n\n{numbered}",
            },
        ],
    )

    print(response.choices[0].message.content)
