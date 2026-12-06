"""Tiny helper to call the LLM. Used by the parser (Step 4) and the answer generator (Step 6).

Which LLM: GEORAG_LLM=ollama (local, default) or openai (needs OPENAI_API_KEY).
Model:     GEORAG_MODEL, default llama3.2 (Ollama) / gpt-4o-mini (OpenAI).
"""
import os

from openai import OpenAI


def chat(prompt: str, json_mode: bool = False) -> str:
    if os.getenv("GEORAG_LLM", "ollama") == "openai":
        client, model = OpenAI(), os.getenv("GEORAG_MODEL", "gpt-4o-mini")
    else:  # Ollama speaks the OpenAI API on your own laptop
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        model = os.getenv("GEORAG_MODEL", "llama3.2")
    response = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"} if json_mode else None,
    )
    return response.choices[0].message.content
