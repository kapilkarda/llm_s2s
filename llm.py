import aiohttp
import asyncio
import json
from typing import AsyncGenerator

API_BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"

async def call_llm_api(messages: list, temperature: float = 0.7, max_tokens: int = 100) -> AsyncGenerator[str, None]:
    """
    Call the external LLM API with streaming enabled.
    Yields buffered chunks of the generated text.
    """
    payload = {
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True
    }
    
    buffer = ""
    word_count = 0
    MIN_WORDS = 4
    PUNCTUATION = {".", "?", "!", ",", ";", ":"}

    async with aiohttp.ClientSession() as session:
        async with session.post(API_BASE_URL, json=payload) as resp:
            async for line in resp.content:
                if line and line.startswith(b"data: "):
                    data = line[len(b"data: "):].strip()
                    if data == b"[DONE]":
                        if buffer.strip():
                            yield buffer
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            buffer += delta
                            # word_count += delta.count(" ")
                            if (
                                # word_count >= MIN_WORDS
                                # or 
                                (buffer and buffer[-1] in PUNCTUATION)
                            ):
                                yield buffer
                                buffer = ""
                                # word_count = 0
                    except Exception as e:
                        print(f"\nError parsing chunk: {e}")

async def generate_response(prompt: str, temperature: float = 0.7, max_tokens: int = 100) -> AsyncGenerator[str, None]:
    """
    Generate a streaming response for the given prompt using the external API.
    """
    messages = [
        {"role": "system", "content": """You are a helpful assistant that generates short, natural spoken responses for direct Text-to-Speech output. 
Do not include greetings, meta commentary, or instructions. 
Respond in conversational language that sounds natural when spoken aloud. 
Limit the response to 100 tokens or fewer."""},
        {"role": "user", "content": prompt}
    ]
    async for chunk in call_llm_api(messages, temperature, max_tokens):
        yield chunk

async def test(prompt: str):
    print("Testing buffered streaming LLM API integration...")
    async for chunk in generate_response(prompt):
        print(chunk, end="", flush=True)
    print()

if __name__ == "__main__":
    asyncio.run(test("Tell me a funny short story."))
