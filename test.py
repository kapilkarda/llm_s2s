import aiohttp
import asyncio
import json

API_BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"

async def main():
    payload = {
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Tell me a joke."}
        ],
        "stream": True
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(API_BASE_URL, json=payload) as resp:
            async for line in resp.content:
                if line:
                    try:
                        # OpenAI streaming format sends "data: ..." lines
                        if line.startswith(b"data: "):
                            data = line[len(b"data: "):].strip()
                            if data == b"[DONE]":
                                break
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                print(delta, end="", flush=True)
                    except Exception as e:
                        print(f"\nError: {e}")

asyncio.run(main())
