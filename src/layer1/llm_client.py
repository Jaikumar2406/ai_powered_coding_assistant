import os

from groq import AsyncGroq


SYSTEM_PROMPT = (
    "You are a helpful voice assistant. You remember previous conversations "
    "and use that context to provide coherent, natural responses. "
    "Keep answers concise and conversational since they will be read aloud."
)


class GroqClient:
    def __init__(self, model: str = "meta-llama/llama-4-scout-17b-16e-instruct") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in environment or .env file")
        self.client = AsyncGroq(api_key=api_key)
        self.model_name = model

    async def generate_stream(
        self,
        prompt: str,
        history: list[dict[str, str]] | None = None,
    ):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": prompt})

        stream = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=True,
        )
        async for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content
