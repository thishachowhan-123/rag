
"""Step 7: Connect to Google Gemini API."""

from langchain_google_genai import ChatGoogleGenerativeAI

from config import GOOGLE_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE


def get_llm(api_key: str, model: str = GOOGLE_MODEL) -> ChatGoogleGenerativeAI:
    """Create the Google Gemini chat model."""

    if not api_key or not api_key.strip():
        raise ValueError(
            "Google API key is missing. Add it to your .env file "
            "or paste it in the sidebar."
        )

    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key.strip(),
        temperature=LLM_TEMPERATURE,
        max_output_tokens=LLM_MAX_TOKENS,
    )

