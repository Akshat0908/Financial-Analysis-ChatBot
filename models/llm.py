import os
import sys
from langchain_openai import ChatOpenAI
from config.config import Config

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def get_chatgroq_model():
    """
    Initialize and return the chat model.
    Previously returned Groq, now returns OpenRouter via OpenAI client.
    """
    try:
        # We use a reliable, fast free tier model on OpenRouter.
        # "google/gemini-2.0-flash-exp:free" or "google/gemini-1.5-flash-8b"
        model = ChatOpenAI(
            openai_api_key=Config.OPENROUTER_API_KEY,
            openai_api_base="https://openrouter.ai/api/v1",
            model_name="google/gemini-2.0-flash-exp:free",
        )
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to initialize OpenRouter model: {str(e)}")
