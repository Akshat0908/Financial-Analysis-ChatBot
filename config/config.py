import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

class Config:
    # LLM API Keys
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    
    # Optional search keys
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
