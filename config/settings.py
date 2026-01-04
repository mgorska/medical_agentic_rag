"""
Configuration settings for the Agentic RAG system.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# LLM Settings
LLM_MODEL = "gpt-3.5-turbo"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 2048

# Retrieval Settings
TOP_K_RETRIEVAL = 5
SIMILARITY_THRESHOLD = 0.5

# Data Settings
SAMPLE_SIZE = 500
RANDOM_STATE = 0

# Collections
COLLECTIONS = {
    "medical_qa": "medical_q_n_a",
    "medical_device": "medical_device_manuals"
}
