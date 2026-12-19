
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# PostgreSQL configuration
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

# Pinecone configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# LLM configuration
LLM_API_KEY = os.getenv("LLM_API_KEY")
