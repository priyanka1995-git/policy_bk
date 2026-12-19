from dotenv import load_dotenv
import os

load_dotenv(override=True)

key = os.getenv("GROQ_API_KEY")

if key:
    print("API key found")
    print("Length:", len(key))
    print("Starts with:", key[:5])
else:
    print("API key NOT found")