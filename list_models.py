import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("GROQ_API_KEY")
print("key loaded:", bool(key), "| starts with gsk_:", bool(key) and key.startswith("gsk_"))

from groq import Groq

client = Groq(api_key=key)
models = client.models.list()
print("model count:", len(models.data))
for m in models.data:
    print(m.id)