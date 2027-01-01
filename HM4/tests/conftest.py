import os

# llm.py читає ключ при імпорті; load_dotenv не перезаписує це значення, тому тести не витратять токени
os.environ["OPENROUTER_API_KEY"] = "test"
