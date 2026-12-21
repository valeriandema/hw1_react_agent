"""Перевірка, що LLM відповідає. Запуск: python check_llm.py"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model=os.environ["LLM_MODEL"])
response = llm.invoke("Привітайся трьома словами")
print(response.content)
