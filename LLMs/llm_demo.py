from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
load_dotenv()

# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash"
# )

model = init_chat_model(
    "auto",
    model_provider="openrouter",
)

response = model.invoke("what is capital of france?")  

print(response.text)