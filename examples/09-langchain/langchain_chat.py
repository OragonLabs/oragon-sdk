"""Use Oragon behind LangChain, through its OpenAI-compatible API.

    pip install oragon langchain-openai
    oragon serve qwen2.5-1.5b          # in another terminal
    python examples/09-langchain/langchain_chat.py
"""

import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url=os.environ.get("ORAGON_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.environ.get("ORAGON_AUTH_TOKEN", "local"),
    model="qwen2.5-1.5b",
    temperature=0,
)

reply = llm.invoke([
    SystemMessage(content="You explain things to new programmers in two sentences."),
    HumanMessage(content="What is a REST API?"),
])
print(reply.content)
