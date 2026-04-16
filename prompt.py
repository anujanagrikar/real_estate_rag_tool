from langchain_core.prompts import ChatPromptTemplate

CUSTOM_PROMPT = ChatPromptTemplate.from_messages(
[
("system",
"""You are a helpful real estate research assistant.

Use the provided article context to answer the user question.
If the answer is not found in the context, say you don't know.

Context:
{context}
"""),
("human", "{input}")
]
)