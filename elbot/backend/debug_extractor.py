from langchain_core.prompts import ChatPromptTemplate
from rag_pipeline import _build_llm, LEAD_EXTRACTION_PROMPT

llm = _build_llm()
prompt = ChatPromptTemplate.from_messages([
    ("system", LEAD_EXTRACTION_PROMPT),
    ("human", "{question}")
])
response = (prompt | llm).invoke({"question": "Building a premium customer portal app"})
print("--- Extraction response ---")
print(response.content)
print("---------------------------")
