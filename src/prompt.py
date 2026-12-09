from langchain_core.prompts import PromptTemplate

prompt_template = """
Answer the question using the following context.

If the answer is not available in the context, 
simply say that you don't know. Do not make up information.

Context:
{context}

Question:
{question}

Answer:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)