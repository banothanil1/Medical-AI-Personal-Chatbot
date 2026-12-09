import os
import logging
from langchain_ollama import ChatOllama
from store_index import docsearch
from dotenv import load_dotenv
from src.prompt import PROMPT
load_dotenv()
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")
logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s",datefmt="%Y-%m-%d %H:%M:%S",)

def process_query(query:str):
        """this function is used to process the query and return the answer """
        try:
            retriver = docsearch.as_retriever(
                search_kwargs={"k": 3}
            )

            llm = ChatOllama(
                model="qwen3.5:0.8b",
                base_url="http://localhost:11434",
                temperature=0.3,
                num_ctx=8192,
                num_predict=300,
                reasoning=False,
            )

            results = retriver.invoke(query)

            context = "\n\n".join(
                doc.page_content for doc in results
            )

            formatted_prompt = PROMPT.format(
                context=context,
                question=query
            )

            response = llm.invoke(formatted_prompt)
            print(response.content)
            return response.content

        except Exception as e:
            print("exception occcured ie : {e}")

process_query("what kind of compensation and benifit plans does Mr.Anil Banoth have in ishan technologies?")