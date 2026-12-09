import pandas as pd
import numpy as np
import langchain_pinecone
import sys
import os
import logging
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pinecone import Pinecone, ServerlessSpec
from pinecone import Pinecone, PineconeAsyncio
from langchain_pinecone import PineconeVectorStore
from src.prompts import prompt,refine_prompt
from dotenv import load_dotenv
load_dotenv()
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")
logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s",datefmt="%Y-%m-%d %H:%M:%S",)

def process_document(filePath:str):
    """this function is used to process the document and return the embeddings"""
    try:
        #load the documents from filePath
        loader = DirectoryLoader(filePath,glob="*.pdf",loader_cls=PyPDFLoader)
        documents = loader.load()

        #devides the documents passed to chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
        text_chunks = text_splitter.split_documents(documents)

        return text_chunks
        
    except Exception as e:
        print(f"exception occcured ie : {e}")

text_chunks = process_document(filePath="Data/")

#creating the pincone index
pc = Pinecone(api_key=os.environ['PINECONE_API_KEY'])
index_name = 'medicalchatbot'

#embedding model initiated
embedding = OllamaEmbeddings(model="nomic-embed-text",base_url="http://localhost:11434",)

if not pc.has_index(index_name):
    pc.create_index(name=index_name,dimension=768,metric='cosine',spec=ServerlessSpec(cloud='aws',region='us-east-1'))

    #converting all the text chunks to the embeddings using ollama embedder
    all_embeddings = []
    for i in range(0, len(text_chunks), 50):
        batch = [
            doc.page_content
            for doc in text_chunks[i:i+50]
        ]
        result = embedding.embed_documents(batch)
        all_embeddings.extend(result)
        print(f"Processed {i+len(batch)}/{len(text_chunks)}")
    print("Total embeddings:", len(all_embeddings))

    #converting all vectore embeddings to pinecone json format
    vectors = []
    for i, (doc, emb) in enumerate(zip(text_chunks, all_embeddings)):
        vectors.append({
            "id": str(i),
            "values": emb,
            "metadata": {
                "text": doc.page_content,
                **doc.metadata
            }
        })
    print("Total vectors prepared:", len(vectors))

    #uploading all the embeddings generated to the pinecone.
    index = pc.Index(index_name)
    index.upsert(vectors=vectors,batch_size=100)
    print("Successfully uploaded to Pinecone!")

#creating docsearch object and returning back the docsearch object
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embedding,
)