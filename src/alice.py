import os
import asyncio
import chainlit as cl
from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(".env"))
DB_DIR = "./db"
LLM_MODEL_NAME = "text-davinci-003"
EMBEDDING_MODEL_NAME = "text-embedding-ada-002"
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

prompt_template = """
You are a helpful assistant that truthfully respond to a user's query about 
the book Alice in Wonderland.

User's query: {query}

If you don't know the answer, simply answer: I don't know. 
Most importantly, do not respond with false information.
"""

prompt = PromptTemplate(
    input_variables=['query'],
    template=prompt_template
)

@cl.on_message
def main(query: str):
    retriever = None
    embeddings = OpenAIEmbeddings(openai_api_key=os.environ['OPENAI_API_KEY'], model=EMBEDDING_MODEL_NAME)

    if not os.path.exists(DB_DIR):
        loader = DirectoryLoader(path="../data/", glob="**/*.txt")
        docs = loader.load()
        text_chunks = CharacterTextSplitter(chunk_size=400, chunk_overlap=20).split_documents(documents=docs)
        vectordb = Chroma.from_documents(text_chunks, embeddings, persist_directory="./db")
    else:
        vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    retriever = vectordb.as_retriever(search_type='mmr')
    qa = RetrievalQA.from_chain_type(llm=OpenAI(model=LLM_MODEL_NAME, temperature=0.0),
                                     chain_type='stuff',
                                     retriever=retriever,
                                     return_source_documents=True)
    
    try: 
        answer = qa({'query': query})
        response = f"{answer['result']}\n"
        for doc in answer['source_documents']:
            tabbed_content = doc.page_content.replace("\n","")
            response += f"\n\t{doc.metadata['source']}: {tabbed_content[:60]}"
    except Exception as e:
        response = f"I don't know. Please ask another question. {e}"
    asyncio.run(cl.Message(content=response).send())

@cl.on_chat_start
def start():
    asyncio.run(cl.Message(content="Ask me anything about Alice's Adventure in Wonderland").send())