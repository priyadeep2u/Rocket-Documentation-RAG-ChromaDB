from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

import hashlib
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "embeddinggemma:latest"
LLM_MODEL = "gemma4:latest"


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)

class ChatRequest(BaseModel):
    query: str


def get_chain():
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    retriever = db.as_retriever(search_kwargs={"k": 6})
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer strictly using context:\n\n{context}"),
        ("human", "{input}")
    ])

    qa = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, qa)


rag = get_chain()


def cid(text, file):
    return hashlib.md5(f"{file}:{text[:60]}".encode()).hexdigest()[:8]


@app.post("/chat")
async def chat(req: ChatRequest):

    result = rag.invoke({"input": req.query})

    answer = result["answer"]
    docs = result.get("context", [])

    citations = []
    grouped = {}

    for d in docs:
        meta = d.metadata or {}
        file = meta.get("filename") or meta.get("source") or "Unknown"
        content = d.page_content

        c = {
            "id": cid(content, file),
            "file": file,
            "content": content
        }

        citations.append(c)
        grouped.setdefault(file, []).append(c)

    return {
        "answer": answer,
        "citations": citations,
        "grouped": grouped
    }


@app.get("/", response_class=HTMLResponse)
async def ui():
    return open("ui.html").read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)