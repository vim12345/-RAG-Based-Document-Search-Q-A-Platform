import os
from fastapi import FastAPI, UploadFile, File, Query
from backend.ingest import load_and_split
from backend.vector_store import get_vector_store
from backend.rag_pipeline import build_qa_chain
from backend.rag_engine import build_qa_chain

from backend.config import UPLOAD_DIR

app = FastAPI()
chat_history = []


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())

    docs = load_and_split(file_path)

    get_vector_store(docs)

    return {
        "status": "success",
        "message": f"{file.filename} uploaded and indexed"
    }


@app.post("/ask")
async def ask_question(question: str = Query(...)):
    qa_chain = build_qa_chain(chat_history)

    result = qa_chain.invoke({
        "question": question,
        "chat_history": chat_history
    })

    chat_history.append((question, result["answer"]))

    return {
        "answer": result["answer"],
        "sources": [doc.metadata for doc in result.get("source_documents", [])]
    }

