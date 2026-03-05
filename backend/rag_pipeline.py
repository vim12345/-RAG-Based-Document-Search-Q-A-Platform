from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline
from backend.vector_store import get_vector_store


def build_qa_chain(chat_history):
    # Load existing FAISS vector store
    vectorstore = get_vector_store()
    if vectorstore is None:
        raise ValueError("No documents indexed yet. Upload a document first.")

    # ✅ CPU-only FLAN-T5 model (stable)
    text2text_pipeline = pipeline(
        task="text2text-generation",
        model="google/flan-t5-base",
        device=-1,                 # CPU
        max_new_tokens=128,
        temperature=0.0,
        do_sample=False
    )

    llm = HuggingFacePipeline(pipeline=text2text_pipeline)

    # ✅ Strong grounding prompt (prevents wrong answers)
    PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a document question answering system.

Answer the question using ONLY the information provided in the context.
If the answer is not present, reply exactly:
"Not found in document."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        combine_docs_chain_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )

    return qa_chain

