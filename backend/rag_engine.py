from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from backend.vector_store import get_vector_store

def build_qa_chain(chat_history):
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        "google/flan-t5-base"
    )

    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        truncation=True
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    vectorstore = get_vector_store()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # ✅ FORCE 2+ LINE ANSWERS
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a helpful cloud computing assistant.

Using ONLY the information from the context below,
answer the question in **at least two full sentences**.
Explain clearly and do not give a one-line answer.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt}
    )

# from langchain.chains import ConversationalRetrievalChain
# from langchain_huggingface import HuggingFacePipeline
# from transformers import pipeline
# from backend.vector_store import get_vector_store

# def build_qa_chain():
#     pipe = pipeline(
#         "text2text-generation",
#         model="google/flan-t5-base",
#         max_new_tokens=200,
#         temperature=0.3,
#         device=-1   # CPU only
#     )

#     llm = HuggingFacePipeline(pipeline=pipe)

#     vectorstore = get_vector_store()

#     return ConversationalRetrievalChain.from_llm(
#         llm=llm,
#         retriever=vectorstore.as_retriever(k=4),
#         return_source_documents=True
#     )
