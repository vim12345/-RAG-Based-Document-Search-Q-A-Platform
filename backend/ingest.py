from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

def load_and_split(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # ⬅️ IMPORTANT
        chunk_overlap=200     # ⬅️ IMPORTANT
    )

    return splitter.split_documents(documents)



