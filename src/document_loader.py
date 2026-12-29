from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split(pdf_path):
    # 1. Load the PDF as documents (text + metadata).
    documents = PyPDFLoader(str(pdf_path)).load()

    # 2. Split the documents into small chunks (characters).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)

    print(f"Loaded {len(documents)} pages and created {len(chunks)} chunks.")
    return chunks
