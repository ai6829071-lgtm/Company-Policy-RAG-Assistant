import os
from pathlib import Path
from dotenv import load_dotenv

from src.document_loader import load_and_split
from src.vector_store import create_retriever
from src.rag import create_chain, ask


def main():
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        print("Copy .env.example to .env and add your OpenAI API key.")
        return

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    pdf_path = project_dir / "data" / "company_policy.pdf"

    # Index once, then reuse the retriever for every question.
    chunks = load_and_split(pdf_path)
    if not chunks:
        print("No text found in the PDF.")
        return

    print("Preparing the vector store...")
    retriever = create_retriever(chunks)
    chain = create_chain(api_key, model_name)
    print(f"RAG ready! Model: {model_name}")

    while True:
        question = input("\nAsk a question (or type exit): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        try:
            answer = ask(question, retriever, chain)
            print("\nAnswer:", answer)
        except Exception as error:
            print("Request failed:", error)
            print("Check your API key, model availability, quota and connection.")


if __name__ == "__main__":
    main()
