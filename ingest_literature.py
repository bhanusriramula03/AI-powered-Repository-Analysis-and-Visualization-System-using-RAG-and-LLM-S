import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from database import book_vault, embeddings
from config import BOOK_COLLECTION

def ingest_books(data_path="data/literature"):
    """
    Scans the literature folder and syncs books to robin_literature.
    """
    if not os.path.exists(data_path):
        os.makedirs(data_path)
        print(f"📁 Created folder: {data_path}. Drop your books there!")
        return

    print(f"📚 Scanning for new literature in {data_path}...")

    # 1. Load PDF and Text files
    loaders = [
        DirectoryLoader(data_path, glob="**/*.pdf", loader_cls=PyPDFLoader),
        DirectoryLoader(data_path, glob="**/*.txt", loader_cls=TextLoader)
    ]

    docs = []
    for loader in loaders:
        docs.extend(loader.load())

    if not docs:
        print("⚠️ No documents found to ingest.")
        return

    print(f"📄 Found {len(docs)} document pages. Chunking...")

    # 2. Strategy: Larger chunks (1500) for books to maintain theoretical context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(docs)
    print(f"✂️ Created {len(chunks)} semantic chunks.")

    # 3. Ingest into robin_literature
    print(f"🚀 Syncing to Qdrant collection: {BOOK_COLLECTION}...")
    book_vault.add_documents(chunks)
    
    print(f"✅ Ingestion Complete! Robin now knows your literature.")

if __name__ == "__main__":
    ingest_books()