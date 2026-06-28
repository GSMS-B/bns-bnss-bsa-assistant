import os
import json
import time
import pickle
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# Configuration
DATA_PATH = "data/indian-legal-sections-bns-bnss-bsa-2023_hierarchical.json"
CHROMA_DB_DIR = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} chunks.")
    return data

def build_index():
    start_time = time.time()
    
    # 1. Load data
    chunks = load_data(DATA_PATH)
    
    # 2. Initialize Embedding Model (nomic requires specific settings)
    print(f"Initializing embedding model: {EMBEDDING_MODEL}...")
    # nomic requires trust_remote_code=True for v1.5
    model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
    
    # 3. Prepare data for ChromaDB
    print("Preparing data for ChromaDB...")
    ids = []
    documents = []
    embeddings = []
    metadatas = []
    
    for chunk in chunks:
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"]) # We store the original text in the DB, not prefixed
        
        # Prepare metadata, ChromaDB metadata values must be strings, ints, or floats
        # Handle null values in metadata
        metadata = {
            "chunk_id": chunk["chunk_id"],
            "section_number": chunk["section_number"],
            "section_title": chunk["section_title"],
            "chapter": chunk["chapter"],
            "act": chunk["act"],
            "source_label": chunk["source_label"],
            "is_sub_chunk": bool(chunk["is_sub_chunk"]),
            "original_chunk_id": chunk["original_chunk_id"]
        }
        
        if chunk.get("sub_part") is not None:
            metadata["sub_part"] = int(chunk["sub_part"])
            
        metadatas.append(metadata)
        
    print("Generating embeddings... this may take a few minutes.")
    # nomic requires "search_document: " prefix for indexing
    texts_to_embed = ["search_document: " + c["text"] for c in chunks]
    embeddings = model.encode(texts_to_embed, show_progress_bar=True).tolist()
    
    # 4. Store in ChromaDB
    print(f"Storing in ChromaDB at {CHROMA_DB_DIR}...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    
    # Delete collection if it exists to avoid duplicates on re-run
    try:
        client.delete_collection(name="legal_chunks")
    except:
        pass
        
    collection = client.create_collection(name="legal_chunks")
    
    # Batch add to ChromaDB
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    # 5. Build BM25 Index
    print("Building BM25 index...")
    tokenized_corpus = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # Save BM25 index and the raw chunks (so we have the data for filtered BM25 later)
    print(f"Saving BM25 index to {BM25_INDEX_PATH}...")
    with open(BM25_INDEX_PATH, 'wb') as f:
        pickle.dump({
            "bm25": bm25,
            "chunks": chunks 
        }, f)
        
    elapsed = time.time() - start_time
    print(f"\nIndexing complete in {elapsed:.2f} seconds.")
    print(f"Total chunks indexed: {collection.count()}")
    
    # 6. Sample Query Test
    print("\n--- Sample Query Test ---")
    test_query = "What is the punishment for murder?"
    print(f"Query: '{test_query}'")
    
    # nomic requires "search_query: " prefix for queries
    test_embedding = model.encode(["search_query: " + test_query]).tolist()
    results = collection.query(
        query_embeddings=test_embedding,
        n_results=1
    )
    
    if results['documents'] and results['documents'][0]:
        top_match = results['documents'][0][0]
        top_metadata = results['metadatas'][0][0]
        print(f"Top result: {top_metadata['act']} - Section {top_metadata['section_number']}: {top_metadata['section_title']}")
        print(f"Snippet: {top_match[:150]}...")
    else:
        print("No results found.")

if __name__ == "__main__":
    # Ensure data directory exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        print("Please ensure the data file is placed in the 'data' directory.")
        exit(1)
        
    build_index()
