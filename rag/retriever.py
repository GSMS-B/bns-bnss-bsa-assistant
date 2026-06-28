import os
from rank_bm25 import BM25Okapi

def get_embedding(embed_model, text):
    # nomic requires "search_query: " prefix for queries
    return embed_model.encode(["search_query: " + text])[0].tolist()

def rrf_fusion(lists_of_results, k=60):
    """
    Reciprocal Rank Fusion.
    list_of_results: List of lists of chunks.
    Returns: List of chunks sorted by RRF score.
    """
    rrf_scores = {}
    chunk_map = {}
    
    for ranked_list in lists_of_results:
        for rank, chunk in enumerate(ranked_list):
            chunk_id = chunk["chunk_id"]
            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = 0
                chunk_map[chunk_id] = chunk
            # RRF formula
            rrf_scores[chunk_id] += 1.0 / (rank + 1 + k)
            
    # Sort by score descending
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [chunk_map[item[0]] for item in sorted_items]

def get_chunks_from_chroma_results(results):
    chunks = []
    if results['documents'] and len(results['documents']) > 0:
        for i in range(len(results['documents'][0])):
            chunk = results['metadatas'][0][i]
            chunk['text'] = results['documents'][0][i]
            chunks.append(chunk)
    return chunks

def apply_parent_child_retrieval(chunks, chroma_collection):
    final_chunks = []
    processed_original_ids = set()
    
    for c in chunks:
        orig_id = c.get("original_chunk_id")
        
        # Reconstruct parent if it's a sub-chunk
        if c.get("is_sub_chunk") and orig_id:
            if orig_id in processed_original_ids:
                continue 
            processed_original_ids.add(orig_id)
            
            results = chroma_collection.get(where={"original_chunk_id": orig_id})
            if results and results.get('documents'):
                siblings = []
                for i in range(len(results['documents'])):
                    meta = results['metadatas'][i]
                    meta['text'] = results['documents'][i]
                    siblings.append(meta)
                
                siblings = sorted(siblings, key=lambda x: x.get("sub_part", 0))
                
                parent_chunk = siblings[0].copy()
                parent_chunk["is_sub_chunk"] = False 
                parent_chunk["text"] = "\n\n".join([s["text"] for s in siblings])
                final_chunks.append(parent_chunk)
            else:
                final_chunks.append(c)
        else:
            if orig_id:
                if orig_id in processed_original_ids:
                    continue
                processed_original_ids.add(orig_id)
            final_chunks.append(c)
            
    return final_chunks

def route_a(section_numbers, acts, chroma_collection):
    """Direct Lookup"""
    print("Executing Route A: Direct Lookup")
    where_clause = None
    
    if len(acts) > 0:
        # If acts specified, combine with AND
        where_clause = {
            "$and": [
                {"act": {"$in": acts}},
                {"section_number": {"$in": section_numbers}}
            ]
        }
    else:
        where_clause = {"section_number": {"$in": section_numbers}}
        
    results = chroma_collection.get(where=where_clause)
    
    chunks = []
    if results['documents']:
        for i in range(len(results['documents'])):
            chunk = results['metadatas'][i]
            chunk['text'] = results['documents'][i]
            chunks.append(chunk)
            
    return chunks

def route_b(keywords, question, acts, chroma_collection, bm25_data, embed_model):
    """Filtered Hybrid Search"""
    print("Executing Route B: Filtered Hybrid Search")
    
    # We only support single act filter properly via "$in", but if exact match is required:
    # We will use "$in" to match any of the acts specified.
    act_filter = {"act": {"$in": acts}}
    
    # Dense search on filtered set
    embedding = get_embedding(embed_model, question)
    dense_results = chroma_collection.query(
        query_embeddings=[embedding],
        where=act_filter,
        n_results=8
    )
    dense_chunks = get_chunks_from_chroma_results(dense_results)
    
    # Sparse search (BM25) on filtered set
    all_chunks = bm25_data["chunks"]
    filtered_corpus = [c for c in all_chunks if c["act"] in acts]
    
    if len(filtered_corpus) > 0:
        bm25_filtered = BM25Okapi([c["text"].lower().split() for c in filtered_corpus])
        scores = bm25_filtered.get_scores([k.lower() for k in keywords])
        # Get top 8
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:8]
        sparse_chunks = [filtered_corpus[i] for i in top_indices if scores[i] > 0]
    else:
        sparse_chunks = []
        
    # Merge using RRF
    merged = rrf_fusion([dense_chunks, sparse_chunks])
    
    route_details = {
        "act_filter": ", ".join(acts),
        "bm25_candidates": len(sparse_chunks),
        "dense_candidates": len(dense_chunks),
        "chunks_after_rrf": min(3, len(merged)),
        "route_letter": "B"
    }
    
    return merged[:3], route_details

def route_c(keywords, question, chroma_collection, bm25_data, embed_model):
    """Full Hybrid Search"""
    print("Executing Route C: Full Hybrid Search")
    
    # Dense search
    embedding = get_embedding(embed_model, question)
    dense_results = chroma_collection.query(
        query_embeddings=[embedding],
        n_results=8
    )
    dense_chunks = get_chunks_from_chroma_results(dense_results)
    
    # Sparse search
    all_chunks = bm25_data["chunks"]
    bm25 = bm25_data["bm25"]
    scores = bm25.get_scores([k.lower() for k in keywords])
    
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:8]
    sparse_chunks = [all_chunks[i] for i in top_indices if scores[i] > 0]
    
    merged = rrf_fusion([dense_chunks, sparse_chunks])
    
    route_details = {
        "act_filter": "None",
        "bm25_candidates": len(sparse_chunks),
        "dense_candidates": len(dense_chunks),
        "chunks_after_rrf": min(3, len(merged)),
        "route_letter": "C"
    }
    
    return merged[:3], route_details

def retrieve(structured_query, chroma_collection, bm25_data, embed_model, question):
    section_numbers = structured_query.get("section_numbers", [])
    acts = structured_query.get("acts", [])
    keywords = structured_query.get("keywords", [])
    
    if section_numbers:
        chunks = route_a(section_numbers, acts, chroma_collection)
        route_details = {
            "act_filter": ", ".join(acts) if acts else "None",
            "bm25_candidates": 0,
            "dense_candidates": 0,
            "chunks_after_rrf": len(chunks),
            "route_letter": "A"
        }
        route_name = "Direct lookup"
    elif acts:
        chunks, route_details = route_b(keywords, question, acts, chroma_collection, bm25_data, embed_model)
        route_name = "Filtered hybrid search"
    else:
        chunks, route_details = route_c(keywords, question, chroma_collection, bm25_data, embed_model)
        route_name = "Full hybrid search"
        
    # Apply Parent-Child Retrieval to reconstruct full sections
    chunks = apply_parent_child_retrieval(chunks, chroma_collection)
        
    print(f"\n--- PHASE 2 & 3: RETRIEVAL ---")
    print(f"Route selected: {route_name} ({route_details['route_letter']})")
    print(f"BM25 Candidates: {route_details.get('bm25_candidates', 0)}")
    print(f"Dense Candidates: {route_details.get('dense_candidates', 0)}")
    print(f"Final Chunks passing RRF: {len(chunks)}")
    for i, c in enumerate(chunks[:3]):
        print(f"  Hit {i+1}: {c.get('act', 'N/A')} - Section {c.get('section_number', 'N/A')}")
        
    return chunks, route_name, route_details
