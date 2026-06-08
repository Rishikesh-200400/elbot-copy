"""Vector store module — manages persistent ChromaDB instance for embeddings."""

import logging
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from config import settings

logger = logging.getLogger(__name__)

# Module-level singletons
_model: SentenceTransformer | None = None
_client = None
_collection = None

def get_model() -> SentenceTransformer:
    """Return the shared sentence-transformer model (lazy-loaded)."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model

def get_collection():
    """Return the ChromaDB collection, initializing if necessary."""
    global _client, _collection
    if _client is None:
        logger.info("Initializing ChromaDB persistent client at %s", settings.CHROMA_PERSIST_DIR)
        _client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        
        # Use cosine distance space
        _collection = _client.get_or_create_collection(
            name="website_knowledge",
            metadata={"hnsw:space": "cosine"}
        )
    return _collection

def update_vector_store(url_to_chunks: dict) -> None:
    """
    Sync the vector store with the scraped website data.
    - Adds new URLs
    - Updates changed URLs
    - Deletes removed URLs
    """
    collection = get_collection()
    model = get_model()
    
    # 1. Fetch current stored metadata to see what exists
    # We retrieve all documents' metadata to build a map of url -> hash
    existing_data = collection.get(include=["metadatas"])
    existing_metadatas = existing_data["metadatas"] or []
    existing_ids = existing_data["ids"] or []
    
    # Map of source URL -> (stored_hash, list of chunk ids)
    stored_urls = {}
    for i, meta in enumerate(existing_metadatas):
        url = meta.get("source")
        doc_hash = meta.get("hash")
        chunk_id = existing_ids[i]
        
        if url not in stored_urls:
            stored_urls[url] = {"hash": doc_hash, "ids": []}
        stored_urls[url]["ids"].append(chunk_id)

    # 2. Compute diffs
    urls_to_add = []
    urls_to_delete = []
    
    for current_url, chunks in url_to_chunks.items():
        if not chunks:
            continue
            
        current_hash = chunks[0].metadata["hash"]
        
        if current_url not in stored_urls:
            # New page
            urls_to_add.append(current_url)
        elif stored_urls[current_url]["hash"] != current_hash:
            # Changed page
            urls_to_delete.append(current_url)
            urls_to_add.append(current_url)
        # Else: unchanged page, do nothing

    for stored_url in stored_urls.keys():
        if stored_url not in url_to_chunks:
            # Deleted page
            urls_to_delete.append(stored_url)

    logger.info("Sync diff: %d pages to add/update, %d pages to remove", len(urls_to_add), len(urls_to_delete))

    # 3. Delete outdated/removed URLs
    if urls_to_delete:
        ids_to_remove = []
        for url in urls_to_delete:
            ids_to_remove.extend(stored_urls[url]["ids"])
        
        if ids_to_remove:
            collection.delete(ids=ids_to_remove)
            logger.info("Deleted %d outdated chunks", len(ids_to_remove))

    # 4. Add new/updated URLs
    if urls_to_add:
        texts_to_embed = []
        metadatas = []
        ids = []
        
        for url in urls_to_add:
            chunks = url_to_chunks[url]
            for i, chunk in enumerate(chunks):
                texts_to_embed.append(chunk.page_content)
                metadatas.append(chunk.metadata)
                ids.append(f"{url}::chunk_{i}")
        
        logger.info("Generating embeddings for %d new/updated chunks...", len(texts_to_embed))
        embeddings = model.encode(texts_to_embed, show_progress_bar=True).tolist()
        
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts_to_embed,
            metadatas=metadatas
        )
        logger.info("Added %d new chunks to vector store", len(ids))
        
    if not urls_to_add and not urls_to_delete:
        logger.info("Website content unchanged. Vector store is up to date.")

def search_similar(query: str, top_k: int | None = None) -> list:
    """
    Search ChromaDB using cosine similarity.
    Returns a list of (Document-like object, score) tuples.
    Score is converted to cosine similarity (1 - distance) for compatibility.
    """
    k = top_k or settings.TOP_K_RESULTS
    collection = get_collection()
    model = get_model()
    
    # Check if empty
    if collection.count() == 0:
        return []
        
    query_vec = model.encode([query]).tolist()[0]
    
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    
    formatted_results = []
    
    if not results["ids"] or not results["ids"][0]:
        return formatted_results
        
    for i in range(len(results["ids"][0])):
        doc_text = results["documents"][0][i]
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        
        # Convert cosine distance to cosine similarity (1 = perfect match, 0 = orthogonal)
        similarity = 1.0 - distance
        
        doc_obj = type("Document", (), {
            "page_content": doc_text,
            "metadata": meta,
        })()
        
        formatted_results.append((doc_obj, float(similarity)))
        
    return formatted_results
