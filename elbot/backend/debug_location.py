"""Manually trigger a scrape + index, then test location query."""
import asyncio
import sys
import traceback

async def main():
    from web_scraper import scrape_website
    from vector_store import update_vector_store, get_collection, search_similar

    print("=== Starting website scrape ===")
    try:
        url_to_chunks = await scrape_website()
    except Exception as e:
        print(f"SCRAPE FAILED: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"\nScraped {len(url_to_chunks)} pages:")
    for url, chunks in url_to_chunks.items():
        print(f"  {url}  ->  {len(chunks)} chunks")

    if not url_to_chunks:
        print("\nNo content scraped! The website may be unreachable or blocking requests.")
        sys.exit(1)

    print("\n=== Updating vector store ===")
    update_vector_store(url_to_chunks)

    collection = get_collection()
    print(f"Vector store now has {collection.count()} chunks\n")

    # Test location queries
    print("=== Testing location queries ===")
    for query in ["where are you located", "location", "address", "contact"]:
        results = search_similar(query, top_k=3)
        print(f"\nQuery: '{query}'  ->  {len(results)} results")
        for doc, score in results:
            print(f"  score={score:.3f}  source={doc.metadata.get('source','?')}")
            preview = doc.page_content[:200].replace("\n", " ")
            print(f"  preview: {preview}")

asyncio.run(main())
