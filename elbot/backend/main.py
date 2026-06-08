"""FastAPI application — main entry-point for the RAG chatbot backend."""

import logging
import time
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from config import settings
from web_scraper import scrape_website
from vector_store import update_vector_store, get_collection
from rag_pipeline import generate_answer

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ── Background Sync Task ──────────────────────────────────────────────────────
async def sync_loop():
    """Background task to periodically scrape and update the knowledge base."""
    # We use a while loop that sleeps for the configured interval
    sleep_seconds = settings.SYNC_INTERVAL_HOURS * 3600
    
    while True:
        logger.info("Starting scheduled website synchronization...")
        t0 = time.time()
        try:
            url_to_chunks = await scrape_website()
            update_vector_store(url_to_chunks)
            elapsed = time.time() - t0
            logger.info("Synchronization completed in %.1fs", elapsed)
            
            # Update app state for health endpoint
            app.state.indexed = True
            
        except Exception as exc:
            logger.error("Failed to synchronize website: %s", exc, exc_info=True)
            # If we fail the very first time, we mark it as not indexed
            if not getattr(app.state, "indexed", False):
                app.state.indexed = False

        logger.info("Next sync in %d hours.", settings.SYNC_INTERVAL_HOURS)
        await asyncio.sleep(sleep_seconds)


# ── Startup / Shutdown ────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the background sync task on application startup."""
    logger.info("=" * 60)
    logger.info("  RAG Chatbot (Web Sync) — Starting up")
    logger.info("=" * 60)

    # Initialize app state
    app.state.indexed = False

    # Start the sync task in the background
    sync_task = asyncio.create_task(sync_loop())
    app.state.sync_task = sync_task

    yield  # app is running

    logger.info("Shutting down … cancelling sync task.")
    sync_task.cancel()
    try:
        await sync_task
    except asyncio.CancelledError:
        pass


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Company RAG Chatbot",
    description="AI chatbot that answers questions from company website data.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the frontend to talk to the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend
app.mount("/static", StaticFiles(directory="../frontend"), name="static")


# ── Request / Response models ────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class SourceInfo(BaseModel):
    chunk: int
    page: str | int
    relevance: float
    preview: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo] = []


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_frontend():
    """Serve the frontend HTML."""
    return FileResponse("../frontend/index.html")


@app.get("/health")
async def health_check():
    """Health check — also reports indexing status."""
    try:
        collection = get_collection()
        chunks = collection.count()
        # Find unique URLs in metadata
        metadatas = collection.get(include=["metadatas"])["metadatas"] or []
        unique_urls = len(set(meta.get("source") for meta in metadatas if meta and "source" in meta))
    except Exception:
        chunks = 0
        unique_urls = 0

    return {
        "status": "healthy",
        "indexed": getattr(app.state, "indexed", False),
        "chunks": chunks,
        "scraped_pages": unique_urls,
        "model": settings.LLM_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a user question using the RAG pipeline."""
    question = request.message.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if not getattr(app.state, "indexed", False):
        # Even if not fully indexed, if we have chunks in DB from a previous run, allow it.
        try:
            if get_collection().count() > 0:
                pass
            else:
                raise ValueError
        except Exception:
            raise HTTPException(
                status_code=503,
                detail="Knowledge base is syncing. Please try again in a few moments.",
            )

    try:
        result = generate_answer(question, session_id=request.session_id)
        # Validate and serialize result using ChatResponse Pydantic model inside the try block
        response_model = ChatResponse(**result)
        # In Pydantic v2 use model_dump(), in v1 dict() is standard. We support both.
        response_data = (
            response_model.model_dump()
            if hasattr(response_model, "model_dump")
            else response_model.dict()
        )
        return JSONResponse(status_code=200, content=response_data)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"CHAT ERROR: {exc}", flush=True)
        logger.error("Error generating answer: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal error generating answer: {str(exc)}"}
        )
