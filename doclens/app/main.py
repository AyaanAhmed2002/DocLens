"""
FastAPI application entry point.

Run with:  uvicorn doclens.app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from doclens.app.dependencies import startup
from doclens.app.routes import upload, status, ask


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks before the app starts serving."""
    startup()
    yield


app = FastAPI(
    title="DocLens API",
    description="Multimodal Document and Report Analyst",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow Streamlit frontend on any port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount route modules
app.include_router(upload.router, tags=["Upload"])
app.include_router(status.router, tags=["Status"])
app.include_router(ask.router, tags=["Ask"])


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "DocLens"}
