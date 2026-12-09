"""Entry point for the Vercel deployment (see docs/DETAILED_GUIDE.md "Deploy to Vercel").

Vercel's Python runtime imports this module and serves the ``app`` ASGI object. Local runs keep
using ``uvicorn app.main:app``; this file only builds the same application eagerly.
"""

from fastapi import FastAPI

from app.main import create_app

app: FastAPI = create_app()
