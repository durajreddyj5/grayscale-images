"""Production WSGI entrypoint for Gunicorn / Render."""

from app import app

__all__ = ["app"]
