"""FastAPI backend and web UI.

Run:  uvicorn api.main:app --port 8000
Site: http://127.0.0.1:8000        API docs: http://127.0.0.1:8000/docs

Settings (environment variables):
  AMNER_RATE_LIMIT   requests per minute and client address, 0 = off (default 120)
  AMNER_MAX_PARALLEL analyses running at the same time (default 2)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from amner import explain, service

log = logging.getLogger("amner.api")

MAX_CHARS = 10_000          # one text
MAX_BATCH_CHARS = 50_000    # all texts of a batch together
MAX_BODY_BYTES = 400_000    # Fidel is 3 bytes per character in UTF-8, 6 as \uXXXX
RATE_LIMIT = int(os.environ.get("AMNER_RATE_LIMIT", "120"))
WEB_DIR = Path(__file__).resolve().parents[1] / "web"

_slots = threading.BoundedSemaphore(int(os.environ.get("AMNER_MAX_PARALLEL", "2")))


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.get_pipeline(service.DEFAULT_MODEL)  # load once, before the first request
    yield


app = FastAPI(title="Mezgeb: Amharic NER & Relation Extraction API", version="1.1.0", lifespan=lifespan,
              description="Morphology-aware Amharic named entities (PER, ORG, LOC, DATE) "
                          "and political relations from news text.")

Text = Annotated[str, StringConstraints(min_length=1, max_length=MAX_CHARS)]


class AnalyzeRequest(BaseModel):
    text: Text = Field(..., examples=["የኢትዮጵያ ጠቅላይ ሚኒስትር ዐቢይ አሕመድ ከኬንያው ፕሬዚዳንት ዊልያም ሩቶ ጋር በናይሮቢ ተወያዩ።"])


class BatchRequest(BaseModel):
    texts: list[Text] = Field(..., min_length=1, max_length=64)


class RateLimiter:
    """Sliding one-minute window per client. In memory, so per process: behind a
    proxy or with several workers, limit at the proxy instead."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, client: str, now: float | None = None) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic() if now is None else now
        if len(self.hits) > 10_000:  # forget idle clients
            self.hits = defaultdict(deque, {c: q for c, q in self.hits.items() if q and now - q[-1] < 60})
        q = self.hits[client]
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


limiter = RateLimiter(RATE_LIMIT)


class BodyLimit:
    """Reject oversized bodies while they arrive, before they are parsed."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        messages, size = [], 0
        while True:
            m = await receive()
            messages.append(m)
            size += len(m.get("body", b""))
            if size > MAX_BODY_BYTES:
                return await JSONResponse({"detail": "Request body too large."}, 413)(scope, receive, send)
            if m["type"] != "http.request" or not m.get("more_body"):
                break

        async def replay():
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


app.add_middleware(BodyLimit)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST" and not limiter.allow(request.client.host if request.client else "?"):
        return JSONResponse({"detail": "Too many requests. Try again in a minute."}, 429, {"Retry-After": "60"})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads from a CDN
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'")
    return response


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    log.error("unhandled error on %s", request.url.path, exc_info=exc)  # details stay in the server log
    return JSONResponse({"detail": "The analysis failed. Please try again."}, 500)


@app.get("/health")
def health():
    return {"status": "ok", "model": Path(service.DEFAULT_MODEL).name, "max_chars": MAX_CHARS}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    """Entities and relations. ``raw_start``/``raw_end`` index the text you sent;
    ``start_char``/``end_char`` index ``normalized_text``."""
    with _slots:
        return service.analyze(req.text)


@app.post("/analyze/batch")
def analyze_batch(req: BatchRequest):
    if sum(map(len, req.texts)) > MAX_BATCH_CHARS:
        return JSONResponse({"detail": f"A batch may hold at most {MAX_BATCH_CHARS} characters."}, 413)
    with _slots:
        return [service.analyze(t) for t in req.texts]


@app.post("/normalize")
def normalize_text(req: AnalyzeRequest):
    """Raw vs. normalized text with every re-spelled character and removed noise."""
    return explain.normalization_diff(req.text)


@app.post("/tokenize")
def tokenize_text(req: AnalyzeRequest):
    """Subword splits from every available tokenizer + clitic analysis per word."""
    return explain.tokenizer_comparison(req.text)


if WEB_DIR.is_dir():  # last, so it never shadows an API route
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
