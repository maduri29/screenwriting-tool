#!/usr/bin/env python3
"""ScriptBox: writing + storyboard UI and APIs."""
from __future__ import annotations

import base64
import binascii
from contextlib import asynccontextmanager
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, RedirectResponse, Response  # noqa: E402

from storyboard.feedback_routes import router as feedback_router  # noqa: E402
from storyboard.motion_routes import router as motion_router  # noqa: E402
from storyboard.routes import router as storyboard_router  # noqa: E402
from writing.routes import router as writing_router  # noqa: E402

WRITING_STATIC = ROOT_DIR / "writing" / "static"
STORYBOARD_STATIC = ROOT_DIR / "storyboard" / "static"
SHARED_STATIC = ROOT_DIR / "static"
DOCS_DIR = ROOT_DIR / "docs"
GUIDE_FILES = {
    "ARCHITECTURE.html": "text/html; charset=utf-8",
    "CODE_MAP.html": "text/html; charset=utf-8",
    "DEPLOYMENT.html": "text/html; charset=utf-8",
    "docs.css": "text/css; charset=utf-8",
}

AUTH_USER = (os.environ.get("SCRIPTBOX_AUTH_USER") or "scriptbox").strip()
AUTH_PASSWORD = os.environ.get("SCRIPTBOX_AUTH_PASSWORD") or ""
PUBLIC_PATHS = frozenset({"/healthz"})


def _hosted() -> bool:
    if os.environ.get("SCRIPTBOX_REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes"):
        return True
    return any(
        os.environ.get(name)
        for name in ("RAILWAY_ENVIRONMENT", "RAILWAY_ENVIRONMENT_NAME", "RAILWAY_PROJECT_ID")
    )


if _hosted() and len(AUTH_PASSWORD) < 12:
    # Every storyboard endpoint can spend provider credits and read private scripts.
    raise RuntimeError(
        "SCRIPTBOX_AUTH_PASSWORD (12+ characters) is required when ScriptBox is hosted."
    )

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    from storyboard.motion_jobs import resume_jobs

    resume_jobs()
    yield


app = FastAPI(title="ScriptBox", lifespan=_lifespan)

_cors_origins = [
    origin.strip()
    for origin in (os.environ.get("SCRIPTBOX_CORS_ORIGINS") or "").split(",")
    if origin.strip()
]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _authorized(header: str) -> bool:
    scheme, _, encoded = header.partition(" ")
    if scheme.lower() != "basic" or not encoded:
        return False
    try:
        user, _, password = base64.b64decode(encoded).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return False
    user_ok = secrets.compare_digest(user.encode(), AUTH_USER.encode())
    password_ok = secrets.compare_digest(password.encode(), AUTH_PASSWORD.encode())
    return user_ok and password_ok


@app.middleware("http")
async def access_gate(request: Request, call_next):
    if (
        AUTH_PASSWORD
        and request.url.path not in PUBLIC_PATHS
        and request.method != "OPTIONS"
        and not _authorized(request.headers.get("authorization", ""))
    ):
        return Response(
            status_code=401,
            content="Authentication required.",
            headers={"WWW-Authenticate": 'Basic realm="ScriptBox", charset="UTF-8"'},
        )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/landing")
def landing() -> FileResponse:
    path = SHARED_STATIC / "landing.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="landing.html missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/")
def index() -> FileResponse:
    path = WRITING_STATIC / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="index.html missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/index.html")
def index_html_redirect() -> RedirectResponse:
    return RedirectResponse(url="/", status_code=307)


@app.get("/edit")
def screenplay_edit() -> FileResponse:
    path = WRITING_STATIC / "edit.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="edit.html missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/edit.html")
def screenplay_edit_html_redirect(request: Request) -> RedirectResponse:
    q = request.url.query
    loc = f"/edit?{q}" if q else "/edit"
    return RedirectResponse(url=loc, status_code=307)


@app.get("/prepro")
def screenplay_prepro() -> FileResponse:
    path = STORYBOARD_STATIC / "prepro.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="prepro.html missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/prepro.html")
def screenplay_prepro_html_redirect(request: Request) -> RedirectResponse:
    q = request.url.query
    loc = f"/prepro?{q}" if q else "/prepro"
    return RedirectResponse(url=loc, status_code=307)


@app.get("/feedback")
def image_feedback_page() -> FileResponse:
    path = STORYBOARD_STATIC / "feedback.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="feedback.html missing")
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/static/scriptbox.css")
def shared_stylesheet() -> FileResponse:
    return FileResponse(SHARED_STATIC / "scriptbox.css", media_type="text/css; charset=utf-8")


@app.get("/guides/{name}")
def guide_document(name: str) -> FileResponse:
    media_type = GUIDE_FILES.get(name)
    if not media_type:
        raise HTTPException(status_code=404, detail="Guide not found")
    path = DOCS_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{name} missing")
    return FileResponse(path, media_type=media_type)


app.include_router(writing_router)
app.include_router(storyboard_router)
app.include_router(motion_router)
app.include_router(feedback_router)
app.include_router(writing_router, prefix="/screenplay")
app.include_router(storyboard_router, prefix="/screenplay")
app.include_router(motion_router, prefix="/screenplay")
app.include_router(feedback_router, prefix="/screenplay")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8765")),
        reload=os.environ.get("SCRIPTBOX_RELOAD", "1").strip().lower() not in ("0", "false", "no"),
    )
