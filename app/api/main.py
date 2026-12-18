"""Chinee apple detection API.

    GET  /v1/health    liveness, no key needed, reveals nothing about the model
    GET  /v1/models    the two season probes and their training details
    POST /v1/detect    multipart upload -> plants, coverage, and optional images
    GET  /v1/me        who is signed in
    GET  /             the React app (app/frontend, built into app/frontend/dist)

Two ways to authenticate, chosen by DETECT_AUTH:

  api_key  (default, for local use) Every /v1 call except health needs the header
           X-API-Key: <key>. Keys come from DETECT_API_KEYS (comma separated).
           Without keys the server only agrees to listen on 127.0.0.1, so a
           keyless API can never be reachable from another machine.
  easyauth (Azure Container Apps) The platform's built-in login runs in front of
           the app and passes the signed-in user in X-MS-CLIENT-PRINCIPAL-NAME.
           Login alone admits any Microsoft account, so only addresses listed in
           DETECT_ALLOWED_EMAILS get through; everyone else gets 403. Only safe
           where the platform's login is the sole way in, as it is on Container
           Apps ingress.

Uploads are read into memory, capped at DETECT_MAX_MB (default 80), decoded with
a pixel ceiling, and never written to disk or logged. There is no CORS, so a
browser on another site cannot call this API.

Run from the repo root:
    DETECT_API_KEYS=$(python -c "import secrets;print(secrets.token_urlsafe(32))") \\
        python app/api/main.py --host 127.0.0.1 --port 8000

Example call:
    curl -s -H "X-API-Key: $KEY" -F image=@frame.jpg -F season=wet \\
         "http://127.0.0.1:8000/v1/detect?images=false"
"""
from __future__ import annotations

import argparse
import base64
import hmac
import io
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
for p in (str(ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.security import APIKeyHeader  # noqa: E402

from app.detector import SEASONS, Detector, open_image  # noqa: E402

log = logging.getLogger("chinee.api")
DIST = APP / "frontend" / "dist"
DEFAULT_REPO = Path.home() / "Workspace" / "dinov3"
DEFAULT_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
MAX_BYTES = int(float(os.environ.get("DETECT_MAX_MB", "80")) * 2**20)
KEYS = [k.strip() for k in os.environ.get("DETECT_API_KEYS", "").split(",") if k.strip()]
AUTH = os.environ.get("DETECT_AUTH", "api_key")
ALLOWED = {e.strip().lower() for e in os.environ.get("DETECT_ALLOWED_EMAILS", "").split(",") if e.strip()}
if AUTH not in ("api_key", "easyauth"):
    raise SystemExit(f"DETECT_AUTH must be api_key or easyauth, not {AUTH!r}")
if AUTH == "easyauth" and not ALLOWED:
    raise SystemExit("DETECT_AUTH=easyauth needs DETECT_ALLOWED_EMAILS, or any Microsoft account could get in")

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    repo = os.environ.get("DINOV3_REPO", str(DEFAULT_REPO))
    weights = os.environ.get("DINOV3_WEIGHTS", str(DEFAULT_WEIGHTS))
    STATE["det"] = Detector(repo, weights, device=os.environ.get("DETECT_DEVICE") or None)
    log.info("model ready on %s", STATE["det"].meta["device"])
    yield
    STATE.clear()


app = FastAPI(title="Chinee apple detection API", version="1.0", lifespan=lifespan,
              docs_url="/docs" if os.environ.get("DETECT_DOCS") == "1" else None,
              redoc_url=None, openapi_url="/openapi.json" if os.environ.get("DETECT_DOCS") == "1" else None)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    # same-origin, not no-referrer: with no-referrer browsers send "Origin: null" on
    # same-site POSTs, and Container Apps sign-in then rejects uploads as cross-site
    # request forgery. same-origin still sends nothing to any other site.
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
    return resp


api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


# Claims that carry the user's address. Personal Microsoft accounts often arrive as
# "live.com#someone@outlook.com", and guests can lack one or the other, so every
# address-like claim is checked against the allow-list.
EMAIL_CLAIMS = {
    "email", "emails", "preferred_username", "upn", "unique_name",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/upn",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name",
}


def _normalise(name: str) -> str:
    """'live.com#a@b.com' -> 'a@b.com'. Guest UPNs ('a_b.com#EXT#@tenant') are left alone."""
    n = name.strip().lower()
    if "#ext#" not in n and "#" in n:
        n = n.rsplit("#", 1)[1]
    return n


def signed_in_names(request: Request) -> list[str]:
    """Every address the platform's sign-in vouches for, normalised, in a stable order."""
    names = [request.headers.get("X-MS-CLIENT-PRINCIPAL-NAME") or ""]
    blob = request.headers.get("X-MS-CLIENT-PRINCIPAL")
    if blob:
        try:
            claims = json.loads(base64.b64decode(blob + "=" * (-len(blob) % 4)))
            names += [c.get("val", "") for c in claims.get("claims", []) if c.get("typ") in EMAIL_CLAIMS]
        except (ValueError, TypeError, AttributeError):
            pass
    out: list[str] = []
    for n in map(_normalise, names):
        if "@" in n and n not in out:
            out.append(n)
    return out


def current_user(request: Request, key: str | None = Depends(api_key)) -> str | None:
    """The caller's email in easyauth mode, None in api_key mode. Raises if not allowed."""
    if AUTH == "easyauth":
        names = signed_in_names(request)
        if not names:
            raise HTTPException(401, "not signed in")
        for n in names:
            if n in ALLOWED:
                return n
        log.info("refused a signed-in account not on the allow-list")
        raise HTTPException(403, f"signed in as {names[0]}, which is not allowed to use this app")
    if not KEYS:
        return None                              # only possible on 127.0.0.1, see main()
    if not key or not any(hmac.compare_digest(key, k) for k in KEYS):
        raise HTTPException(401, "missing or wrong X-API-Key")
    return None


require_key = current_user


def data_url(img, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- #
@app.get("/v1/health")
def health():
    return {"status": "ok" if "det" in STATE else "loading"}


@app.get("/v1/me")
def whoami(user: str | None = Depends(current_user)):
    return {"email": user, "auth": AUTH}


@app.get("/v1/models", dependencies=[Depends(require_key)])
def models():
    det: Detector = STATE["det"]
    return {"device": det.meta["device"], "backbone": det.meta["arch"], "models": det.card()}


@app.post("/v1/detect", dependencies=[Depends(require_key)])
def detect(image: UploadFile = File(...),
           season: str = Form("wet"),
           threshold: float | None = Form(None),
           min_size: int = Form(8),
           images: bool = Query(True, description="include overlay and probability images")):
    if season not in SEASONS:
        raise HTTPException(422, f"season must be one of {list(SEASONS)}")
    if threshold is not None and not 0.0 < threshold < 1.0:
        raise HTTPException(422, "threshold must be between 0 and 1")
    if not 1 <= min_size <= 500:
        raise HTTPException(422, "min_size must be between 1 and 500 cells")
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"image larger than {MAX_BYTES // 2**20} MB")
    try:
        img = open_image(data)
    except ValueError as e:
        raise HTTPException(415, str(e))
    del data
    res = STATE["det"].detect(img, season, threshold, min_size, images=images)
    out = {k: v for k, v in asdict(res).items() if k not in ("overlay", "probability")}
    out["count"] = len(res.plants)
    if images:
        out["overlay"] = data_url(res.overlay)
        out["probability"] = data_url(res.probability)
    return JSONResponse(out)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/", include_in_schema=False)
def page():
    if not (DIST / "index.html").exists():
        raise HTTPException(503, "frontend not built: cd app/frontend && npm install && npm run build")
    return FileResponse(DIST / "index.html")


# Only the files Vite wrote, looked up by exact name, so no path can escape dist/assets.
ASSET_TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml",
               ".png": "image/png", ".woff2": "font/woff2"}


@app.get("/assets/{name}", include_in_schema=False)
def asset(name: str):
    files = {p.name: p for p in (DIST / "assets").glob("*")} if (DIST / "assets").is_dir() else {}
    p = files.get(name)
    if p is None or p.suffix not in ASSET_TYPES:
        raise HTTPException(404)
    return FileResponse(p, media_type=ASSET_TYPES[p.suffix])


# --------------------------------------------------------------------------- #
def main() -> int:
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if AUTH == "api_key" and not KEYS and args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("refusing to listen on a network address without DETECT_API_KEYS set")
    if AUTH == "api_key" and not KEYS:
        print("no DETECT_API_KEYS set: no key needed, listening on this machine only")
    if AUTH == "easyauth":
        print(f"easyauth: {len(ALLOWED)} allowed account(s)")
    logging.basicConfig(level=logging.INFO)
    # access_log off: request lines would otherwise record client addresses
    uvicorn.run(app, host=args.host, port=args.port, access_log=False,
                proxy_headers=True, forwarded_allow_ips="127.0.0.1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
