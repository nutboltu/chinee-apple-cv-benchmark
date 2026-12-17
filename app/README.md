# Chinee apple detection app

Upload a drone image, get back every chinee apple plant the paper's model finds.
A detection API does the work, and a React page calls it.

```
app/
  detector/core.py   the model: tiling, DINOv3 tokens, probe, plants. No web code
  api/main.py        FastAPI: /v1/detect, /v1/models, /v1/me, /v1/health, and serves the page
  frontend/          React + TypeScript (Vite). Built into frontend/dist, served by the API
  models/            the two season probes (a few KB each) and models.json
  fit_probes.py      rebuilds models/ from the cached features, CPU only, seconds
  Dockerfile         builds the page, then the API image (CPU, or GPU with TORCH_INDEX=cu126)
  requirements.txt
```

Deploying to Azure is covered in [infra/azure/README.md](../infra/azure/README.md).

## The model

The paper's method: frozen DINOv3 ViT-B/16, with a logistic-regression probe on its patch
tokens and the threshold fitted on training cells.

- **One probe per season**, trained on every annotated tile (260 wet, 180 dry), because a deployed model should learn from all the labels.
- **Expected accuracy** is the paper's held-out-site numbers, which the page shows.

How images are read:

- A 1024 px tile is scored directly.
- A full DJI still (8192 x 5460) is cut into 48 tiles of 1024 px, the way the dataset was made. Each tile is read at 448 px, and the probabilities are stitched back together.

Checked on 17 Dec 2026:

- Live tokens match the training cache exactly (cosine 1.0000).
- A full frame takes about 12 s on an M-series Mac (MPS) and 83 s on CPU in Docker.
- The page and the API give the same plants (5 on `DJI_20240403113240_0017`, wet).

## Run it on this Mac

```bash
# once: the DINOv3 code (public) next to the repo, the weights you already have
git clone https://github.com/facebookresearch/dinov3 ~/Workspace/dinov3
(cd app/frontend && npm install && npm run build)

export DETECT_API_KEYS=$(python3 -c "import secrets,print(secrets.token_urlsafe(32))")
pipelines/dinov3-linear-probe/.venv/bin/python app/api/main.py   # http://127.0.0.1:8000
```

**Working on the page.** Run `npm run dev` in `app/frontend` (page on :5173). Calls to `/v1` are forwarded to the API on :8000.

## Sign-in modes (`DETECT_AUTH`)

- **`api_key` (default).** Every `/v1` call except health needs `X-API-Key`.
  - Keys come from `DETECT_API_KEYS`, comma separated.
  - With no keys the server only listens on 127.0.0.1.
- **`easyauth` (Azure).** Container Apps' built-in sign-in sits in front of the app and passes the user in `X-MS-CLIENT-PRINCIPAL-NAME`.
  - Only addresses in `DETECT_ALLOWED_EMAILS` get in, everyone else gets 403.
  - The server refuses to start in this mode without that list.
  - Only safe behind that platform sign-in.

## The API

```bash
curl -H "X-API-Key: $KEY" -F image=@DJI_0017.JPG -F season=wet \
     "http://127.0.0.1:8000/v1/detect?images=false"
```

`POST /v1/detect` takes:

- `image`: JPEG, DJI MPO, PNG, TIFF or WebP, up to 80 MB and 120 MP.
- `season`: `wet` or `dry`.
- `threshold` (optional): defaults to the season's training threshold.
- `min_size` (optional): in cells, default 8.

It returns:

- `count` and `coverage_pct`.
- `plants`: id, area, centre, bbox in source pixels, and mean score.
- An overlay and a probability map as JPEG data URLs, unless `images=false`.

## Security built in

- **Authentication on every model call**, by either mode above. Keys are compared in constant time.
- **Uploads stay in memory.** They are decoded with a pixel ceiling, never written to disk and never logged. Access logging is off.
- **Strict response headers.**
  - The CSP allows only the app's own origin: scripts and styles from itself, images from itself plus `data:` and `blob:`.
  - No framing, no referrer, no caching.
- **No CORS**, so other sites can't call the API from a browser.
- **API docs are off** unless `DETECT_DOCS=1`.
- **The React build has no inline scripts or styles.** Vite's preload polyfill is off for this, so the CSP needs no exceptions.
- **The container is locked down.** It runs as a non-root user on a read-only filesystem. The DINOv3 code and weights are mounted read-only, never copied in, because Meta's licence gates the weights.

## Container

```bash
docker build -f app/Dockerfile -t chinee-detect .
docker run -d --name chinee-detect -p 127.0.0.1:8000:8000 --read-only --tmpfs /tmp \
  -e DETECT_API_KEYS="$DETECT_API_KEYS" \
  -v ~/Workspace/dinov3:/opt/dinov3:ro \
  -v ~/.cache/torch/hub/checkpoints:/opt/weights:ro \
  chinee-detect
```

For the GPU image, add `--build-arg TORCH_INDEX=cu126`. It is x86 only, so build it in Azure with `infra/azure/build_push.sh`.
