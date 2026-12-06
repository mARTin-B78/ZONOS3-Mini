# ZONOS3-Mini on a DGX Spark (GB10), Docker / Portainer

Dockerfile and compose file for Zyphra's C++/ggml server (`servers/ggml`) built with CUDA for the DGX Spark GB10 (`sm_121`, arm64). It serves the OpenAI-style `/v1/audio/speech` endpoint and the Zonos Voice Studio web UI from one container, with no Python at runtime. Upstream ships no Docker image for it.

The build is pinned to upstream commit `aaa1a98`. Image: `ghcr.io/martin-b78/zonos3-mini:aaa1a98` (also `latest`).

```bash
docker pull ghcr.io/martin-b78/zonos3-mini:aaa1a98    # GitHub Container Registry
docker pull martinb78/zonos3-mini:aaa1a98             # Docker Hub (same image, same digest)
```

## 1. Download the GGUF files

Only the `gguf/` folder is needed (backbone, codec, speaker encoders, built-in voices; about 9 GB). The Hugging Face repo is public, so no token is needed.

```bash
pip install -U "huggingface_hub[cli]"
hf download Zyphra/ZONOS3-Mini --include "gguf/*" --local-dir /opt/models/ZONOS3-Mini
```

The compose file mounts `${MODEL_DIR}/gguf` read-only (default `/opt/models/ZONOS3-Mini`). Restart the container after changing model files.

## 2. Run it

Requires Docker with the NVIDIA container runtime (the compose file uses `runtime: nvidia`).

Compose:

```bash
cd docker/dgx-spark
docker compose up -d
```

Portainer: Stacks > Add stack > Web editor, paste `docker-compose.yml`, add the environment variables you want to change, then Deploy the stack. The container is healthy once the model is loaded; the first CUDA start JIT-compiles kernels and can take several minutes.

Open `http://127.0.0.1:8036/` for the web UI (`/studio`, `/lite`); the API is at `/v1/audio/speech` and `/v2/health`.

To build the image yourself instead of pulling it: `docker build -t zonos3-mini:aaa1a98 docker/dgx-spark` (then set `image:` accordingly).

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `BIND_ADDR` | `127.0.0.1` | Host address of the published port |
| `HOST_PORT` | `8036` | Host port |
| `MODEL_DIR` | `/opt/models/ZONOS3-Mini` | Downloaded repo. Only `gguf/` is mounted. |
| `VOICE_LIBRARY_DIR` | `/opt/voices` | Only used if you uncomment the library mount |
| `ZONOS3_ACCESS_TOKEN` | empty | If set, every request needs `Authorization: Bearer <token>` |
| `ZONOS3_BATCH` | `4` | Concurrent syntheses. Memory scales with it. |
| `MEM_LIMIT` | `12g` | Container memory limit |

A commented sample with all variables and their defaults is in [`.env.example`](.env.example): `cp .env.example .env` next to the compose file, or paste its lines into Portainer > Environment variables > Advanced mode.

## Security

- The port is published on localhost only (`BIND_ADDR=127.0.0.1`). The server allows CORS from any origin and has no authentication by default.
- If you set `BIND_ADDR` to a LAN address, also set `ZONOS3_ACCESS_TOKEN`. Anyone who can reach the port can download the voice samples.
- Never paste a real token into a stack file or commit it; set it as an environment variable (Portainer: Environment variables). With a token set, open `http://<host>:8036/?access_token=<token>` once to get a session cookie.
- The server has no input length limit: keep requests to a few thousand characters and do not expose the port to untrusted clients.
- The container runs as a non-root user (UID 10001) with a read-only root filesystem, all capabilities dropped and `no-new-privileges`.

## Licenses

Upstream code is MIT and the weights are Apache-2.0; `LICENSE` and `NOTICE` are in the image under `/usr/share/doc/zonos3`.
