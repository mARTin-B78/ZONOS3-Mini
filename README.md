# ZONOS3-Mini for the NVIDIA DGX Spark (GB10)

This is a fork of [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini), Zyphra's multilingual text-to-speech model with voice cloning. It adds a ready-to-run Docker image and compose file for the NVIDIA DGX Spark (GB10, aarch64), built on CUDA 13.1 for `sm_121`. One small container serves the OpenAI-style `/v1/audio/speech` endpoint and the Zonos Voice Studio web UI, with no Python at runtime.

Upstream ships no Docker image for its C++/ggml server. Everything specific to this fork lives in [`docker/dgx-spark/`](docker/dgx-spark/); the rest of the repository is upstream's, unchanged. Upstream's own README is preserved as [`README.upstream.md`](README.upstream.md).

Licenses: the code is MIT ([`LICENSE`](LICENSE), third-party components in [`NOTICE`](NOTICE)) and the model weights are Apache-2.0.

## Quick start

Requirements: a DGX Spark (GB10) with Docker and the NVIDIA container runtime (the compose file uses `runtime: nvidia`), and about 10 GB of disk for the model files. No Hugging Face token is needed, the repo is public.

### 1. Download the model files

Only the `gguf/` folder is needed (backbone, codec, speaker encoders, built-in voices).

```bash
pip install -U "huggingface_hub[cli]"
hf download Zyphra/ZONOS3-Mini --include "gguf/*" --local-dir /opt/models/ZONOS3-Mini
```

### 2. Get the image

```bash
docker pull martinb78/zonos3-mini:aaa1a98            # Docker Hub
docker pull ghcr.io/martin-b78/zonos3-mini:aaa1a98   # GitHub Container Registry
```

The tag is the upstream commit the image is built from. To build it yourself instead: `docker build -t zonos3-mini:aaa1a98 docker/dgx-spark` (then set `image:` in the compose file).

### 3. Run it with Docker Compose

```bash
cd docker/dgx-spark
docker compose up -d
```

Open `http://127.0.0.1:8036/` for the web UI (`/studio`, `/lite`). The API is at `/v1/audio/speech` and `/v2/health`. The container is healthy once the model is loaded. Upstream notes that the first CUDA start JIT-compiles kernels and can take several minutes.

```bash
curl -s http://127.0.0.1:8036/v2/speakers | jq -r '.speakers[] | "\(.id)  \(.label)"'
curl -s http://127.0.0.1:8036/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"zonos3","input":"Hello from Zonos3 Mini.","voice":"<speaker id>","response_format":"wav"}' \
  -o speech.wav
```

### Portainer

Stacks > Add stack > Web editor, paste [`docker-compose.yml`](docker/dgx-spark/docker-compose.yml), then set the variables you want to change under Environment variables. Switch to Advanced mode and paste the lines of [`.env.example`](docker/dgx-spark/.env.example). With plain Compose, copy it to `.env` next to the compose file. Then Deploy the stack.

Settings (all optional, defaults shown):

| Variable | Default | Meaning |
| --- | --- | --- |
| `BIND_ADDR` | `127.0.0.1` | Host address of the published port |
| `HOST_PORT` | `8036` | Host port |
| `MODEL_DIR` | `/opt/models/ZONOS3-Mini` | Downloaded repo. Only `gguf/` is mounted. |
| `VOICE_LIBRARY_DIR` | `/opt/voices` | Only used if you uncomment the library mount |
| `ZONOS3_ACCESS_TOKEN` | empty | If set, every request needs `Authorization: Bearer <token>` |
| `ZONOS3_BATCH` | `4` | Concurrent syntheses. Memory scales with it. |
| `MEM_LIMIT` | `12g` | Container memory limit |

More detail is in [`docker/dgx-spark/README.md`](https://github.com/mARTin-B78/ZONOS3-Mini/blob/main/docker/dgx-spark/README.md).

## DGX Spark GB10 / CUDA 13 optimisation

What the [`Dockerfile`](docker/dgx-spark/Dockerfile) and [compose file](docker/dgx-spark/docker-compose.yml) actually do:

- **CUDA 13.1 base images.** A multi-stage build compiles on `nvidia/cuda:13.1.0-devel-ubuntu24.04` and runs on `nvidia/cuda:13.1.0-runtime-ubuntu24.04`.
- **Native build for GB10.** CMake is called with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121`, so the kernels are compiled for `sm_121` instead of upstream's default (`90`, H100). ggml's own CMake rewrites plain `12X` architectures to the architecture-specific `12Xa` form.
- **Static ggml build.** `-DBUILD_SHARED_LIBS=OFF` links ggml and its CUDA backend into the single `zonos3-server` binary. The upstream CMake also forces `GGML_CUDA_GRAPHS=ON` (CUDA-graph replay for real-time decode), so the image gets it without extra flags.
- **aarch64 (sbsa) linker fix.** The sbsa CUDA stubs only ship `libcuda.so`, so the Dockerfile adds a `libcuda.so.1` symlink and sets `LIBRARY_PATH` and `-Wl,-rpath-link` to the stubs directory. Without it the link step fails. At runtime the real driver library comes from the NVIDIA container runtime.
- **Small runtime image, no Python.** The runtime stage holds the server binary, upstream's committed Studio web build (no Node needed), `ffmpeg` (decodes uploaded reference audio), `libgomp1` and `curl` (healthcheck). The Rust toolchain needed for the text normalizer is only in the build stage.
- **Non-root and hardened.** The image runs as UID 10001. The compose file adds `read_only: true`, `cap_drop: ALL`, `no-new-privileges`, a 1 GB `/tmp` tmpfs, a memory limit, `init: true` (the server ignores SIGTERM as PID 1) and read-only mounts of the `gguf/` folder only, so the repo's other checkpoints never reach the container.
- **Healthcheck.** `/v2/health` with a 120 s start period. The access token is passed to `curl` through stdin so it stays out of the process list.
- **Reproducible inputs.** The upstream source is pinned to commit `aaa1a9887046592759f950d60931141ff759a5ed` (`ARG ZONOS3_REF`; the ggml and text-normalizer submodule commits follow from it). The Rust, CUDA devel and CUDA runtime base images are pinned by digest.

Not claimed: this README makes no speed claim for the CUDA 13 or `sm_121` build. No comparison against another CUDA version or architecture target was measured.

### Possible tuning, not applied or not benchmarked here

None of these is in the image. Each comes from the ggml source at the pinned submodule commit (`a05c992`) and has not been tried on the GB10.

- **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` (runtime environment variable).** In `src/ggml-cuda/ggml-cuda.cu` it switches device allocations to `cudaMallocManaged` and marks the device as unified-memory. ggml also treats devices reporting `integrated` as UMA. Whether the GB10 reports it, and whether it helps or hurts, was not checked.
- **`-DGGML_CUDA_FORCE_CUBLAS=ON` or `-DGGML_CUDA_FORCE_MMQ=ON`.** Choose cuBLAS or the quantized matmul kernels. Defaults are used here. Upstream also carries CUDA matmul precision patches in `servers/ggml/patches/`, which its own notes mark as not verified on a CUDA build.
- **`-DGGML_CUDA_FA_ALL_QUANTS=ON`.** Builds FlashAttention kernels for all KV quant types. Upstream's KV cache uses F16 or F32, so it is probably not relevant. The default FlashAttention kernels (`GGML_CUDA_FA=ON`) are already built.
- **`--batch`.** `ZONOS3_BATCH` (default 4) trades memory for concurrent syntheses. Throughput with higher values was not measured.

## Benchmarks

Indicative numbers from one DGX Spark with the default `ZONOS3_BATCH=4`, the `backbone-ptq` model on the GPU, a built-in English voice and `response_format: wav`. Method: sequential non-streaming requests from inside the container, 6 per text length, median over requests 2 to 6. The GPU was shared with other services (about 14 % utilisation), so treat the numbers as rough.

| Input | First request | Median wall time | Median audio length | Speed (audio s per wall s) |
| --- | --- | --- | --- | --- |
| 45 chars (1 sentence) | 0.49 s | 0.25 s | 2.5 s | about 10x |
| 180 chars (4 sentences) | 1.09 s | 1.04 s | 11.5 s | about 11x |
| 540 chars (12 sentences) | 3.40 s | 1.95 s | 29.5 s | about 15x |

Wall time is the total time to the finished WAV, not time to first audio. Time to first audio, streaming latency and concurrent throughput were not measured.

## Security notes

- The port is published on localhost only by default (`BIND_ADDR=127.0.0.1`).
- The server has no authentication by default and allows CORS from any origin. If you bind to a LAN address, also set `ZONOS3_ACCESS_TOKEN`. Anyone who can reach the port can download the voice samples.
- Never put a real token in a stack file or commit it. Set it as an environment variable. With a token set, open `http://<host>:8036/?access_token=<token>` once to get a session cookie.
- The server has no input length limit. Very long inputs keep a CPU core busy for minutes and slow other requests. Keep requests to a few thousand characters and do not expose the port to untrusted clients.
- Speech editing (the Edit tab in the studio) is not available, because the image has no Python worker.

## Rebuilding against a newer upstream commit

1. Pick an upstream commit and use its full SHA.
2. Build with the new reference and tag the image with its short SHA:

   ```bash
   docker build --build-arg ZONOS3_REF=<full-sha> -t zonos3-mini:<short-sha> docker/dgx-spark
   ```

3. Set `image:` in `docker-compose.yml` to the new tag and recreate the container. Re-download the `gguf/` files if upstream changed the model format. Upstream's ggml README lists the breaking changes.

To change the pinned default, update `ZONOS3_REF` in the Dockerfile. A newer ggml submodule can need adjustments to the CUDA flags, so check the build log.

## Keeping the fork in sync with upstream

```bash
git remote add upstream https://github.com/Zyphra/ZONOS3-Mini.git
git fetch upstream
git checkout main
git merge upstream/main
```

Upstream does not touch `docker/dgx-spark/` or this README, so merges should be clean apart from `README.md`, which upstream edits. If it conflicts, keep this version and move upstream's changes into `README.upstream.md`. GitHub's "Sync fork" button does the same merge.

## Links

- Upstream repository: https://github.com/Zyphra/ZONOS3-Mini
- Model card and weights: https://huggingface.co/Zyphra/ZONOS3-Mini
- Upstream docs: [ggml server](servers/ggml/README.md), [HTTP API](docs/api.md), [guide](docs/guide.md), [features](docs/features.md)
- Blog post: https://www.zyphra.com/our-work/zonos3-mini
- Technical report: https://arxiv.org/abs/2611.16525
- Browser demo: https://zyphra.com/zonos3-mini/localplayground
