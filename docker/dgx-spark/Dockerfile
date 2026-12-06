# Zyphra's C++/ggml ZONOS3 server (servers/ggml) with CUDA for the DGX Spark GB10 (sm_121).
# No upstream image exists for it. Build on the Spark: docker build -t zonos3-mini:aaa1a98 docker/dgx-spark
FROM rust:1.91-slim-bookworm@sha256:8514999d4786ef12efe89239e86b3d0a021b94b9d35108c8efe6c79ca7dc1a65 AS rust

FROM nvidia/cuda:13.1.0-devel-ubuntu24.04@sha256:7f32ae6e575abb29f2dacf6c75fe94a262bb48dcc5196ac833ced59d9fde8107 AS build
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git
# sbsa (arm64) CUDA stubs lack the .1 soname the linker looks for
RUN ln -sf libcuda.so /usr/local/cuda/targets/sbsa-linux/lib/stubs/libcuda.so.1
ENV LIBRARY_PATH=/usr/local/cuda/targets/sbsa-linux/lib/stubs

ARG ZONOS3_REF=aaa1a9887046592759f950d60931141ff759a5ed
WORKDIR /src
# Submodule commits (ggml, zyphra-textnorm) are pinned by ZONOS3_REF.
RUN git init -q . \
    && git fetch -q --depth 1 https://github.com/Zyphra/ZONOS3-Mini "$ZONOS3_REF" \
    && git checkout -q FETCH_HEAD \
    && git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm
RUN cmake -S servers/ggml -B /build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link=/usr/local/cuda/targets/sbsa-linux/lib/stubs \
    && cmake --build /build --target zonos3-server -j"$(nproc)"

FROM nvidia/cuda:13.1.0-runtime-ubuntu24.04@sha256:17b999b6882af79f41995f4807c32335734434d91ff0f6cdeaabc9115e7dab64
# ffmpeg decodes uploaded reference audio (voice cloning); curl is the healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/zonos3-server /usr/local/bin/zonos3-server
# Zonos Voice Studio web UI (upstream's committed build, no Node): found at <exe dir>/studio, served at /
COPY --from=build /src/studio/dist /usr/local/bin/studio
COPY --from=build /src/LICENSE /src/NOTICE /usr/share/doc/zonos3/
ENV HOME=/tmp
USER 10001:10001
EXPOSE 1919
# The server listens only after the model is loaded. The token goes via stdin to stay out of the process list.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD printf 'header = "Authorization: Bearer %s"\n' "$ZONOS3_ACCESS_TOKEN" | curl -fsS --max-time 4 -K - http://127.0.0.1:1919/v2/health || exit 1
ENTRYPOINT ["/usr/local/bin/zonos3-server"]
