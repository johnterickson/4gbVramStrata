# syntax=docker/dockerfile:1
#
# 4gbVramStrata: Qwen3.8-Flash-Next on NVIDIA GPUs (RTX 30/40/50, 12+ GB VRAM; two or
# three cards can share one model, 8 GB each - docs/MULTI_GPU.md).
#
# The engine is compiled during docker build, so the first container start only
# downloads the model (~70 GB) and starts the server. docker build has no GPU,
# so the CUDA architectures are fixed here instead of read from nvidia-smi: the
# engine is a fat binary with a cubin per listed arch, and the runtime picks the
# one matching your card. Narrow CUDA_ARCHITECTURES to your card for a faster
# build; a card outside the set needs a rebuild with its own arch.
#
# Build:
#   docker build -t strata .
#   docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .        # RTX 40 only
#   docker build -t strata-inkling --build-arg BUILD_ENGINE=strata-fourgbvram \
#     --build-arg CUDA_ARCHITECTURES=75 --build-arg BUILD_VISION=0 .  # Inkling on Turing
#   docker build -t strata-qwen4 --build-arg BUILD_ENGINE=qwen4 \
#     --build-arg CUDA_ARCHITECTURES=75 --build-arg BUILD_VISION=0 .  # Qwen4 q4_lite on Turing
#   docker build -t strata-models --build-arg BUILD_ENGINE=models \
#     --build-arg CUDA_ARCHITECTURES=75 --build-arg BUILD_VISION=0 .  # Both engines, same source
#
# Run (host needs an NVIDIA driver >= 580 and nvidia-container-toolkit):
#   docker run --rm --gpus all \
#     -p 8080:8080 \
#     --ulimit memlock=-1 \
#     -v strata-data:/data \
#     -e MODEL=IQ2_XS \
#     strata
#
# Setup choices are env vars, read by docker-entrypoint.sh: FAMILY, MODEL, CONTEXT,
# VISION (no | yes | cpu), KV (int8 | q4_0 | k8v4), GPU (one card) or GPUS ("0,2"
# or "all", with LAYER_SPLIT), LOW_RAM (auto | on | off), HOST, PORT, API_KEY,
# GGUF_DIR (GGUF files you already have), RESIDENT_BUDGET_GIB, KV_STREAMING.
#
# Only the model files, the prepared pack, the MTP layer and the install config
# live in the /data volume; the engine is part of the image. 4gbVramStrata loads 32-62 GB
# into RAM, so a capped container needs -e LOW_RAM=on: setup.py reads the RAM from
# /proc/meminfo, which here is the host's total, not the container's limit. Add an
# API key before exposing the port to a network: -e API_KEY=<secret>. Pass
# -e REINSTALL=1 to change the model settings later.
#
# --gpus all on a host with two usable cards: setup takes both (the layer split is
# its recommended default). Pin one card with -e GPU=0, or name them with
# -e GPUS=0,2. A volume set up for one card switches to the pair on its first start
# on a two-card host unless GPU or GPUS pins it. LOW_RAM=on runs on one card.

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

# STRATA_EXECV=1: setup.py replaces itself with the server, so the server is PID 1
# and docker stop's SIGTERM reaches it (see setup.start). Normal Linux starts, which
# don't set it, keep spawning the server as a child.
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8 STRATA_EXECV=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libatomic1 libgomp1 \
        python3 python3-pip python3-venv unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata
COPY . .

# RTX 20 (75), RTX 30 (86), RTX 40 (89), RTX 50 (120), plus 80 for A-series. CMakeLists
# refuses anything below 75. BUILD_VISION=0 skips the image encoder; cpu builds it without CUDA.
ARG CUDA_ARCHITECTURES=75;80;86;89;120
ARG BUILD_VISION=1
ARG BUILD_ENGINE=strata

RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --upgrade pip \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt \
    && chmod +x setup.sh docker-entrypoint.sh

# llama.cpp at the pinned commit, then the engine and the image encoder, built
# exactly the way setup.py builds them: native code for the CPU that builds the
# image, so build it on the PC it runs on. BUILD.json is what setup.py reads to
# decide whether an engine is current: source=local with a matching src hash
# means the first start reuses it instead of recompiling.
RUN .venv/bin/python - <<'PYEOF'
import json, os, pathlib, shutil
import setup

target = os.environ.get("BUILD_ENGINE", "strata")
if target not in ("strata", "strata-fourgbvram", "qwen4", "models"):
    raise ValueError("BUILD_ENGINE must be strata, strata-fourgbvram, qwen4 or models")
vision = {"0": "none", "1": "gpu", "cpu": "cpu"}[os.environ.get("BUILD_VISION", "1")]
llama = setup.get_llama_cpp()
nvcc, _ = setup.find_nvcc()
arch = os.environ.get("CUDA_ARCHITECTURES", "75;80;86;89;120").strip().strip('"').replace(",", ";")

bindir = pathlib.Path(nvcc).parent
vision_exe = None
targets = ("strata-fourgbvram", "qwen4") if target == "models" else (target,)
for target in targets:
    bdir = setup.ROOT / ("build-qwen4" if target == "qwen4" else "build")
    defs = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_Q6K_EXPERTS=ON", "-DSTRATA_MMQ_KQUANTS=ON",
            "-DSTRATA_BUILD_TESTS=OFF", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DSTRATA_GGML_DIR={llama}"]
    if target == "qwen4":
        defs += ["-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_BUILD_POLY=OFF", "-DSTRATA_NATIVE_EXPERTS=ON",
                 "-DSTRATA_OWN_CPU_QUANT=ON", "-DSTRATA_PORTABLE=OFF"]
    setup.cmake_build(setup.ROOT, bdir, "strata" if target == "qwen4" else target,
                      defs, None, "build-strata.bat")
    exe = setup.FOURGBVRAM_EXE if target == "strata-fourgbvram" else setup.EXE
    eng = setup.ROOT / (setup.ENGINE_FOURGBVRAM_DIR if target == "strata-fourgbvram" else
                       "engine-qwen4" if target == "qwen4" else "engine")
    eng.mkdir(exist_ok=True)
    shutil.copy2(bdir / exe, eng / exe)
    if target == "strata" and (bdir / setup.KQ_LIB).exists():
        shutil.copy2(bdir / setup.KQ_LIB, eng / setup.KQ_LIB)
    if vision != "none":
        if vision_exe is None:
            vdefs = [f"-DLLAMA_DIR={setup.get_llama_cpp(vision=True)}",
                     f"-DSTRATA_VISION_CUDA={'ON' if vision == 'gpu' else 'OFF'}", "-DSTRATA_PORTABLE=OFF"]
            if vision == "gpu":
                vdefs += [f"-DCMAKE_CUDA_ARCHITECTURES={arch}", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
            setup.cmake_build(setup.ROOT / "tools" / "vision", setup.ROOT / "build-vision", "strata-vision",
                              vdefs, None, "build-vision.bat")
            vision_exe = setup.ROOT / "build-vision" / "bin" / setup.VEXE
        shutil.copy2(vision_exe, eng / setup.VEXE)
    meta = {"source": "local", "version": setup.source_version(),
            "archs": [int(a.split("-")[0]) for a in arch.split(";") if a.split("-")[0].isdigit()], "vision": vision,
            "toolkit": 13,
            "cuda_dirs": [str(d) for d in (bindir, bindir / "x64", bindir.parent / "lib64") if d.is_dir()],
            "src": setup.source_hash(setup.ENGINE_SOURCES),
            "vision_src": setup.source_hash(setup.VISION_SOURCES) if vision != "none" else None}
    if target == "qwen4":
        meta["geometry"] = "q4_lite"
    (eng / "BUILD.json").write_text(json.dumps(meta, indent=1))
PYEOF

# the cmake trees are build-time only; the engine itself is what the container needs
RUN rm -rf build build-qwen4 build-vision

VOLUME ["/data"]
EXPOSE 8080

# /health is answered before the API key gate, so it works with or without one.
# The port only opens after the model loads (1-3 minutes, longer on a first run),
# so the start period is generous: a too short one marks a still-loading container
# unhealthy and a restart policy would kill it mid-download.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD curl -fs "http://127.0.0.1:${PORT:-8080}/health" || exit 1

ENTRYPOINT ["./docker-entrypoint.sh"]
