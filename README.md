# Running llama.cpp on Linux — NVIDIA, AMD, and Apple Silicon

A practical guide to building llama.cpp from source and serving models with
`llama-server`, covering all three major GPU backends on Linux. Written for
people who want an OpenAI-compatible local API with good performance and no
telemetry.

llama.cpp upstream: https://github.com/ggml-org/llama.cpp
Model repo: https://huggingface.co/ggml-org (and any GGUF community repo)

---

## 0. Prerequisites (all platforms)

```bash
# Debian/Ubuntu
sudo apt install git cmake build-essential libcurl4-openssl-dev

# Fedora
sudo dnf install git cmake gcc-c++ libcurl-devel

# Arch
sudo pacman -S git cmake base-devel curl
```

Get the source:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
```

---

## 1. NVIDIA (CUDA)

### Requirements
- NVIDIA driver (recent; the open `nvidia-open` module is fine)
- CUDA toolkit: `sudo apt install nvidia-cuda-toolkit` or from NVIDIA's repo.
  For very new GPUs (e.g. RTX 50-series / Blackwell) install a recent CUDA
  (12.8+) — older toolkits won't have the arch support.

### Build

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j"$(nproc)"
```

Binaries land in `build/bin/` (e.g. `llama-server`, `llama-cli`, `llama-quantize`).

### Run

```bash
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -ngl 99 \          # offload all layers to GPU (VRAM permitting)
  -c 8192 \          # context size (keep within the model's training limit)
  -fa on \           # flash attention
  --host 127.0.0.1 --port 8080
```

### Sizing rules of thumb
- A Q4_K_XL quant needs roughly `params × 0.57` bytes: a 32B model ≈ 18–20 GB,
  a 14B ≈ 9 GB, an 8B ≈ 5 GB.
- If the model doesn't fit in VRAM, lower `-ngl` (layers stay on CPU) or pick a
  smaller quant. MoE models are the exception — see §4.
- KV cache matters at long context: `--cache-type-k q8_0 --cache-type-v q8_0`
  halves it with negligible quality loss.

### Gotchas
- **Driver/firmware degradation:** on some driver versions, CUDA contexts start
  failing after ~24 h uptime ("device busy or unavailable", NVRM NO_MEMORY in
  dmesg) while already-running contexts keep working. It's the driver, not your
  config — a reboot fixes it.
- If the build fails on your GPU arch, set `CMAKE_CUDA_ARCHITECTURES` to your
  compute capability (e.g. `-DCMAKE_CUDA_ARCHITECTURES=120` for Blackwell).

---

## 2. AMD (ROCm / Vulkan)

### Option A: ROCm (recommended if supported)

Check support: https://rocm.docs.amd.com/en/latest/reference/gpu-openspec-support.html
(RX 7900 series, Radeon 7xxx, and most Instinct cards are supported; some RDNA2
cards work with overrides.)

```bash
# Fedora
sudo dnf install rocm-hip-devel
# Ubuntu: follow ROCm docs for your distro (repo install of rocm-hip-sdk)

cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100   # your gfx target
cmake --build build --config Release -j"$(nproc)"
```

Find your target with `rocminfo | grep gfx` or `lspci -nn | grep VGA`.

Make sure your user is in the `video`/`render` groups, and install the model
with ROCm available at runtime (the build links against it).

### Option B: Vulkan (works on almost everything AMD, even unsupported cards)

```bash
sudo apt install libvulkan-dev vulkan-tools mesa-vulkan-drivers

cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)"
```

Verify with `vulkaninfo --summary`. Vulkan is typically a few % slower than
ROCm on supported hardware but requires no driver special-casing.

### Run

Same as NVIDIA — `llama-server -m model.gguf -ngl 99 -fa on`. The backend is
selected at build time; there is no runtime flag to switch.

---

## 3. Apple Silicon (macOS builds on Linux machines: Asahi)

> Note: llama.cpp on Apple Silicon (Metal) is a macOS thing. If your friend has
> an M-series Mac, everything below also applies on macOS itself — just use
> Homebrew for prerequisites (`brew install cmake llama.cpp` even works for a
> quick start). On Linux, Apple Silicon means Asahi Linux (M1/M2).

### Asahi Linux (M1/M2 on Linux)

Asahi ships its own Metal-enabled Mesa stack. Build llama.cpp with:

```bash
cmake -B build -DGGML_METAL=OFF -DGGML_CPU=ON   # CPU/NEON build
# or, if the Asahi Vulkan stack (via Mesa) is installed:
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)"
```

Practically: on M-series hardware, unified memory means a CPU build with
`-t <performance-cores>` is often perfectly usable (e.g. M2 Pro with 32 GB
runs a 14B Q4 comfortably). Don't chase GPU offload on Linux/Asahi unless the
Vulkan path works for your chip.

### On macOS itself (for completeness)

```bash
brew install cmake
cmake -B build   # Metal is ON by default on Apple Silicon
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)"
./build/bin/llama-server -m model.gguf -ngl 99 -c 8192 --host 127.0.0.1 --port 8080
```

Unified memory rule: usable VRAM ≈ 2/3 of total RAM. A 32 GB Mac runs ~20 GB
of model; a 64 GB Mac runs ~40 GB.

---

## 4. MoE models and hybrid GPU/CPU serving (the fun part)

Mixture-of-Experts models (Qwen3-30B-A3B, Qwen4-35B-A3B, gpt-oss, etc.) have
far fewer *active* parameters than total. If the model doesn't fit in VRAM,
you don't have to give up — keep attention + shared layers on GPU and push the
expert tensors to CPU RAM:

```bash
llama-server -m model.gguf \
  -ngl 99 \
  --n-cpu-moe 39 \      # number of MoE layers to keep on CPU; TUNE THIS
  -c 262144 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0
```

- Start with a high `--n-cpu-moe` and lower it until VRAM is ~90% full, or
  start at 0 and raise it. Wrong value = crash or crawl; this is the one flag
  that must be tuned per model/machine.
- This turns a "doesn't fit" 35B-A3B into a ~40 tok/s server on a 16 GB card
  with 64 GB RAM, because only ~3B params are active per token.
- Dense models: drop `--n-cpu-moe` entirely.

### Speculative decoding (optional, big speedup when it works)

If the model ships an MTP (multi-token-prediction) draft head:

```bash
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
  --spec-draft-n-ubatch 512
```

---

## 5. Sensible defaults worth copying

```bash
  -fa on                          # flash attention (all backends)
  --jinja                         # use the model's chat template
  --cache-type-k q8_0 --cache-type-v q8_0   # KV cache quantization
  --temp 0.7 --top-p 0.95 --top-k 0 --min-p 0.08   # good general sampling
  --alias my-model-name           # name reported by /v1/models
  --host 127.0.0.1 --port 8080    # local only — don't expose without auth
```

Context size: never exceed the model's `n_ctx_train` (shown in the server log
at load, or on the HF repo page).

---

## 6. Run it as a systemd user service

Create `~/.config/systemd/user/llama-server.service`:

```ini
[Unit]
Description=llama-server
After=network-online.target

[Service]
Type=simple
ExecStart=%h/llama.cpp/build/bin/llama-server \
  -m %h/models/my-model.gguf \
  -ngl 99 -c 16384 -fa on \
  --host 127.0.0.1 --port 8080
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now llama-server
journalctl --user -u llama-server -f     # watch it load
curl -s http://127.0.0.1:8080/v1/models  # sanity check
```

Tips:
- Keep it `--host 127.0.0.1` unless you have a real reason (and if you do,
  put it behind a reverse proxy with auth — llama-server has no auth of its own).
- If you don't want the server eating VRAM at every login, leave out
  `enable` and start it on demand.
- `LD_LIBRARY_PATH` may be needed if the build links against a non-standard
  CUDA/ROCm location; check `ldd build/bin/llama-server` for "not found".

---

## 7. Quick troubleshooting

| Symptom | Likely cause |
|---|---|
| `unknown architecture` at load | llama.cpp too old for the model — `git pull` and rebuild |
| OOM at load | lower `-ngl`, smaller quant, or smaller `-c` |
| CUDA "device busy or unavailable" after long uptime | driver/GSP degradation — reboot (NVIDIA) |
| Slow prompt eval on CPU-heavy split | expected; MoE hybrid (§4) is the mitigation |
| Garbage output | wrong chat template — make sure `--jinja` is on and the GGUF has a template |

Have fun. Start with a small model (8B Q4) to validate the build, then work up.

---

## 8. Ready-made units

`systemd/` contains two commented example units from a real deployment:

- `llama-server.service.example` — MoE hybrid GPU/CPU chat server (§4 layout)
- `llama-embed.service.example` — CPU-only embeddings endpoint

Copy, adjust the model paths, install as described in §6.