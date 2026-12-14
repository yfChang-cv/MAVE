# AGENTS.md — deploy & run MAVE

Instructions for coding agents (and humans) to set up this repo and launch the stack.
Prefer this file over scattering absolute paths into source.

## Repo map

```text
MAVE/
├── code/
│   ├── pipeline/     # full stack: observe → agent → verify
│   ├── just_agent/   # pure-prompt baseline (video + prompt only; no pipeline tools)
│   └── eval/         # MAVEBench scoring (Blender)
├── dataset/prepare_data/   # smoke-ready Metric Observation packs (if shipped)
├── benchmark/        # MAVEBench layout (download from HF)
├── outputs/          # local runs (gitignored)
└── AGENTS.md         # this file
```

| Goal | Entry |
| --- | --- |
| Full MAVE (observation + agent) | `code/pipeline/` |
| Pure-prompt agent only | `code/just_agent/` |
| Score `scene.blend` | `code/eval/` |

Detail docs: [`code/pipeline/README.md`](./code/pipeline/README.md) · [`code/eval/README.md`](./code/eval/README.md) · [`code/just_agent/README.md`](./code/just_agent/README.md).

## Reference environment (authors')

| Need | Version |
| --- | --- |
| Python | **3.11** (conda env `whitebox`) |
| PyTorch | **2.10.0+cu128** + torchvision **0.25.0+cu128** |
| Other pip | `code/pipeline/requirements.txt` (transformers **5.20.2**, …) |
| Blender | **4.5.14 LTS** (4.5.x LTS OK) + `ffmpeg` on `PATH` |
| GPU | NVIDIA, driver OK with CUDA **12.8** wheels |

```bash
conda create -y -n whitebox python=3.11 && conda activate whitebox
pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r code/pipeline/requirements.txt
python -c "import torch,cv2,transformers,yaml; print(torch.__version__, torch.cuda.is_available())"
```

Blender has its own Python — do not install `bpy` into `whitebox`.  
Put `blender` on `PATH` or set `BLENDER=` / `paths.yaml` → `blender_real`.

**Observe** (Metric Observation) also needs local perception checkpoints; copy `env.sh.example` and fill these paths (worker loads six models). Agent / eval on prepared `scene.blend` or `prepare_data` do **not** need those weights.

| Env | Model |
| --- | --- |
| `DA3_SRC` / `DA3_MODEL` | Depth Anything 3 |
| `SAM3_MODEL` | SAM 3 (person track) |
| `BODY_SRC` / `BODY_MODEL` + `DINOV3_SRC` | SAM 3D Body (+ DINOv3 backbone source) |
| `M2F_MODEL` | Mask2Former (ADE panoptic) |
| `DETR_MODEL` | RT-DETR (vehicles / extras) |
| `DINO_MODEL` | DINOv2 (person appearance / identity) |

Do **not** hard-code machine home paths into tracked source. Use `env.sh` / `paths.yaml`.

## 1) Machine config (required once)

```bash
cp code/pipeline/env.sh.example code/pipeline/env.sh
cp code/pipeline/shared/paths.yaml.example code/pipeline/shared/paths.yaml
# edit: WB_PYTHON, BLENDER (, observe model paths only if you run observe)
source code/pipeline/env.sh
"$WB_PYTHON" -c "import torch,cv2,yaml; print('ok', torch.__version__, torch.cuda.is_available())"
```

`env.sh` / `paths.yaml` are **gitignored**; only `*.example` ship.

### `paths.yaml`

Fill absolute paths (see comments in the example):

| Key | Meaning |
| --- | --- |
| `root` | `…/MAVE/code/pipeline` |
| `wb_python` | same as `$WB_PYTHON` |
| `blender_real` | real Blender binary (wrap uses this) |
| `dsh_bin` | `dsh` binary (only if `--harness dsh`) |
| `data_gt50` | prepared observation root (`data_ready.json` + `agent/`) |
| `videos_json` | optional; required for `just_agent` unless `--videos-json` |
| `out_root` / `out_root_dev` | run outputs |
| `keys_root` | `…/MAVE/code/pipeline/config/keys` |

## 2) API keys

```bash
cp code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env.example \
   code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env
# edit: DEEPSEEK_API_KEY=...
# same pattern for pipeline/claude/ and pipeline/codex/
```

| Harness | Typical model | Env var |
| --- | --- | --- |
| `dsh` | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `claude` | `claude-opus-5-5` | `OPENROUTER_API_KEY` / `ANTHROPIC_AUTH_TOKEN` (or direct `ANTHROPIC_API_KEY`) |
| `codex` | `openai/gpt-6.1-sol` | `OPENROUTER_API_KEY` |

Layout: `config/keys/pipeline/<harness>/<model_slug>.env`  
Shipped: one `*.env.example` per harness (`dsh` / `claude` / `codex`).  
**Never commit filled `.env` files** (gitignored).

Install the matching CLI (`dsh` / Claude Code / Codex) and ensure it is on `PATH` when the harness runs.

## 3) Data

| Need | Source |
| --- | --- |
| Smoke prepare packs | Run observe yourself, or use a local `dataset/prepare_data/` (not shipped; multi-GB) |
| MAVEBench annotations | HF [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE) → `benchmark/mavebench/` |
| Film clips (eval `--viz`) | gated HF [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film) → `benchmark/film/` |

## 4) Run — Metric Observation

Video → `data_ready.json` + `agent/` pack:

```bash
source code/pipeline/env.sh
$WB_PYTHON code/pipeline/observe/run.py \
  --list videos.txt \
  --out /path/to/prepare_root \
  --gpus 0,1,2,3
```

Requires perception weights from `env.sh`. For agent-only smoke, skip this and use `dataset/prepare_data/`.

## 5) Run — Agentic modeling (full MAVE)

```bash
source code/pipeline/env.sh
$WB_PYTHON code/pipeline/run_one.py \
  --case WV3K_0001 \
  --harness dsh \
  --gpu 0 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev
```

Batch:

```bash
$WB_PYTHON code/pipeline/run_batch.py \
  --harness dsh \
  --gpus 0,1,2,3 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev \
  --only WV3K_0001,WV3K_0002
```

Other harnesses: `--harness codex` (OpenRouter) or `--harness claude` (OpenRouter / Anthropic).

Per-case outputs: `scene.blend`, `whitemodel.mp4`, `run.json`, `agent/`.

Agent stop signal: write `log.md` and exit; harness post-renders `scene.blend` → `whitemodel.mp4`.

## 6) Run — pure prompt (`just_agent`)

Isolated baseline: agent sees **only** `video.mp4` + filled prompt (no `step.py` / observation toolkit).  
Reuses `code/pipeline/shared` + `harness/` + `paths.yaml`.

Requires a videos index JSON (`[{"code":"R237","path":"/abs/video.mp4"}, …]`):

```bash
source code/pipeline/env.sh
# fill paths.yaml videos_json=…  OR pass --videos-json
# keys: config/keys/pure/<harness>/… (missing → _test/ smoke fallback)
$WB_PYTHON code/just_agent/run_one.py \
  --case R237 \
  --harness dsh \
  --gpu 0 \
  --videos-json /path/to/videos.json
```

Prompts: `code/just_agent/prompts/whitemodel.txt` (EN) / `whitemodel_zh.txt` (ZH).  
Post-render: `code/just_agent/tools/render_blend_whitemodel.py` (`BLENDER` / `FFMPEG` / `WB_PYTHON`).

## 7) Run — eval

Method layout: `<method_root>/<shot_id>/scene.blend`

```bash
# smoke on shipped examples
python code/eval/evaluate.py \
  --method pure=code/eval/examples/pure_gpt-6.1-sol \
  --method mave=code/eval/examples/mave_gpt-6.1-sol \
  --clips F002 \
  --out outputs/eval_examples \
  --no-baseline

# full MAVEBench (needs benchmark/mavebench)
bash code/eval/run.sh --method mine=/path/to/outputs
```

## Agent checklist (do this in order)

1. Confirm GPU / Blender / Python import smoke tests pass.
2. Copy and fill `env.sh` + `paths.yaml` (never commit).
3. Copy and fill one harness `*.env` (never commit).
4. Prefer smoke on `dataset/prepare_data` + `run_one.py` before full observe.
5. Then eval a single shot; then scale batch / observe.
6. Do not paste secrets or machine home paths into prompts, README, or tracked code.

## What must not ship

| Item | Why |
| --- | --- |
| `code/pipeline/env.sh` | Machine-local |
| `code/pipeline/shared/paths.yaml` | Machine-local |
| `code/pipeline/config/keys/**/*.env` | API secrets |
| Hardcoded `/home/…/changyifan/…` in source | Leak author layout |

Tracked templates only: `*.example`, `paths.yaml.example`, `env.sh.example`.
