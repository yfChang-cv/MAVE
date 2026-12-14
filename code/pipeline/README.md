# MAVE Pipeline

```text
Metric Observation → Agentic Modeling → Evidence-Based Verification
```

| Path | Stage | Entry |
| --- | --- | --- |
| [`observe/`](./observe) | Metric Observation | `observe/run.py` |
| [`agent/`](./agent) | Agentic Modeling + Verification | `agent/run.py` + `agent/tools/` |
| [`run_one.py`](./run_one.py) / [`run_batch.py`](./run_batch.py) | Runner | prepared case → `scene.blend` |
| [`harness/`](./harness) | LLM CLIs | dsh / Claude / Codex |
| [`shared/`](./shared) | paths, batch, Blender wrap | `paths.yaml` |
| [`config/keys/`](./config/keys) | API keys | `*.env.example` → `.env` |

```text
pipeline/
├── observe/
│   ├── run.py              # video → data_ready.json + agent/
│   ├── pack.py             # build agent observation pack
│   ├── worker.py           # multi-GPU prepare worker
│   └── perception/         # DA3 / SAM / scene solve (fuse + core)
├── agent/
│   ├── run.py              # agent loop + final render
│   ├── TASK.md / TOOLS_CARD.md
│   └── tools/              # query / step / finish / …
├── run_one.py / run_batch.py
├── env.sh
├── harness/ · shared/ · config/
└── requirements.txt
```

## Setup

Full reproducible stack (Python **3.11** + torch **cu128** + Blender **4.5.14** + perception HF ids): **[`AGENTS.md`](../../AGENTS.md)**.

```bash
# Python (see AGENTS.md for torch cu128 + pinned requirements.txt)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r code/pipeline/requirements.txt

cp code/pipeline/shared/paths.yaml.example code/pipeline/shared/paths.yaml
cp code/pipeline/env.sh.example code/pipeline/env.sh
# edit model / Blender / python paths, then:
source code/pipeline/env.sh

cp code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env.example \
   code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env
# fill DEEPSEEK_API_KEY=
```

## 1) Observe

```bash
$WB_PYTHON code/pipeline/observe/run.py \
  --list videos.txt \
  --out /path/to/prepare_root \
  --gpus 0,1,2,3
```

Prepared samples for smoke tests: `dataset/prepare_data/`.

## 2) Agent

```bash
$WB_PYTHON code/pipeline/run_one.py \
  --case WV3K_0001 \
  --harness dsh \
  --gpu 0 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev

$WB_PYTHON code/pipeline/run_batch.py \
  --harness dsh \
  --gpus 0,1,2,3 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev \
  --only WV3K_0001,WV3K_0002
```

Output per case: `scene.blend`, `whitemodel.mp4`, `run.json`, `agent/`.

## 3) Eval

See [`../eval/README.md`](../eval/README.md). Method root layout: `<method>/<shot_id>/scene.blend`.
