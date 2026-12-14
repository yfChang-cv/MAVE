# Metric Observation (`observe/`)

```bash
source code/pipeline/env.sh
$WB_PYTHON code/pipeline/observe/run.py VIDEO.mp4 \
  --out /path/to/prepare_root --gpus 0
```

| File | Role |
| --- | --- |
| `run.py` | Batch / single-video entry |
| `pack.py` | Build `agent/` pack from perception outputs |
| `worker.py` | One process per GPU (models loaded once) |
| `perception/` | fuse + core perception stack |
| `empty_start.py` | Convert coarse start → empty start |
| `occupancy.py` | Optional occupancy coarse boxes |

Writes `prepare_root/<stem>/data_ready.json` + `agent/` (consumed by `pipeline/run_one.py`).
