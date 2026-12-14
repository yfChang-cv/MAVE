<div align="center">

<h1>
MAVE: Reconstructing Editable 3D Blockouts<br>
from Film Shots
</h1>

<img src="assets/mave.png" width="420"/>

[![Paper](https://img.shields.io/badge/arXiv-2611.22464-b31b1b.svg)](https://arxiv.org/abs/2611.22464)
[![Project](https://img.shields.io/badge/Project-Page-blue.svg)](https://yfChang-cv.github.io/MAVE/)
[![MAVEBench & MAVEData-3K](https://img.shields.io/badge/MAVEBench%20%26%20MAVEData--3K-Hugging%20Face-yellow.svg)](https://huggingface.co/datasets/yfChang/MAVE)
[![Film](https://img.shields.io/badge/Film%20Media-Gated-orange.svg)](https://huggingface.co/datasets/yfChang/MAVE-film)

**Yifan Chang<sup>1,2,5\*</sup>, Jian Yang<sup>1,3\*</sup>, Jiangnan Shao<sup>1,4\*</sup>, Xiaofeng Wang<sup>6</sup>,**<br>
**Zhaoxin Fan<sup>7</sup>, Renjing Xu<sup>4</sup>, Ming Lu<sup>8</sup>, Xingang Wang<sup>2</sup>, Zheng Zhu<sup>1</sup>**

<sup>1</sup>GigaAI &nbsp; <sup>2</sup>CASIA &nbsp; <sup>3</sup>RUC &nbsp; <sup>4</sup>HKUST (GZ)<br>
<sup>5</sup>UCAS &nbsp; <sup>6</sup>THU &nbsp; <sup>7</sup>BUAA &nbsp; <sup>8</sup>ZPark IPC

<sup>\*</sup>Equal contribution

</div>

## 🔥 News

- **[2026.12]** Code is released (`code/pipeline`, `code/just_agent`, `code/eval`). See [`AGENTS.md`](./AGENTS.md).
- **[2026.11]** **MAVEBench** is released: annotations ([`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE)) and gated film media ([`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film)).
- **[2026.11]** Paper is available on [arXiv](https://arxiv.org/abs/2611.22464).
- **[2026.11]** Repository is online. MAVEData-3K will be released later.

## 📌 Release Status

- ✅ ~~Paper ([arXiv](https://arxiv.org/abs/2611.22464))~~
- ✅ ~~Project page ([GitHub Pages](https://yfChang-cv.github.io/MAVE/))~~
- ✅ ~~Code of MAVE (**public** — [`code/`](./code) · setup [`AGENTS.md`](./AGENTS.md))~~
- ✅ ~~MAVEBench (**public** annotations [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE) · gated film [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film) · eval [`code/eval/`](./code/eval))~~
- [ ] MAVEData-3K (**coming soon**)

## 🔓 Access Policy

| Content | Access |
| --- | --- |
| **Code** | Public (this repository) |
| **Our annotations** | Public: [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE) |
| **Film source media** (MAVEBench) | Gated: [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film) — request access |

HF gating is repo-wide, so we publish **two datasets in one Collection**: [MAVE](https://huggingface.co/collections/yfChang/mave-6afc28d150cd379e072c4d9e). Annotations stay publicly downloadable; film media requires manual approval. Details: [`docs/huggingface_release.md`](./docs/huggingface_release.md).

Film shots remain copyrighted by their original rights holders. We release our own annotations publicly; film media is distributed only after gated access is approved for research use. **MAVEBench** annotations and film clips are available now; MAVEData-3K will follow later.

## 📖 Abstract

Animated 3D blockouts support previsualization and provide structural conditions for video generation, but manually reconstructing them from reference videos is costly. We introduce **MAVEBench**, a benchmark of 50 film shots and 416 keyframes for evaluating camera motion, spatial layout, and character blocking. We propose **MAVE**, a video-to-blockout framework combining **M**etric observation, **A**gentic modeling, and evidence-based **VE**rification. It recovers cameras, human motion, and geometric evidence in a shared metric coordinate system, then constructs an editable environment under observation constraints with programmatic checks for refinement. The outputs are editable Blender scenes and frame-aligned blockout videos. On MAVEBench, MAVE improves overall scores by **27.5–41.1** points across three agents over vanilla baselines. With DeepSeek-1017, it achieves a score of **73.2** at only **$0.054** average API cost per shot, while reducing total reconstruction time by **53%**. We also construct **MAVEData-3K**, a dataset of 3,000 blockout–video pairs for public release. Creators can change viewpoints and character paths, then render the edited scenes to condition video generation.

## 🧩 Overview

| Component | Description | Access |
| --- | --- | --- |
| [`code/`](./code) | [`pipeline/`](./code/pipeline) inference + [`eval/`](./code/eval) | Public — see [`code/README.md`](./code/README.md) |
| [`benchmark/`](./benchmark) | **MAVEBench** annotations & evaluation; film media via HF gated | Annotations public · media gated |
| [`dataset/`](./dataset) | **MAVEData-3K** pairs; film media via HF gated | Annotations public · media gated |
| [`assets/`](./assets) | Figures and demo materials | Public |

## 🛠️ Method

<p align="center">
  <img src="assets/pipeline.png" width="100%"/>
  <br>
  <em>MAVE pipeline: Metric Observation → Agentic Modeling → Evidence-Based Verification.</em>
</p>

MAVE reconstructs editable blockouts in three stages:

1. **Metric Observation** — recover cameras, human motion, and geometric evidence in a shared metric frame  
2. **Agentic Modeling** — construct named, editable scene primitives under observation constraints  
3. **Evidence-Based Verification** — report depth conflicts, missing coverage, and human–environment inconsistencies for refinement  

Installation and inference: [`AGENTS.md`](./AGENTS.md) (agent-oriented setup) · [`code/pipeline/README.md`](./code/pipeline/README.md).

## 🎬 Qualitative Comparison

Interactive tabs: [project page](https://yfChang-cv.github.io/MAVE/#comparison) (coming soon).

https://github.com/user-attachments/assets/33080d7e-4381-41d3-8f63-ae4c125d7bb0

https://github.com/user-attachments/assets/c783ee84-57ff-4f5c-af7a-f74281cbd3fe

https://github.com/user-attachments/assets/98a1c71e-5b8c-4480-b909-dc1c907541f7

## 🎯 Applications

<p align="center"><b>Change character trajectory</b></p>

https://github.com/user-attachments/assets/084f06c4-2d42-4543-9770-9e6d944b68e8

<p align="center"><b>Change camera trajectory</b></p>

https://github.com/user-attachments/assets/249149d9-cac7-42a4-b8e1-cf46811b77f7

<p align="center"><b>Person exo→ego</b></p>

https://github.com/user-attachments/assets/0ddb2248-f198-42cd-8f66-3002ec2d8177

<p align="center"><b>Robot exo→ego</b></p>

https://github.com/user-attachments/assets/a2034fb5-f14f-499a-8f77-ee345c28d725

## 📊 MAVEBench

MAVEBench evaluates video-to-blockout reconstruction on **50 film shots** along three axes: camera motion, spatial layout, and character blocking. Total is the mean of the three axis scores (0–100). **Best** / <ins>second-best</ins> among reconstruction methods are highlighted. All MAVE runs share cameras from Metric Observation.

<p align="center"><b>Reconstruction quality</b></p>

<div align="center">

| Method | ORE↓ | RRA@15↑ | RTA@15↑ | Cam.↑ | OrdAcc↑ | HOTA↑ | MaskIoU↑ | Char.↑ | Total↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Reconstruction | 0.168 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 |
| *Vanilla* | | | | | | | | | |
| GPT-6.1 Sol | <ins>0.060</ins> | <ins>0.571</ins> | 0.215 | <ins>0.477</ins> | 0.609 | 0.421 | 0.324 | 0.373 | 48.6 |
| Claude Opus 5.5 | 0.077 | 0.542 | <ins>0.247</ins> | 0.444 | 0.585 | 0.264 | 0.175 | 0.220 | 41.6 |
| DeepSeek-1017 | 0.123 | 0.430 | 0.184 | 0.293 | 0.596 | 0.260 | 0.191 | 0.226 | 37.2 |
| Claude Sonnet 5.5 | 0.135 | 0.346 | 0.209 | 0.250 | 0.534 | 0.195 | 0.131 | 0.163 | 31.6 |
| Kimi K3.1 Pro | 0.156 | 0.208 | 0.185 | 0.155 | 0.511 | 0.215 | 0.152 | 0.183 | 28.3 |
| **MAVE (Ours)** | | | | | | | | | |
| GPT-6.1 Sol | **0.005** | **1.000** | **0.844** | **0.938** | **0.781** | **0.627** | **0.499** | **0.563** | **76.1** |
| DeepSeek-1017 | **0.005** | **1.000** | **0.844** | **0.938** | <ins>0.717</ins> | 0.604 | 0.478 | 0.541 | <ins>73.2</ins> |
| Claude Sonnet 5.5 | **0.005** | **1.000** | **0.844** | **0.938** | 0.695 | <ins>0.612</ins> | <ins>0.485</ins> | <ins>0.548</ins> | 72.7 |

</div>

<p align="center"><b>Reconstruction efficiency</b> &nbsp;·&nbsp; <i>+ Metric Observation: 1m28s</i></p>

<div align="center">

| Method | Agent Time↓ | # Primitives | Cost↓ | Total↑ |
| :--- | :---: | :---: | :---: | :---: |
| *Vanilla* | | | | |
| GPT-6.1 Sol | 22m41s | 273.1 | $0.385 | 48.6 |
| Claude Opus 5.5 | 15m50s | 36.4 | $0.644 | 41.6 |
| DeepSeek-1017 | 20m25s | 182.3 | <ins>$0.074</ins> | 37.2 |
| Claude Sonnet 5.5 | **3m46s** | 67.7 | $0.341 | 31.6 |
| Kimi K3.1 Pro | 24m53s | 271.2 | $0.368 | 28.3 |
| **MAVE (Ours)** | | | | |
| GPT-6.1 Sol | 13m11s | 115.5 | $0.445 | **76.1** |
| DeepSeek-1017 | 9m17s | 68.3 | **$0.054** | <ins>73.2</ins> |
| Claude Sonnet 5.5 | <ins>4m36s</ins> | 20.9 | $0.363 | 72.7 |

</div>

**Access.** Annotations: [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE) (also staged under [`benchmark/`](./benchmark)). Evaluation: [`code/eval/`](./code/eval). Film source media: request access at [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film).

## 📦 MAVEData-3K (Coming Soon)

MAVEData-3K contains **3,000** blockout–video pairs. Each reconstructed scene is rendered with the recovered camera trajectory to produce a frame-aligned blockout video for training blockout-conditioned generation models.

**Access.** Our annotations / derived metadata: [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE). Film-related media: gated [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film). See [`dataset/`](./dataset).

## 📁 Repository Structure

```text
MAVE/
├── assets/        # teaser & demo materials
├── code/          # MAVE implementation (coming soon) + eval
├── benchmark/     # MAVEBench staging (annotations released on HF)
├── dataset/       # MAVEData-3K release (coming soon)
└── README.md
```

## 📝 Citation

If you find MAVE useful, please cite:

```bibtex
@misc{chang2026mavereconstructingeditable3d,
      title={MAVE: Reconstructing Editable 3D Blockouts from Film Shots}, 
      author={Yifan Chang and Jian Yang and Jiangnan Shao and Xiaofeng Wang and Zhaoxin Fan and Renjing Xu and Ming Lu and Xingang Wang and Zheng Zhu},
      year={2026},
      eprint={2611.22464},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.22464}, 
}
```

## 📮 Contact

For questions about MAVE, MAVEBench, or MAVEData-3K, please open an [issue](https://github.com/yfChang-cv/MAVE/issues).

## 📄 License

- **Code** — [MIT](./LICENSE) ([`code/`](./code): pipeline, just_agent, eval).  
- **Our annotations** — [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).  
- **Film source media** — copyright remains with the original rights holders; distributed only via Hugging Face gated access for approved research use.
