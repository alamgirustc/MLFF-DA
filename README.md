<div align="center">

# MLFF-DA

### Multi-Level Feature Fusion with Dual Attention for Enhanced Image Captioning

[![Paper](https://img.shields.io/badge/Paper-Expert%20Systems%20with%20Applications-0B5CAD)](https://www.sciencedirect.com/science/article/pii/S095741742602796X)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.eswa.2026.133888-blue)](https://doi.org/10.1016/j.eswa.2026.133888)
[![Dataset](https://img.shields.io/badge/Dataset-MS%20COCO%202014-green)](https://cocodataset.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)

Official implementation of **MLFF-DA**, an image-captioning framework that explicitly fuses region appearance, bounding-box geometry, and RoI-level semantic features.

[Paper](https://www.sciencedirect.com/science/article/pii/S095741742602796X) · [DOI](https://doi.org/10.1016/j.eswa.2026.133888) · [Repository](https://github.com/alamgirustc/MLFF-DA) · [Pretrained Models](#pretrained-models-and-results)

</div>

---

## Overview

Image captioning models must produce descriptions that are both fluent and visually grounded. Region-based captioners commonly rely mainly on detector appearance features, while explicit geometric layout and region-level semantic cues are often weakly integrated.

**MLFF-DA** addresses this limitation by representing every region of interest with three complementary cues:

1. **Detector appearance features** extracted using Faster R-CNN with a ResNet-101 backbone.
2. **Six-dimensional geometric descriptors** derived from bounding-box properties: `x`, `y`, `w`, `h`, aspect ratio, and area.
3. **RoI-level semantic embeddings** extracted from cropped regions using a ResNet-101 CNN encoder.

The three streams are projected into a shared feature space and fused progressively through a **geometry-first, semantics-second dual-gating strategy**. A conventional multi-head self-attention block then refines dependencies among the fused regions before caption generation with an attention-based two-layer LSTM decoder.

> The principal contribution is the explicit appearance–geometry–semantic RoI fusion and its progressive dual-gating design. The contextual self-attention block is a standard supporting component and is not presented as a new attention mechanism or as evidence that the complete model is globally lightweight.

## Architecture at a Glance

```text
Input image
    │
    ├── Faster R-CNN / ResNet-101 ──► RoI appearance features (2048-D)
    ├── Bounding boxes ─────────────► Geometry [x, y, w, h, ratio, area] (6-D)
    └── RoI crops / ResNet-101 ─────► RoI semantic features (2048-D)
                                      │
                                      ▼
                       Projection to shared 1024-D space
                                      │
                                      ▼
                          Geometric feature-wise gate
                                      │
                                      ▼
                           Semantic feature-wise gate
                                      │
                                      ▼
                              Residual RoI fusion
                                      │
                                      ▼
                  Standard multi-head self-attention refinement
                                      │
                                      ▼
                         Two-layer attention-based LSTM
                                      │
                                      ▼
                              Generated caption
```

## Main Results

Experiments use the **MS COCO 2014 Karpathy split** with 113,287 training images, 5,000 validation images, and 5,000 test images. Each image has five reference captions.

| Training stage | B@1 | B@2 | B@3 | B@4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cross-Entropy (XE) | 78.1 | 62.8 | 49.4 | 38.4 | 28.8 | 58.1 | 121.2 | 22.0 |
| CIDEr-optimized SCST | 81.1 | 66.0 | 51.9 | 40.0 | 29.4 | 59.3 | 130.8 | 23.1 |

These results show strong lexical accuracy and competitive semantic consistency. The paper reports the findings in a balanced manner: MLFF-DA is competitive across the evaluated metrics, but it is not claimed to outperform every recent captioning model on every metric.

## Pretrained Models and Results

| Training stage | Pretrained checkpoint | Test results |
|---|---|---|
| Cross-Entropy (XE) | [Download `.pth` model](https://drive.google.com/file/d/1W44Q_b3KBS5O5qEpFJiYhAWj1PaAP2d7/view?usp=sharing) | [Download XE test results](https://drive.google.com/file/d/1f9cPQ3AVVWrIBaFtbdrUdBLCA-sxDA57/view?usp=sharing) |
| CIDEr-optimized SCST | [Download `.pth` model](https://drive.google.com/file/d/1vBSK405iy8va9MpC5oTHUkfSeU4K0S0i/view?usp=sharing) | [Download SCST test results](https://drive.google.com/file/d/15IbaZeo_ezIzjMD1RG0C2CkuoHq-VQd-/view?usp=sharing) |

## Repository Structure

```text
MLFF-DA/
├── blocks/                 # Attention and feature-processing blocks
├── datasets/               # COCO dataset and data-loading utilities
├── evaluation/             # Caption evaluation pipeline
├── experiments/
│   ├── xlan/               # Cross-entropy configuration and training script
│   └── xlan_rl/            # SCST/CIDEr optimization configuration and script
├── layers/                 # Neural-network layers
├── lib/                    # Configuration and common utilities
├── losses/                 # Cross-entropy and reinforcement-learning losses
├── models/                 # Captioning model definitions
├── optimizer/              # Optimizer wrappers
├── scorer/                 # CIDEr and reward-scoring utilities
├── tools/                  # Feature, label, geometry, and cache preprocessing
├── main.py                 # Training entry point
├── main_test.py            # Evaluation entry point
└── README.md
```

## Requirements

The codebase inherits the environment assumptions of the X-LAN implementation. A CUDA-enabled GPU is required by the current training and evaluation entry points.

- Python 3
- CUDA 10 or a compatible CUDA/PyTorch environment
- NumPy
- tqdm
- easydict
- PyYAML
- PyTorch (> 1.0 in the original codebase)
- torchvision
- pycocotools
- [coco-caption](https://github.com/ruotianluo/coco-caption)

A basic environment can be prepared as follows:

```bash
git clone https://github.com/alamgirustc/MLFF-DA.git
cd MLFF-DA

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch torchvision numpy tqdm easydict pyyaml pycocotools
```

Install and configure `coco-caption` separately for BLEU, METEOR, ROUGE-L, CIDEr, and SPICE evaluation.

> The repository does not currently provide a pinned `requirements.txt` or `environment.yml`. Package versions may therefore need adjustment for newer CUDA and PyTorch releases.

## Data Preparation

### 1. MS COCO 2014

Download the MS COCO 2014 images and annotations and organize the data using the Karpathy split.

- [MS COCO](https://cocodataset.org/)
- [Karpathy split preparation reference](https://github.com/ruotianluo/self-critical.pytorch)

### 2. Bottom-up Faster R-CNN features

Download the [bottom-up attention features](https://github.com/peteanderson80/bottom-up-attention) and convert the TSV features to compressed NumPy files:

```bash
python2 tools/create_feats.py \
  --infeats /path/to/bottom_up_tsv \
  --outfolder /path/to/mscoco/feature/up_down_100
```

### 3. Caption labels and evaluation files

Prepare the following resources using the scripts under `tools/` and the standard COCO/Karpathy preprocessing pipeline:

```text
mscoco/
├── sent/
│   ├── coco_train_input.pkl
│   └── coco_train_target.pkl
├── txt/
│   ├── coco_train_image_id.txt
│   ├── coco_val_image_id.txt
│   ├── coco_test_image_id.txt
│   └── coco_vocabulary.txt
└── misc/
    ├── captions_val5k.json
    ├── captions_test5k.json
    ├── coco_train_gts.pkl
    └── coco_train_cider.pkl
```

Relevant utilities include:

```bash
python tools/create_labels.py --help
python tools/cider_cache.py --help
```

### 4. Geometric features

For every RoI bounding box `(x, y, w, h)`, MLFF-DA uses the descriptor:

```text
[x, y, w, h, w / h, w × h]
```

The values are normalized before fusion. The repository includes geometry-related preprocessing utilities:

```text
tools/prepro_bbox_relative_coords.py
tools/geo_feat.py
```

Edit the input and output paths in these scripts or pass the available command-line arguments before running them. Store the resulting files in the directory referenced by `DATA_LOADER.GEO_FEATS_FOLDER`.

### 5. RoI semantic CNN features

Crop each detected RoI, resize it to 224 × 224, apply ImageNet normalization, and extract a 2048-dimensional feature with a ResNet-101 encoder without its final classifier. Cache one feature file per image in the directory referenced by `DATA_LOADER.ADD_FEATS_FOLDER`.

A recommended feature layout is:

```text
mscoco/feature/
├── up_down_100/             # Faster R-CNN appearance features
├── up_down_100_box/         # RoI bounding boxes
├── gsix/geo_feats/          # Normalized 6-D geometric features
└── cnn_feats/add_feats/     # 2048-D RoI semantic CNN features
```

## Configuration

Update all dataset, annotation, feature, and vocabulary paths in:

```text
experiments/xlan/config.yml
experiments/xlan_rl/config.yml
```

The checked-in configurations contain machine-specific absolute paths such as `/gdata/Alamgir/mscoco/...`. Replace every such path with a path valid on your system.

The training code also contains environment-specific checkpoint locations in the `snapshot_path()` and `save_model()` methods of `main.py`. For a portable setup, change these locations to the experiment folders, for example:

```text
experiments/xlan/snapshot/
experiments/xlan_rl/snapshot/
```

### Paper configuration

The manuscript reports the following principal settings:

| Setting | Value |
|---|---|
| Detector appearance dimension | 2048 |
| RoI semantic CNN dimension | 2048 |
| Geometric descriptor dimension | 6 |
| Shared/hidden dimension | 1024 |
| Attention heads | 8 |
| Batch size | 30 |
| Optimizer | Adam |
| Learning rate | 1e-5 with reduce-on-plateau |
| Gradient clipping | 0.1 |
| Scheduled sampling | Start epoch 6; increment 0.05; maximum 0.5 |
| XE training | 70 epochs |
| SCST training | 50 epochs |
| Beam size | 3 |
| Maximum caption length | 17 |

> Some values in the current public YAML files retain legacy X-LAN defaults. Update the configurations to the settings above when reproducing the paper's reported experiments.

## Training

### Cross-Entropy training

For the existing multi-GPU script:

```bash
bash experiments/xlan/train.sh
```

A single-GPU alternative is:

```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py --folder ./experiments/xlan
```

### CIDEr optimization with SCST

Place the selected XE checkpoint in the location expected by `main.py`, set the correct checkpoint epoch, and run:

```bash
CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --folder ./experiments/xlan_rl \
  --resume <XE_CHECKPOINT_EPOCH>
```

The provided script currently uses epoch `47` as an example:

```bash
bash experiments/xlan_rl/train.sh
```

Change the epoch in the script when your selected XE checkpoint has a different filename.

## Evaluation

`main_test.py` expects checkpoints named as follows:

```text
<experiment_folder>/snapshot/caption_model_<epoch>.pth
```

### Evaluate the Cross-Entropy checkpoint

```bash
mkdir -p experiments/xlan/snapshot
# Copy the downloaded XE checkpoint to:
# experiments/xlan/snapshot/caption_model_<epoch>.pth

CUDA_VISIBLE_DEVICES=0 python3 main_test.py \
  --folder ./experiments/xlan \
  --resume <epoch>
```

### Evaluate the CIDEr-optimized checkpoint

```bash
mkdir -p experiments/xlan_rl/snapshot
# Copy the downloaded SCST checkpoint to:
# experiments/xlan_rl/snapshot/caption_model_<epoch>.pth

CUDA_VISIBLE_DEVICES=0 python3 main_test.py \
  --folder ./experiments/xlan_rl \
  --resume <epoch>
```

Ensure that the checkpoint filename, `--resume` value, experiment configuration, vocabulary, feature directories, and annotation paths correspond to the same training stage.

## Reproducibility Notes

- Fix seeds for Python, NumPy, and PyTorch.
- Cache detector appearance features and RoI semantic CNN embeddings before training.
- Preserve the same RoI order across appearance, geometry, and semantic feature files.
- Pad or truncate variable-length RoI sets consistently and apply the same validity mask in contextual refinement and decoder attention.
- Select the best checkpoint using validation CIDEr.
- Use beam size 3 for the main reported SCST evaluation.
- Avoid mixing XE and SCST configuration files, checkpoints, or result files.

## Efficiency Profile

Under the profiling setup reported in the paper—single NVIDIA RTX 3080 Ti, beam size 3, maximum sequence length 17, and 50 retained RoIs—MLFF-DA has:

| Measure | Value |
|---|---:|
| Trainable parameters | 79.45 M |
| Teacher-forced forward-pass cost | 8.38 GFLOPs/image |
| Average generation latency | 122.25 ± 1.74 ms/image |

These measurements characterize the reported implementation under one controlled setup. Runtime will vary with hardware, software versions, feature extraction, the number of retained RoIs, sequence length, and decoding settings.

## Authors and Publication

**Mohammad Alamgir Hossain, Md Bipul Hossen, Md Atiqur Rahman, Md Shohidul Islam, Md Ibrahim Abdullah, and ZhongFu Ye**  
*Expert Systems with Applications* (2026), Article 133888.  
DOI: [10.1016/j.eswa.2026.133888](https://doi.org/10.1016/j.eswa.2026.133888)

## Citation

Please cite the published article when using this repository:

```bibtex
@article{hossain2026mlffda,
  title   = {MLFF-DA: Multi-Level Feature Fusion with Dual Attention for Enhanced Image Captioning},
  author  = {Hossain, Mohammad Alamgir and Hossen, Md Bipul and Rahman, Md Atiqur and Islam, Md Shohidul and Abdullah, Md Ibrahim and Ye, ZhongFu},
  journal = {Expert Systems with Applications},
  year    = {2026},
  pages   = {133888},
  doi     = {10.1016/j.eswa.2026.133888},
  url     = {https://doi.org/10.1016/j.eswa.2026.133888}
}
```

## Acknowledgements

This implementation builds upon the following projects and research resources:

- [X-Linear Attention Networks for Image Captioning](https://github.com/JDAI-CV/image-captioning)
- [Bottom-Up and Top-Down Attention](https://github.com/peteanderson80/bottom-up-attention)
- [self-critical.pytorch](https://github.com/ruotianluo/self-critical.pytorch)
- [coco-caption](https://github.com/ruotianluo/coco-caption)
- [PyTorch](https://pytorch.org/)

Please also cite the corresponding original works when using their code, features, preprocessing pipelines, or evaluation tools.

## Contact

For questions related to the code or paper, use the repository's [Issues](https://github.com/alamgirustc/MLFF-DA/issues) page or contact:

- Mohammad Alamgir Hossain: `alamgir@mail.ustc.edu.cn`
- Prof. ZhongFu Ye: `yezf@ustc.edu.cn`
