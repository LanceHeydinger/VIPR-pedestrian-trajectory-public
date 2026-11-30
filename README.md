# VIPR: Pedestrian Trajectory Prediction

Code for the VIPR course project report. Two graph attention models (STGAT-lite and STGAT-Pro) predict each pedestrian's next 12 positions from their last 8, and are evaluated on MOT17 (pixels), ETH/UCY (meters), and TBD (meters).

## Demo

`demo/mot17_09_demo.mp4` shows the full pipeline on MOT17-09, a test video not used for training: each tracked person's predicted path for the next 2.4 seconds is drawn on the video.

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.6 (CUDA 12.4), Windows 11.

## Data

The datasets are not included. Download them from their sources and place them as follows:

| Dataset | Source | Folder |
| --- | --- | --- |
| MOT17 | https://motchallenge.net/data/MOT17/ | `MOT17/MOT17/train/...` |
| ETH/UCY (Social GAN format) | `datasets/` folder of https://github.com/abduallahmohamed/Social-STGCNN | `data/ethucy/{eth,hotel,univ,zara1,zara2}/` |
| TBD Set 2 pedestrian labels | Carnegie Mellon University KiltHub repository | any folder, passed with `--data` |

## Reproducing the results

Each command trains every model for 3 seeds (and every ETH/UCY scene), evaluates on the held-out test split, and writes a summary table to `runs/<name>/summary.md`.

```
python run_experiments.py mot17 --data MOT17/MOT17
python run_experiments.py ethucy --data data/ethucy
python run_experiments.py tbd --data <path to Pedestrian_labels> --lite-args "--batch-size 128 --epochs 40 --patience 8" --pro-args "--batch-size 128 --epochs 40 --patience 8"
```

Robustness tests reuse the trained models with extra evaluation options:

```
python run_experiments.py ethucy --data data/ethucy --eval-args "--obs-keep 2" --eval-tag _keep2
python run_experiments.py ethucy --data data/ethucy --eval-args "--eval-noise sigma0=0.15,rho=0.8 --noise-scale 1" --eval-tag _noise1
```

| Report result | Script |
| --- | --- |
| Main results (MOT17, ETH/UCY, TBD) | `run_experiments.py` |
| Social-STGCNN comparison | `evaluate_baselines.py --repo <cloned Social-STGCNN repo>` |
| Short history and noise tests | `run_experiments.py` with `--eval-args` |
| Delay test | `evaluate_streaming.py` |
| Inference time | `benchmark_latency.py` |
| Video demonstration | `predict_paths.py <video> --checkpoint <MOT17 STGAT-Pro checkpoint> --output out.mp4` |