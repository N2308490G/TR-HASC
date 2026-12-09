# TR-HASC

Code and frozen checkpoints for **Tempered-Readout History-Anchored Scale Correction for Traffic Forecasting**, by Wenbiao Yang, Ming Xie, Zhiquan Liu, Wenli Shang, and Kewen Xia.

TR-HASC combines a convex history anchor in physical units, a scale-decoupled LogE encoder, and an asymmetric multiplicative decoder. The released model is the `log_enc_asym` variant.

## Pretrained checkpoints

Download the dataset archives from [release v1.0.0](https://github.com/N2308490G/TR-HASC/releases/tag/v1.0.0). The five archives contain the byte-identical, validation-selected `best.pt` and epoch-200 `last.pt` files for 145 frozen runs across PeMSD3, PeMSD4, PeMSD7, PeMSD8, and Seattle-Loop. The runs cover the main models and the manuscript ablations at seeds 20260924–20260928.

- `metadata/checkpoints.json` records the dataset, variant, seed, selected epoch, checkpoint path, and SHA-256 digest.
- `metadata/checkpoint_archives.sha256` records the archive digests.
- `metadata/calibration.json` records TRAIN-split channel and log-scale statistics extracted from the verified validation receipts.

## Quick start

Use Python 3.9–3.11 with PyTorch 2.6. The commands below perform CPU inference using a synthetic history.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
unzip -n TR-HASC-checkpoints-PeMSD3.zip -d checkpoints
python verify_checkpoints.py --dataset PeMSD3
python predict.py --dataset PeMSD3 --seed 20260924 --smoke
```

To forecast from your observations, provide a physical-unit NumPy array of shape `[B, 12, N, C]`. Match each checkpoint's training sensor order and channel order. Channel 0 is the flow or speed target. `--first-index` is the array-relative timestamp of the first observation and is shared by the batch. The model predicts the next 12 five-minute steps at every sensor.

```sh
python predict.py --dataset PeMSD3 --seed 20260924 \
  --input history.npy --first-index 0 --output forecast.npy
```

The resulting array has shape `[B, 12, N]` in the original target units. Extract all five archives into `checkpoints/` and omit `--dataset` in `verify_checkpoints.py` to verify all 290 files.

## Model implementation

`models.py` contains the published model, the matched controls and ablations, and the relative-weighted masked MAE objective. The model builders share the checkpoint tensor names and inference operations used in the manuscript. The release includes the per-channel TRAIN-split normalization values needed to run inference on physical-unit histories.

Dataset sources for the corresponding network definitions and sensor order are the [STJGCN distribution](https://github.com/zhengchuanpan/STJGCN) for PeMSD3/PeMSD8, the [ASTGNN distribution](https://github.com/guoshnBJTU/ASTGNN) for PeMSD4/PeMSD7, and [LibCity](https://github.com/LibCity/Bigscity-LibCity-Datasets) for Seattle-Loop. Download datasets from their original distributions.

The bundled STID layers retain their [upstream Apache 2.0 license and attribution](official_stid/).
