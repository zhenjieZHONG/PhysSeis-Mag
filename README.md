# PhysSeis-Mag

Official PyTorch implementation of **PhysSeis-Mag** for real-time single-station earthquake magnitude estimation from early strong-motion waveforms.

## Requirements

Tested with Python 3.10+ and PyTorch 2.0+ (including PyTorch 2.6+).

Clone the repository, install PyTorch matching your CUDA environment from [pytorch.org](https://pytorch.org/get-started/locally/), and install the remaining dependencies:

```bash
git clone https://github.com/zhenjieZHONG/PhysSeis-Mag.git
cd PhysSeis-Mag
pip install timm numpy pandas h5py tensorboard
```

## Repository Structure

```text
PhysSeis-Mag/
├── checkpoints/   # Pretrained model weights (NIED)
├── datasets/      # Event-disjoint HDF5 data loaders (nied.py, pnw.py)
├── models/        # SeisT-S backbone, 1D-MFC spectral operator, and CARE head
├── training/      # Training, validation, and evaluation routines
├── utils/         # Logging and helper utilities
├── config.py      # Command-line arguments and default configurations
├── demo.py        # Self-contained inference smoke test (synthetic waveforms)
└── main.py        # Main entry point for training and evaluation
```

## Quick Start (Self-Contained Demo)

Because raw NIED K-NET/KiK-net strong-motion records cannot be redistributed under NIED's data policy, a self-contained smoke-test script (`demo.py`) is provided to verify installation, checkpoint loading, and `1D-MFC + CARE` inference using synthetic three-component accelerograms (in $\text{cm/s}^2$, 100 Hz):

```bash
python demo.py
```

By default, this loads `./checkpoints/physseis_mag_nied.pth` and reports the baseline prediction ($M_{\text{base}}$), bounded CARE residual correction ($\Delta M$), final magnitude estimate ($\hat{M}$), and inference latency.

## Data Preparation and Format

### Preprocessing Summary

Detailed data processing procedures are provided in Section 2 of the accompanying manuscript:

- **Physical units & channel order**: Convert NIED ASCII digital counts (detrended and scaled by station calibration factors) and PNW accelerometer records (from $\mu\text{m/s}^2$, reordered from `(E, N, Z)` to `(N, E, Z)`) to `100 Hz` physical acceleration in $\text{cm/s}^2$. Do not apply per-trace amplitude normalization or random amplitude-scaling augmentation.
- **P-wave alignment & windowing**: Pick NIED P-wave arrivals ($t_P$) via a fourth-order zero-phase Butterworth bandpass filter (`1–20 Hz`), STA/LTA triggering, and AIC refinement (use catalog P-wave picks for PNW). Extract a `30 s` mother window $[t_P - 3.0\text{ s},\, t_P + 27.0\text{ s}]$ (`3,000` samples per channel) and apply zero-baseline calibration over the pre-P background segment ($[t_P - 3.0\text{ s},\, t_P - 0.5\text{ s}]$ for NIED; $[t_P - 3.0\text{ s},\, t_P]$ for PNW). Modeling uses the `10 s` post-P window (`1,000` samples).
- **Event-disjoint splits**: Partition records strictly by earthquake origin time into disjoint training, validation, and test sets so that no event appears across splits.

### HDF5 Format

Place the pre-partitioned, event-disjoint HDF5 files (`nied_train.h5`, `nied_val.h5`, `nied_test.h5`, or `pnw_*.h5`) in a single data directory. Each file contains:

- `x`: `(N, 3, 3000)` `float32` — 100 Hz acceleration waveforms in $\text{cm/s}^2$, channel order `(N, E, Z)` (automatically reordered to `(Z, N, E)` during preprocessing), 30 s mother window with P-wave arrival at 3.0 s (index `300`).
- `y_mag`: `(N,)` `float64` — catalog earthquake magnitude.
- Numeric metadata (`y_pga`, `epi_dist`, `hypo_dist`): `(N,)` `float64` — required by the NIED loader (`datasets/nied.py`), optional for the PNW loader (`datasets/pnw.py`).
- Optional string metadata: `station_code`, `origin_time`.

## Usage

### Evaluation (Final Model)

```bash
python main.py \
  --mode test \
  --model-name seist_s_mfc_care_ft_emg \
  --dataset-name nied \
  --data ./data/nied \
  --checkpoint ./checkpoints/physseis_mag_nied.pth \
  --in-samples 1000 \
  --p-position-ratio 0.0 \
  --norm-mode "" \
  --batch-size 128 \
  --save-test-results True
```

### Training from Scratch

Stage 1 (1D-MFC spectral-augmented backbone):

```bash
python main.py \
  --mode train_test \
  --model-name seist_s_mfc_emg \
  --dataset-name nied \
  --data ./data/nied \
  --in-samples 1000 \
  --p-position-ratio 0.0 \
  --norm-mode "" \
  --augmentation False \
  --batch-size 128 \
  --epochs 80 \
  --patience 20 \
  --base-lr 8e-5 \
  --max-lr 1e-3 \
  --seed 42
```

Stage 2 (frozen-backbone CARE calibration head, loading the best Stage-1 checkpoint via `MFC_CKPT_PATH` or default `./checkpoints/seist_s_mfc_stage1_nied.pth`):

```bash
MFC_CKPT_PATH=/path/to/stage1_best.pth python main.py \
  --mode train_test \
  --model-name seist_s_mfc_care_ft_emg \
  --dataset-name nied \
  --data ./data/nied \
  --in-samples 1000 \
  --p-position-ratio 0.0 \
  --norm-mode "" \
  --augmentation False \
  --batch-size 128 \
  --epochs 25 \
  --patience 10 \
  --base-lr 2e-5 \
  --max-lr 3e-4 \
  --seed 42
```

For Cascadia (PNW) evaluation or training, replace `--dataset-name nied --data ./data/nied` with `--dataset-name pnw --data ./data/pnw`. In cross-tectonic transfer experiments (Section 3.4.1), NIED-pretrained weights are fine-tuned across all layers using a cyclical learning rate from `5e-5` to `3e-4` for up to 60 epochs.

## Citation

If you use this code in your research, please cite:

> Zhong, Z., Deng, Y., & Ge, S. (2026). *Physics-guided amplitude-preserving deep learning for real-time earthquake magnitude estimation*. Manuscript under review.

## Acknowledgements

- Built upon the [SeisT](https://github.com/senli1073/SeisT) framework.
- Strong-motion data from [NIED (K-NET / KiK-net)](https://www.kyoshin.bosai.go.jp/) and the [PNW AI-ready Dataset](https://doi.org/10.26443/seismica.v2i1.368).

## License

MIT License
