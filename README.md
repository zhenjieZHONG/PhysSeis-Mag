# PhysSeis-Mag

Official PyTorch implementation of **PhysSeis-Mag** for real-time single-station earthquake magnitude estimation from early strong-motion waveforms.

## Requirements

Tested with Python 3.10+ and PyTorch 2.0+ (including PyTorch 2.6+).

Install PyTorch matching your CUDA environment from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining packages:

```bash
pip install numpy pandas h5py tensorboard
```

## Data Format

Place the pre-partitioned, event-disjoint HDF5 files (`nied_train.h5`, `nied_val.h5`, `nied_test.h5`, or `pnw_*.h5`) in a single data directory. Each file contains:

- `x`: `(N, 3, 3000)` `float32` — 100 Hz acceleration waveforms in $\text{cm/s}^2$, channel order `(N, E, Z)` (automatically reordered to `(Z, N, E)` during preprocessing), 30 s mother window with P-wave arrival at 3.0 s (index `300`).
- `y_mag`: `(N,)` `float64` — catalog earthquake magnitude.
- Optional metadata keys: `y_pga`, `epi_dist`, `hypo_dist`, `station_code`, `origin_time`.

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

Stage 1 (1D-MFC backbone):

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
  --seed 42
```

Stage 2 (CARE calibration head, using the Stage-1 checkpoint):

```bash
python main.py \
  --mode train_test \
  --model-name seist_s_mfc_care_ft_emg \
  --dataset-name nied \
  --data ./data/nied \
  --in-samples 1000 \
  --p-position-ratio 0.0 \
  --norm-mode "" \
  --augmentation False \
  --batch-size 128 \
  --epochs 40 \
  --seed 42
```

For Cascadia (PNW) evaluation or transfer, replace `--dataset-name nied --data ./data/nied` with `--dataset-name pnw --data ./data/pnw`.

## Acknowledgements

- Built upon the [SeisT](https://github.com/senli1073/SeisT) framework.
- Strong-motion data from [NIED (K-NET / KiK-net)](https://www.kyoshin.bosai.go.jp/) and the [PNW AI-ready Dataset](https://doi.org/10.26443/seismica.v2i1.368).

## License

MIT License
