\# PhysSeis-Mag



Official PyTorch implementation of \*\*PhysSeis-Mag\*\* for real-time single-station earthquake magnitude estimation from early strong-motion waveforms.



\## Requirements



Tested with Python 3.10+ and PyTorch 2.0+ (including PyTorch 2.6+).



Install PyTorch matching your CUDA environment from \[pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining packages:



```bash

pip install numpy pandas h5py tensorboard

```



\## Data Format



Place the pre-partitioned, event-disjoint HDF5 files (`nied\_train.h5`, `nied\_val.h5`, `nied\_test.h5`, or `pnw\_\*.h5`) in a single data directory. Each file contains:



\- `x`: `(N, 3, 3000)` `float32` — 100 Hz acceleration waveforms in $\\text{cm/s}^2$, channel order `(N, E, Z)` (automatically reordered to `(Z, N, E)` during preprocessing), 30 s mother window with P-wave arrival at 3.0 s (index `300`).

\- `y\_mag`: `(N,)` `float64` — catalog earthquake magnitude.

\- Optional metadata keys: `y\_pga`, `epi\_dist`, `hypo\_dist`, `station\_code`, `origin\_time`.



\## Usage



\### Evaluation (Final Model)



```bash

python main.py \\

&#x20; --mode test \\

&#x20; --model-name seist\_s\_mfc\_care\_ft\_emg \\

&#x20; --dataset-name nied \\

&#x20; --data ./data/nied \\

&#x20; --checkpoint ./checkpoints/physseis\_mag\_nied.pth \\

&#x20; --in-samples 1000 \\

&#x20; --p-position-ratio 0.0 \\

&#x20; --norm-mode "" \\

&#x20; --batch-size 128 \\

&#x20; --save-test-results True

```



\### Training from Scratch



Stage 1 (1D-MFC backbone):



```bash

python main.py \\

&#x20; --mode train\_test \\

&#x20; --model-name seist\_s\_mfc\_emg \\

&#x20; --dataset-name nied \\

&#x20; --data ./data/nied \\

&#x20; --in-samples 1000 \\

&#x20; --p-position-ratio 0.0 \\

&#x20; --norm-mode "" \\

&#x20; --augmentation False \\

&#x20; --batch-size 128 \\

&#x20; --epochs 80 \\

&#x20; --seed 42

```



Stage 2 (CARE calibration head, using the Stage-1 checkpoint):



```bash

python main.py \\

&#x20; --mode train\_test \\

&#x20; --model-name seist\_s\_mfc\_care\_ft\_emg \\

&#x20; --dataset-name nied \\

&#x20; --data ./data/nied \\

&#x20; --in-samples 1000 \\

&#x20; --p-position-ratio 0.0 \\

&#x20; --norm-mode "" \\

&#x20; --augmentation False \\

&#x20; --batch-size 128 \\

&#x20; --epochs 40 \\

&#x20; --seed 42

```



For Cascadia (PNW) evaluation or transfer, replace `--dataset-name nied --data ./data/nied` with `--dataset-name pnw --data ./data/pnw`.



\## Acknowledgements



\- Built upon the \[SeisT](https://github.com/senli1073/SeisT) framework.

\- Strong-motion data from \[NIED (K-NET / KiK-net)](https://www.kyoshin.bosai.go.jp/) and the \[PNW AI-ready Dataset](https://doi.org/10.26443/seismica.v2i1.368).



\## License



MIT License

