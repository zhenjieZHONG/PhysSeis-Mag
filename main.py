import argparse
import os

import torch

from config import Config
from training import *
from utils import *


def get_args():
    parser = argparse.ArgumentParser(
        description="PhysSeis-Mag training and evaluation entry point"
    )

    def bool_(x):
        return (
            False
            if str(x).strip().lower() in ("0", "false", "f", "no", "n")
            else bool(x)
        )

    # Mode
    parser.add_argument(
        "--mode",
        type=str,
        default="train_test",
        metavar="MODE",
        help="Execution mode: 'train', 'test', or 'train_test' (default: 'train_test')",
    )

    # Model
    parser.add_argument(
        "--model-name",
        default="seist_s_mfc_emg",
        type=str,
        metavar="MODEL_NAME",
        help=(
            "Model name: 'seist_s_emg', 'seist_s_mfc_emg', 'seist_s_care_emg', "
            "'seist_s_mfc_care_emg', 'seist_s_mfc_care_ft_emg', 'seist_s_morse', "
            "or 'seist_s_mfc_care_morse_ft' (default: 'seist_s_mfc_emg')"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default="",
        type=str,
        metavar="CHECKPOINT",
        help="Path to checkpoint for testing or resuming training (default: '')",
    )
    parser.add_argument(
        "--use-torch-compile",
        type=bool_,
        default=False,
        metavar="USE_TORCH_COMPILE",
        help="If True, wrap model with `torch.compile` before training (default: False)",
    )

    # Random seed
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        metavar="SEED",
        help="Random seed for reproducibility (default: 42)",
    )

    # Logs
    parser.add_argument(
        "--log-base",
        default="./logs",
        type=str,
        metavar="LOG_DIR",
        help="Base directory to save logs and checkpoints (default: './logs')",
    )
    parser.add_argument(
        "--log-step",
        default=4,
        type=int,
        metavar="LOG_STEP",
        help="Print metrics every log_step steps (default: 4)",
    )
    parser.add_argument(
        "--use-tensorboard",
        default=True,
        type=bool_,
        metavar="USE_TENSORBOARD",
        help="Whether to log scalars to TensorBoard (default: True)",
    )

    # Save results
    parser.add_argument(
        "--save-test-results",
        default=True,
        type=bool_,
        metavar="SAVE_TEST_RESULTS",
        help="Whether to save test predictions and results (default: True)",
    )

    # Distributed training
    parser.add_argument(
        "--find-unused-parameters",
        type=bool_,
        default=False,
        metavar="FUP",
        help="Argument for `torch.nn.parallel.DistributedDataParallel` (default: False)",
    )

    # Single GPU / CPU
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        metavar="DEVICE",
        help="Target device; ignored when distributed mode is initialized (default: 'cuda:0')",
    )

    # Dataset
    parser.add_argument(
        "--data",
        default="./data/nied",
        metavar="DATA",
        type=str,
        help="Path to dataset directory (default: './data/nied')",
    )
    parser.add_argument(
        "--dataset-name",
        default="nied",
        type=str,
        metavar="DATASET_NAME",
        help="Dataset name: 'nied' or 'pnw' (default: 'nied')",
    )
    parser.add_argument(
        "--data-split",
        type=bool_,
        default=True,
        metavar="DATA_SPLIT",
        help="Whether to split dataset into train/val/test (default: True)",
    )
    parser.add_argument(
        "--train-size",
        type=float,
        default=0.8,
        metavar="TRAIN_SIZE",
        help="Training split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.1,
        metavar="VAL_SIZE",
        help="Validation split ratio (default: 0.1)",
    )

    # Data loader
    parser.add_argument(
        "--shuffle",
        type=bool_,
        default=True,
        metavar="SHUFFLE",
        help="Whether to shuffle training data (default: True)",
    )
    parser.add_argument(
        "--workers",
        default=4,
        type=int,
        metavar="WORKERS",
        help="Number of data loading workers (default: 4)",
    )
    parser.add_argument(
        "--pin-memory",
        default=True,
        type=bool_,
        metavar="PM",
        help="Pin host memory in DataLoader (default: True)",
    )

    # Data preprocessing (amplitude-preserving defaults for PhysSeis-Mag)
    parser.add_argument(
        "--in-samples",
        default=1000,
        type=int,
        metavar="IN_SAMPLES",
        help="Input waveform length in samples (10 s at 100 Hz -> 1000; default: 1000)",
    )
    parser.add_argument(
        "--label-width",
        type=float,
        default=0.5,
        metavar="LABEL_WIDTH",
        help="Width of soft-label in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--label-shape",
        type=str,
        default="gaussian",
        metavar="LABEL_SHAPE",
        help="Shape of soft-label ('gaussian', 'triangle', 'box', or 'sigmoid'; default: 'gaussian')",
    )
    parser.add_argument(
        "--coda-ratio",
        default=2.0,
        type=float,
        metavar="CODA_RATIO",
        help="Coda ratio (default: 2.0)",
    )
    parser.add_argument(
        "--norm-mode",
        default="",
        type=str,
        metavar="NORM_MODE",
        help="Waveform normalization mode: '' (unnormalized physical cm/s^2), 'max', or 'std' (default: '')",
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=-float("inf"),
        metavar="MIN_SNR",
        help="Minimum SNR threshold (default: -inf)",
    )
    parser.add_argument(
        "--p-position-ratio",
        type=float,
        default=-1,
        metavar="P_POSITION_RATIO",
        help="Relative P-wave position in the window; active when 0 <= ratio <= 1 (default: -1)",
    )

    # Data augmentation (amplitude scaling disabled by default)
    parser.add_argument(
        "--augmentation",
        type=bool_,
        default=False,
        metavar="AUGMENTATION",
        help="Whether to apply waveform data augmentation (default: False)",
    )
    parser.add_argument(
        "--add-event-rate",
        default=0.0,
        type=float,
        metavar="ADD_EV_RATE",
        help="Add-event augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--max-event-num",
        default=1,
        type=int,
        metavar="MAX_EV_NUM",
        help="Maximum number of superimposed events (default: 1)",
    )
    parser.add_argument(
        "--shift-event-rate",
        default=0.0,
        type=float,
        metavar="SHIFT_EV_RATE",
        help="Shift-event augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--add-noise-rate",
        default=0.0,
        type=float,
        metavar="ADD_NOISE_RATE",
        help="Add-noise augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--add-gap-rate",
        default=0.0,
        type=float,
        metavar="ADD_GAP_RATE",
        help="Add-gap augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--min-event-gap",
        default=0.5,
        type=float,
        metavar="MIN_EV_GAP",
        help="Minimum event gap in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--drop-channel-rate",
        default=0.0,
        type=float,
        metavar="DROP_CH_RATE",
        help="Drop-channel augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--scale-amplitude-rate",
        default=0.0,
        type=float,
        metavar="SCALE_AMP_RATE",
        help="Amplitude-scaling probability; kept 0.0 to preserve physical scale (default: 0.0)",
    )
    parser.add_argument(
        "--pre-emphasis-rate",
        default=0.0,
        type=float,
        metavar="PRE_EMPH_RATE",
        help="Pre-emphasis augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--pre-emphasis-ratio",
        default=0.97,
        type=float,
        metavar="PRE_EMPH_RATIO",
        help="Pre-emphasis coefficient (default: 0.97)",
    )
    parser.add_argument(
        "--generate-noise-rate",
        default=0.0,
        type=float,
        metavar="GEN_NOISE_RATE",
        help="Synthetic-noise augmentation probability (default: 0.0)",
    )
    parser.add_argument(
        "--mask-percent",
        default=0,
        type=int,
        metavar="MASK_PERCENT",
        help="Percentage of masked waveform duration in 0.5 s blocks (0-100; default: 0)",
    )
    parser.add_argument(
        "--noise-percent",
        default=0,
        type=int,
        metavar="NOISE_PERCENT",
        help="Percentage of noisy waveform duration in 0.5 s blocks (0-100; default: 0)",
    )

    # Training
    parser.add_argument(
        "--epochs",
        default=80,
        type=int,
        metavar="EPOCHS",
        help="Number of training epochs (default: 80)",
    )
    parser.add_argument(
        "--patience",
        default=20,
        type=int,
        metavar="PATIENCE",
        help="Early-stopping patience in epochs (default: 20)",
    )
    parser.add_argument(
        "--steps",
        default=0,
        type=int,
        metavar="STEPS",
        help="Total training steps; if > 0, overrides epochs (default: 0)",
    )
    parser.add_argument(
        "--start-epoch",
        default=0,
        type=int,
        metavar="START_EPOCH",
        help="Starting epoch index when resuming (default: 0)",
    )
    parser.add_argument(
        "--batch-size",
        default=128,
        type=int,
        metavar="BATCH_SIZE",
        help="Per-worker batch size (default: 128)",
    )
    parser.add_argument(
        "--optim",
        default="Adam",
        type=str,
        metavar="OPTIM",
        help="Optimizer name (default: 'Adam')",
    )
    parser.add_argument(
        "--momentum",
        default=0.9,
        type=float,
        metavar="MOMENTUM",
        help="SGD momentum (default: 0.9)",
    )
    parser.add_argument(
        "--weight_decay",
        default=0.0,
        type=float,
        metavar="WEIGHT_DECAY",
        help="Optimizer weight decay (default: 0.0)",
    )
    parser.add_argument(
        "--use-lr-scheduler",
        default=True,
        type=bool_,
        metavar="USE_LR_SCHEDULER",
        help="Whether to use cyclical learning-rate scheduler (default: True)",
    )
    parser.add_argument(
        "--lr-scheduler-mode",
        default="exp_range",
        metavar="LR_SCHEDULER_MODE",
        type=str,
        help="Cyclical LR mode: 'triangular', 'triangular2', or 'exp_range' (default: 'exp_range')",
    )
    parser.add_argument(
        "--base-lr",
        default=8e-5,
        type=float,
        metavar="BASE_LR",
        help="Minimum learning rate (default: 8e-5)",
    )
    parser.add_argument(
        "--max-lr",
        default=1e-3,
        type=float,
        metavar="MAX_LR",
        help="Maximum learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--warmup-steps",
        default=2000,
        type=float,
        metavar="WARMUP_STEPS",
        help="Iterations in the increasing half of a cycle (or ratio if in (0, 1); default: 2000)",
    )
    parser.add_argument(
        "--down-steps",
        default=3000,
        type=float,
        metavar="DOWN_STEPS",
        help="Iterations in the decreasing half of a cycle (or ratio if in (0, 1); default: 3000)",
    )

    # Validation / Testing
    parser.add_argument(
        "--time-threshold",
        default=0.1,
        type=float,
        metavar="TIME_THRESHOLD",
        help="Phase-picking residual threshold in seconds (default: 0.1)",
    )
    parser.add_argument(
        "--min-peak-dist",
        default=1.0,
        type=float,
        metavar="MIN_PEAK_DIST",
        help="Minimum peak separation in seconds (default: 1.0)",
    )
    parser.add_argument(
        "--ppk-threshold",
        default=0.3,
        type=float,
        metavar="PPK_THRESHOLD",
        help="P-wave picking probability threshold (default: 0.3)",
    )
    parser.add_argument(
        "--spk-threshold",
        default=0.3,
        type=float,
        metavar="SPK_THRESHOLD",
        help="S-wave picking probability threshold (default: 0.3)",
    )
    parser.add_argument(
        "--det-threshold",
        default=0.5,
        type=float,
        metavar="DET_THRESHOLD",
        help="Detection probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--max-detect-event-num",
        default=1,
        type=int,
        metavar="MAX_DETECT_EV_NUM",
        help="Maximum number of detected events (default: 1)",
    )

    args = parser.parse_args()

    if not 0 <= args.p_position_ratio <= 1:
        args.p_position_ratio = -1
    else:
        print(f"P position ratio: {args.p_position_ratio}")

    args.log_base = os.path.abspath(args.log_base)
    args.data = os.path.abspath(args.data)

    if args.checkpoint:
        args.checkpoint = os.path.abspath(args.checkpoint)

    return args


def main_worker(args, device):
    if (
        args.checkpoint
        and "checkpoints" in args.checkpoint
        and args.checkpoint.startswith(args.log_base)
    ):
        log_dir = args.checkpoint.split("checkpoints")[0]
    else:
        log_dir = os.path.join(
            args.log_base, f"{get_time_str()}_{args.model_name}_{args.dataset_name}"
        )

    logger.set_logdir(log_dir)
    logger.set_logger("global")

    if is_main_process():
        logger.info(f"device: {device}")
        logger.info(f"pid: {os.getpid()}")
        logger.info(f"\n{strfargs(args, Config)}")

    mode = args.mode.split("_")
    if "train" in mode:
        setup_seed(args.seed)
        ckpt_path = train_worker(args, device)
        args.checkpoint = ckpt_path

    if "test" in mode:
        setup_seed(args.seed)
        test_worker(args, device)

    if not (set(("train", "test")) & set(mode)):
        raise ValueError(
            f"`mode` must be 'train', 'test', or 'train_test', got '{args.mode}'"
        )


if __name__ == "__main__":
    args = get_args()
    args.distributed = init_distributed_mode()

    if args.distributed:
        args.device = f"cuda:{get_local_rank()}"
    elif args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is not available; falling back to CPU instead of '{args.device}'.")
        args.device = "cpu"

    device = torch.device(args.device)

    if args.use_torch_compile and device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    main_worker(args, device)