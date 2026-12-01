import datetime
import os
import random
import re
import warnings
from typing import Any, List

import numpy as np
import torch
import torch.distributed as dist


def setup_seed(seed: int) -> None:
    """Set random seeds across PyTorch, NumPy, and Python standard library."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_time_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def strftimedelta(td: datetime.timedelta) -> str:
    """Format a timedelta as '{hours}h {minutes}min {seconds}s'."""
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours}h {minutes}min {seconds}s"


def get_safe_path(path: str, tag: str = "new") -> str:
    """Return a non-existing file path by appending a suffix if needed."""
    if is_main_process():
        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    if os.path.exists(path):
        suffix = "_" + str(tag).replace(" ", "_")
        next_path = suffix.join(os.path.splitext(path))
        return get_safe_path(next_path, tag)
    return path


def _setup_for_distributed(is_master: bool) -> None:
    """Suppress non-master stdout prints during distributed training."""
    import builtins as __builtin__

    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_avail_and_initialized() -> bool:
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size() -> int:
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def get_local_rank() -> int:
    if not is_dist_avail_and_initialized():
        return 0
    return int(os.environ["LOCAL_RANK"])


def is_main_process() -> bool:
    return get_rank() == 0


def reduce_tensor(
    t: torch.Tensor, op: str = "SUM", barrier: bool = False
) -> torch.Tensor:
    """All-reduce a tensor across distributed ranks."""
    assert op in ["SUM", "AVG", "PRODUCT", "MIN", "MAX", "PREMUL_SUM"]
    reduced = t.clone().detach()
    reduce_op = getattr(dist.ReduceOp, op)
    dist.all_reduce(reduced, op=reduce_op)
    if barrier:
        dist.barrier()
    return reduced


def gather_tensors_to_list(
    t: torch.Tensor, barrier: bool = False
) -> List[torch.Tensor]:
    """Gather equal-shaped tensors from all ranks into a list."""
    local_tensor = t.clone().detach()
    gathered = [torch.zeros_like(local_tensor) for _ in range(get_world_size())]
    dist.all_gather(gathered, local_tensor)
    if barrier:
        dist.barrier()
    return gathered


def broadcast_object(obj: Any, src: int = 0, device: torch.device = None) -> Any:
    """Broadcast a Python object from `src` rank to all ranks."""
    payload = [obj]
    dist.broadcast_object_list(payload, src=src, device=device)
    return payload.pop()


def init_distributed_mode() -> bool:
    """Initialize NCCL distributed training when environment variables are set."""
    required_vars = {"WORLD_SIZE", "RANK", "LOCAL_RANK"}
    if not required_vars.issubset(os.environ):
        return False

    if torch.cuda.is_available():
        local_rank = int(os.environ["LOCAL_RANK"])
        device_idx = local_rank if local_rank < torch.cuda.device_count() else 0
        gpu_name = torch.cuda.get_device_name(device_idx)
        if re.search(r"GEFORCE RTX", gpu_name, re.I):
            version_match = re.findall(r"\d+", gpu_name)
            if version_match and int(version_match[0]) > 4000:
                os.environ.setdefault("NCCL_P2P_DISABLE", "1")
                os.environ.setdefault("NCCL_IB_DISABLE", "1")
                warnings.warn(
                    f"GPU ({gpu_name}) detected; NCCL_P2P_DISABLE and NCCL_IB_DISABLE set."
                )

    dist.init_process_group(backend="nccl", init_method="env://")
    dist.barrier()
    _setup_for_distributed(is_main_process())
    return True


def strfargs(args, configs) -> str:
    """Format CLI arguments and Config attributes into a readable log string."""
    lines = ["\nArguments:"]
    for k, v in args.__dict__.items():
        lines.append(f"{k}: {v}")

    lines.append("\nConfigs:")
    for k, v in configs.__dict__.items():
        if not (
            (k.startswith("__") and k.endswith("__"))
            or callable(v)
            or isinstance(v, (classmethod, staticmethod))
        ):
            lines.append(f"{k}: {v}")
    return "\n".join(lines)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters())


def cal_snr(
    data: np.ndarray, pat: int, window: int = 500, method: str = "power"
) -> float:
    """Estimate signal-to-noise ratio (dB) around phase arrival index `pat`."""
    pat = int(pat)
    assert window < data.shape[-1] / 2, f"window = {window}, data.shape = {data.shape}"
    assert 0 < pat < data.shape[-1], f"pat = {pat}"

    if (pat + window) <= data.shape[-1]:
        win = window if pat >= window else pat
        nw = data[:, pat - win : pat]
        sw = data[:, pat : pat + win]
    else:
        win = data.shape[-1] - pat
        nw = data[:, pat - win : pat]
        sw = data[:, pat : pat + win]

    if method == "power":
        snr = np.mean(sw**2) / (np.mean(nw**2) + 1e-6)
    elif method == "std":
        snr = np.std(sw) / (np.std(nw) + 1e-6)
    else:
        raise ValueError(f"Unknown SNR method: '{method}'")

    return round(float(10 * np.log10(snr)), 2)