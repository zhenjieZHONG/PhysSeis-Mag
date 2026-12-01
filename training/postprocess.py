import argparse
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import torch

from config import Config
from utils import logger


__all__ = ["process_outputs", "ResultSaver"]


def _detect_peaks(
    x: np.ndarray,
    mph: float = None,
    mpd: int = 1,
    threshold: float = 0,
    edge: str = "rising",
    kpsh: bool = False,
    valley: bool = False,
    topk: int = None,
) -> np.ndarray:
    """
    Detect peaks in a 1D array based on amplitude and minimum peak distance.

    Adapted from: https://github.com/demotu/BMC/blob/master/functions/detect_peaks.py
    """
    x = np.atleast_1d(x).astype("float32")
    if x.size < 3:
        return np.array([], dtype=int)
    if valley:
        x = -x
        if mph is not None:
            mph = -mph

    dx = x[1:] - x[:-1]
    indnan = np.where(np.isnan(x))[0]
    if indnan.size:
        x[indnan] = np.inf
        dx[np.where(np.isnan(dx))[0]] = np.inf

    ine, ire, ife = np.array([[], [], []], dtype=int)
    if not edge:
        ine = np.where((np.hstack((dx, 0)) < 0) & (np.hstack((0, dx)) > 0))[0]
    else:
        if edge.lower() in ["rising", "both"]:
            ire = np.where((np.hstack((dx, 0)) <= 0) & (np.hstack((0, dx)) > 0))[0]
        if edge.lower() in ["falling", "both"]:
            ife = np.where((np.hstack((dx, 0)) < 0) & (np.hstack((0, dx)) >= 0))[0]
    ind = np.unique(np.hstack((ine, ire, ife)))

    if ind.size and indnan.size:
        ind = ind[
            np.isin(
                ind, np.unique(np.hstack((indnan, indnan - 1, indnan + 1))), invert=True
            )
        ]

    if ind.size and ind[0] == 0:
        ind = ind[1:]
    if ind.size and ind[-1] == x.size - 1:
        ind = ind[:-1]
    if ind.size and mph is not None:
        ind = ind[x[ind] >= mph]
    if ind.size and threshold > 0:
        dx = np.min(np.vstack([x[ind] - x[ind - 1], x[ind] - x[ind + 1]]), axis=0)
        ind = np.delete(ind, np.where(dx < threshold)[0])

    if ind.size and mpd > 1:
        ind = ind[np.argsort(x[ind])][::-1]
        if topk is not None:
            ind = ind[:topk]
        idel = np.zeros(ind.size, dtype=bool)
        for i in range(ind.size):
            if not idel[i]:
                idel = idel | (ind >= ind[i] - mpd) & (ind <= ind[i] + mpd) & (
                    x[ind[i]] > x[ind] if kpsh else True
                )
                idel[i] = False
        ind = np.sort(ind[~idel])

    return ind


def _detect_event(
    outputs: torch.Tensor, prob_threshold: float, topk: int
) -> torch.Tensor:
    """Detect event onset/end index pairs for a batch of detection probability curves."""
    try:
        from obspy.signal.trigger import trigger_onset
    except ImportError as err:
        raise ImportError(
            "Event detection post-processing requires `obspy`. "
            "Install it via `pip install obspy`."
        ) from err

    detections = []
    for output in outputs.detach().cpu().numpy():
        detection_indice_pairs = trigger_onset(output, prob_threshold, prob_threshold)

        if isinstance(detection_indice_pairs, np.ndarray):
            detection_indice_pairs = detection_indice_pairs.tolist()

        detection_indice_pairs.sort(key=lambda v: v[1] - v[0], reverse=True)
        detection_indice_pairs = detection_indice_pairs[:topk]

        if len(detection_indice_pairs) < topk:
            detection_indice_pairs = detection_indice_pairs + [[1, 0]] * (
                topk - len(detection_indice_pairs)
            )

        detections.append(detection_indice_pairs)

    return torch.tensor(
        np.array(detections, dtype=np.int64).reshape(len(detections), -1),
        dtype=torch.long,
        device=outputs.device,
    )


def _pick_phase(
    outputs: torch.Tensor,
    prob_threshold: float,
    min_peak_dist: int,
    topk: int,
    padding_value: int,
) -> torch.Tensor:
    """Pick top-k phase arrivals from a batch of probability curves."""
    phases = []
    for output in outputs.detach().cpu().numpy():
        samps = _detect_peaks(output, mph=prob_threshold, mpd=min_peak_dist, topk=topk)
        p_arr = np.ones(topk, dtype=np.int64) * padding_value
        p_arr[: samps.shape[0]] = samps
        phases.append(p_arr)

    return torch.tensor(
        np.array(phases, dtype=np.int64),
        dtype=torch.long,
        device=outputs.device,
    )


def process_outputs(
    args: argparse.Namespace,
    outputs: Union[Tuple[torch.Tensor], torch.Tensor],
    label_names: List[str],
    sampling_rate: int,
) -> Dict[str, torch.Tensor]:
    """Convert raw model outputs into task-keyed prediction tensors."""
    outputs_list = outputs if isinstance(outputs, (tuple, list)) else [outputs]
    results = {}

    for out_tensor, label_group in zip(outputs_list, label_names):
        if isinstance(label_group, (tuple, list)):
            for i, name in enumerate(label_group):
                if name in ["ppk", "spk"]:
                    results[name] = _pick_phase(
                        outputs=out_tensor[:, i],
                        prob_threshold=(
                            args.ppk_threshold if name == "ppk" else args.spk_threshold
                        ),
                        min_peak_dist=int(args.min_peak_dist * sampling_rate),
                        topk=args.max_detect_event_num,
                        padding_value=int(-1e7),
                    )
                elif name == "det":
                    results[name] = _detect_event(
                        outputs=out_tensor[:, i],
                        prob_threshold=args.det_threshold,
                        topk=args.max_detect_event_num,
                    )
                else:
                    tmp = out_tensor[:, i]
                    if tmp.dim() < 2:
                        tmp = tmp.unsqueeze(-1)
                    results[name] = tmp
        else:
            results[label_group] = out_tensor

    return results


class ResultSaver:
    """Accumulates metadata, targets, and predictions during evaluation and exports CSV."""

    def __init__(self, item_names: list):
        self._item_names = item_names
        self._results_dict = defaultdict(list)

    def _convert_type(self, v: Union[list, torch.Tensor]) -> list:
        if isinstance(v, torch.Tensor):
            v = v.tolist()

        if isinstance(v, list):
            for i in range(len(v)):
                if isinstance(v[i], list):
                    if len(v[i]) == 0:
                        v[i] = ""
                    elif len(v[i]) == 1:
                        v[i] = v[i][0]
                    else:
                        v[i] = ",".join(str(x) for x in v[i])
        else:
            raise TypeError(f"Unsupported data type: {type(v)}")
        return v

    def _process_item(
        self, k: str, v: Union[list, torch.Tensor], prefix: str = ""
    ) -> Tuple[str, list]:
        if Config.get_type(k) == "onehot":
            v = torch.argmax(v, dim=-1)

        if k in ["ppk", "spk"]:
            v = v.tolist()
            for i in range(len(v)):
                v[i] = [x for x in v[i] if x > 0]

        return f"{prefix}{k}", v

    def append(self, batch_meta_data: dict, targets: dict, results: dict) -> None:
        """Append one batch of metadata, ground-truth targets, and model predictions."""
        assert isinstance(batch_meta_data, dict), f"Expected dict, got {type(batch_meta_data)}"

        unknown_names = (set(results) | set(targets)) - set(self._item_names)
        not_found_names = set(self._item_names) - (set(results) | set(targets))

        if len(unknown_names) and not hasattr(self, "unknown_warning_flag"):
            logger.warning(
                f"[ResultSaver] Unknown names in outputs: {unknown_names}, "
                f"expected: {self._item_names}"
            )
            self.unknown_warning_flag = True

        if len(not_found_names) > 0:
            msg = (
                f"[ResultSaver] Missing expected items: {not_found_names}, "
                f"expected: {self._item_names}, targets: {list(targets)}, results: {list(results)}"
            )
            logger.warning(msg)
            raise AttributeError(msg)

        for k, v in batch_meta_data.items():
            self._results_dict[k].extend(self._convert_type(v))

        for k in self._item_names:
            pred_k, pred_v = self._process_item(k, results[k], prefix="pred_")
            self._results_dict[pred_k].extend(self._convert_type(pred_v))

            tgt_k, tgt_v = self._process_item(k, targets[k], prefix="tgt_")
            self._results_dict[tgt_k].extend(self._convert_type(tgt_v))

    def save_as_csv(self, path: str) -> None:
        df = pd.DataFrame(self._results_dict)
        sdir = os.path.dirname(path)
        if sdir:
            os.makedirs(sdir, exist_ok=True)
        df.to_csv(path, index=False)