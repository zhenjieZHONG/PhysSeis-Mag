import os
from typing import Tuple

import h5py
import numpy as np
import pandas as pd

from utils import logger
from ._factory import register_dataset
from .base import DatasetBase


class NIED(DatasetBase):
    """NIED (K-NET / KiK-net) strong-motion dataset for real-time magnitude estimation."""

    _name = "nied"
    _part_range = None
    _channels = ["n", "e", "z"]  # Matches HDF5 channel order ('NS', 'EW', 'UD')
    _sampling_rate = 100

    def __init__(
        self,
        seed: int,
        mode: str,
        data_dir: str,
        shuffle: bool = True,
        data_split: bool = True,
        train_size: float = 0.8,
        val_size: float = 0.1,
        **kwargs,
    ):
        self._h5_file = None  # Lazy HDF5 handle for multiprocessing safety
        super().__init__(
            seed=seed,
            mode=mode,
            data_dir=data_dir,
            shuffle=shuffle,
            data_split=data_split,
            train_size=train_size,
            val_size=val_size,
        )

    @property
    def _h5_path(self) -> str:
        return os.path.join(self._data_dir, f"nied_{self._mode}.h5")

    def _load_meta_data(self, filename=None) -> pd.DataFrame:
        path = self._h5_path
        if not os.path.exists(path):
            raise FileNotFoundError(f"NIED HDF5 file not found: {path}")

        with h5py.File(path, "r") as f:
            n_samples = f["x"].shape[0]
            meta_dict = {
                "h5_idx": np.arange(n_samples, dtype=np.int64),
                "y_mag": f["y_mag"][:].astype(np.float64),
                "y_pga": f["y_pga"][:].astype(np.float64),
                "epi_dist": f["epi_dist"][:].astype(np.float64),
                "hypo_dist": f["hypo_dist"][:].astype(np.float64),
            }
            for str_col in ["station_code", "origin_time"]:
                if str_col in f:
                    raw_arr = f[str_col][:]
                    meta_dict[str_col] = [
                        x.decode("utf-8", errors="ignore")
                        if isinstance(x, (bytes, np.bytes_))
                        else str(x)
                        for x in raw_arr
                    ]

        meta_df = pd.DataFrame(meta_dict)

        # Shuffle training split only; splits are pre-partitioned in an event-disjoint manner
        if self._shuffle and self._mode == "train":
            meta_df = meta_df.sample(frac=1, replace=False, random_state=self._seed)
            meta_df.reset_index(drop=True, inplace=True)

        logger.info(f"Loaded NIED [{self._mode}]: {len(meta_df)} traces from {path}")
        return meta_df

    def _load_event_data(self, idx: int) -> Tuple[dict, dict]:
        if self._h5_file is None:
            self._h5_file = h5py.File(self._h5_path, "r")

        target_event = self._meta_data.iloc[idx]
        h5_idx = int(target_event["h5_idx"])

        data = np.array(self._h5_file["x"][h5_idx], dtype=np.float32)
        data = np.nan_to_num(data)

        evmag = np.clip(float(target_event["y_mag"]), 0.0, 8.0)

        # P-wave arrival is fixed at 3.0 s (sample 300) within the 30 s mother window;
        # spks, pmp, clr, and snr are placeholders for the shared preprocessing interface.
        event = {
            "data": data,
            "ppks": [300],
            "spks": [600],
            "emg": [np.float32(evmag)],
            "pmp": [0],
            "clr": [0],
            "snr": np.array([20.0, 20.0, 20.0], dtype=np.float32),
        }

        return event, target_event.to_dict()


@register_dataset
def nied(**kwargs):
    return NIED(**kwargs)