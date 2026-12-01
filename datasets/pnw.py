import os

import h5py
import numpy as np
import pandas as pd

from utils import logger
from ._factory import register_dataset
from .nied import NIED


class PNW(NIED):
    """
    Preprocessed Cascadia Pacific Northwest (PNW) strong-motion dataset
    (accelerometer subset converted to cm/s^2, reordered to (N, E, Z), 100 Hz,
    30 s mother windows with P-wave at 3.0 s, and pre-partitioned by origin time).

    Reference:
        Ni et al. (2023), Curated Pacific Northwest AI-ready Seismic Dataset,
        Seismica, 2(1). https://doi.org/10.26443/seismica.v2i1.368
    """

    _name = "pnw"
    _part_range = None
    _channels = ["n", "e", "z"]
    _sampling_rate = 100

    @property
    def _h5_path(self) -> str:
        return os.path.join(self._data_dir, f"pnw_{self._mode}.h5")

    def _load_meta_data(self, filename=None) -> pd.DataFrame:
        path = self._h5_path
        if not os.path.exists(path):
            raise FileNotFoundError(f"PNW HDF5 file not found: {path}")

        with h5py.File(path, "r") as f:
            n_samples = f["x"].shape[0]
            meta_dict = {
                "h5_idx": np.arange(n_samples, dtype=np.int64),
                "y_mag": f["y_mag"][:].astype(np.float64),
            }
            for num_col in ["y_pga", "epi_dist", "hypo_dist"]:
                if num_col in f:
                    meta_dict[num_col] = f[num_col][:].astype(np.float64)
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

        logger.info(f"Loaded PNW [{self._mode}]: {len(meta_df)} traces from {path}")
        return meta_df


@register_dataset
def pnw(**kwargs):
    return PNW(**kwargs)