import copy
from typing import Optional, Tuple

import pandas as pd


class DatasetBase:
    """Base class for strong-motion seismic datasets."""

    _name: str
    _part_range: Optional[tuple]
    _channels: list
    _sampling_rate: int

    def __init__(
        self,
        seed: int,
        mode: str,
        data_dir: str,
        shuffle: bool = True,
        data_split: bool = True,
        train_size: float = 0.8,
        val_size: float = 0.1,
    ):
        """
        Args:
            seed (int): Random seed for reproducibility.
            mode (str): Dataset split mode ('train', 'val', or 'test').
            data_dir (str): Root directory containing dataset files.
            shuffle (bool): Whether to shuffle metadata rows.
            data_split (bool): Whether to split metadata into train/val/test.
            train_size (float): Fraction of data used for training.
            val_size (float): Fraction of data used for validation.
        """
        self._seed = seed

        assert mode.lower() in ["train", "val", "test"], f"Invalid mode: {mode}"
        self._mode = mode.lower()

        self._data_dir = data_dir
        self._shuffle = shuffle
        self._data_split = data_split

        assert (
            train_size + val_size < 1.0
        ), f"Expected train_size + val_size < 1.0, got {train_size} and {val_size}."
        self._train_size = train_size
        self._val_size = val_size

        self._meta_data = self._load_meta_data()

    def _load_meta_data(self, filename=None) -> pd.DataFrame:
        raise NotImplementedError

    def _load_event_data(self, idx: int) -> Tuple[dict, dict]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"Dataset(name:{self._name}, part_range:{self._part_range}, channels:{self._channels}, "
            f"sampling_rate:{self._sampling_rate}, data_dir:{self._data_dir}, shuffle:{self._shuffle}, "
            f"data_split:{self._data_split}, train_size:{self._train_size}, val_size:{self._val_size})"
        )

    def __len__(self):
        return len(self._meta_data)

    def __getitem__(self, idx: int) -> Tuple[dict, dict]:
        return self._load_event_data(idx=idx)

    @classmethod
    def name(cls):
        return cls._name

    @classmethod
    def sampling_rate(cls):
        return cls._sampling_rate

    @classmethod
    def channels(cls):
        return copy.deepcopy(cls._channels)