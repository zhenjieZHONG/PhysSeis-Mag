import sys
from typing import Callable


__all__ = [
    "get_dataset_list",
    "register_dataset",
    "build_dataset",
]


_name_to_creators = {}


def get_dataset_list():
    return list(_name_to_creators)


def register_dataset(func: Callable) -> Callable:
    """Register a dataset constructor by function name."""
    dataset_name = func.__name__

    if dataset_name in _name_to_creators:
        raise ValueError(f"Dataset '{dataset_name}' is already registered.")

    dataset_module = sys.modules[func.__module__]

    if hasattr(dataset_module, "__all__") and dataset_name not in dataset_module.__all__:
        dataset_module.__all__.append(dataset_name)

    _name_to_creators[dataset_name] = func
    return func


def build_dataset(dataset_name: str, **kwargs):
    """Instantiate a registered dataset by name."""
    if dataset_name not in _name_to_creators:
        avl_datasets = get_dataset_list()
        raise ValueError(
            f"Dataset '{dataset_name}' does not exist.\nAvailable: {avl_datasets}"
        )

    dataset_creator = _name_to_creators[dataset_name]
    return dataset_creator(**kwargs)