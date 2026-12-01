import re
from collections import defaultdict
from functools import partial
from typing import Any

from models import (
    BCELoss,
    CELoss,
    HuberLoss,
    get_model_list,
)
from models.morse import SeisTMORSELoss


class Config:
    """Global model, loss, I/O item, and metric configuration registry."""

    _model_conf_keys = (
        "loss",
        "labels",
        "eval",
        "outputs_transform_for_loss",
        "outputs_transform_for_results",
    )

    models = {
        # --------------------------------------------------------- SeisT (Detection, Picking)
        "seist_.*?_dpk.*": {
            "loss": partial(BCELoss, weight=[[0.5], [1], [1]]),
            "inputs": [["z", "n", "e"]],
            "labels": [["det", "ppk", "spk"]],
            "eval": ["det", "ppk", "spk"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": None,
        },
        # --------------------------------------------------------- SeisT (P-motion-polarity)
        "seist_.*?_pmp": {
            "loss": partial(CELoss, weight=[1, 1]),
            "inputs": [["z", "n", "e"]],
            "labels": ["pmp"],
            "eval": ["pmp"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": None,
        },
        # --------------------------------------------------------- SeisT + MORSE (Ablation)
        "seist_.*?_morse.*": {
            "loss": SeisTMORSELoss,
            "inputs": [["z", "n", "e"]],
            "labels": ["emg"],
            "eval": ["emg"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": lambda x: (
                x["mag"] if isinstance(x, dict) else x[:, 0:1]
            ),
        },
        # --------------------------------------------------------- PhysSeis-Mag & SeisT (Magnitude)
        "seist_.*?_emg": {
            "loss": HuberLoss,
            "inputs": [["z", "n", "e"]],
            "labels": ["emg"],
            "eval": ["emg"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": None,
        },
        # --------------------------------------------------------- SeisT (Azimuth)
        "seist_.*?_baz": {
            "loss": HuberLoss,
            "inputs": [["z", "n", "e"]],
            "labels": ["baz"],
            "eval": ["baz"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": None,
        },
        # --------------------------------------------------------- SeisT (Distance)
        "seist_.*?_dis": {
            "loss": HuberLoss,
            "inputs": [["z", "n", "e"]],
            "labels": ["dis"],
            "eval": ["dis"],
            "targets_transform_for_loss": None,
            "outputs_transform_for_loss": None,
            "outputs_transform_for_results": None,
        },
    }

    _avl_metrics = (
        "precision",
        "recall",
        "f1",
        "mean",
        "rmse",
        "mae",
        "mape",
        "r2",
    )

    _avl_io_item_types = ("soft", "value", "onehot")

    _avl_io_items = {
        "z": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "n": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "e": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "dz": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "dn": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "de": {"type": "soft", "metrics": ["mean", "rmse", "mae"]},
        "non": {"type": "soft", "metrics": []},
        "det": {"type": "soft", "metrics": ["precision", "recall", "f1"]},
        "ppk": {
            "type": "soft",
            "metrics": ["precision", "recall", "f1", "mean", "rmse", "mae", "mape"],
        },
        "spk": {
            "type": "soft",
            "metrics": ["precision", "recall", "f1", "mean", "rmse", "mae", "mape"],
        },
        "ppk+": {"type": "soft", "metrics": []},
        "spk+": {"type": "soft", "metrics": []},
        "det+": {"type": "soft", "metrics": []},
        "ppks": {"type": "value", "metrics": ["mean", "rmse", "mae", "mape", "r2"]},
        "spks": {"type": "value", "metrics": ["mean", "rmse", "mae", "mape", "r2"]},
        "emg": {"type": "value", "metrics": ["mean", "rmse", "mae", "r2"]},
        "smg": {"type": "value", "metrics": ["mean", "rmse", "mae", "r2"]},
        "baz": {"type": "value", "metrics": ["mean", "rmse", "mae", "r2"]},
        "dis": {"type": "value", "metrics": ["mean", "rmse", "mae", "r2"]},
        "pmp": {
            "type": "onehot",
            "metrics": ["precision", "recall", "f1"],
            "num_classes": 2,
        },
        "clr": {
            "type": "onehot",
            "metrics": ["precision", "recall", "f1"],
            "num_classes": 2,
        },
    }

    @classmethod
    def check_and_init(cls):
        cls._type_to_ioitems = defaultdict(list)

        for k, v in cls._avl_io_items.items():
            cls._type_to_ioitems[v["type"]].append(k)

        # Verify all model configurations match at least one registered model
        useless_model_conf = list(cls.models)
        registered_models = get_model_list()
        for reg_model_name in registered_models:
            for re_name in cls.models:
                if re.findall(re_name, reg_model_name):
                    if re_name in useless_model_conf:
                        useless_model_conf.remove(re_name)

        if len(useless_model_conf) > 0:
            print(f"Useless configurations: {useless_model_conf}")

        # Validate model configuration fields
        for name, conf in cls.models.items():
            missing_keys = set(cls._model_conf_keys) - set(conf)
            if len(missing_keys) > 0:
                raise ValueError(f"Model '{name}' missing keys: {missing_keys}")

            expanded_labels = sum(
                [g if isinstance(g, (tuple, list)) else [g] for g in conf["labels"]], []
            )
            unknown_labels = set(expanded_labels) - set(cls._avl_io_items)
            if len(unknown_labels) > 0:
                raise NotImplementedError(
                    f"Model '{name}' unknown labels: {unknown_labels}"
                )

            expanded_inputs = sum(
                [g if isinstance(g, (tuple, list)) else [g] for g in conf["inputs"]], []
            )
            unknown_inputs = set(expanded_inputs) - set(cls._avl_io_items)
            if len(unknown_inputs) > 0:
                raise NotImplementedError(
                    f"Model '{name}' unknown inputs: {unknown_inputs}"
                )

            unknown_tasks = set(conf["eval"]) - set(cls._avl_io_items)
            if len(unknown_tasks) > 0:
                raise NotImplementedError(
                    f"Model '{name}' unknown tasks: {unknown_tasks}"
                )

        # Validate I/O item definitions
        for k, v in cls._avl_io_items.items():
            if v["type"] not in cls._avl_io_item_types:
                raise NotImplementedError(f"Unknown item type: {v['type']}, item: {k}")

            unknown_metrics = set(v["metrics"]) - set(cls._avl_metrics)
            if len(unknown_metrics) > 0:
                raise NotImplementedError(
                    f"Unknown metrics: {unknown_metrics}, item: {k}"
                )

    @classmethod
    def get_io_items(cls, type: str = None) -> list:
        if type is None:
            return list(cls._avl_io_items)
        return cls._type_to_ioitems[type]

    @classmethod
    def get_type(cls, name: str) -> str:
        return cls._avl_io_items[name]["type"]

    @classmethod
    def get_num_classes(cls, name: str) -> int:
        if name not in cls._avl_io_items:
            raise ValueError(f"Name '{name}' does not exist.")

        item_type = cls._avl_io_items[name]["type"]
        if item_type != "onehot":
            raise ValueError(f"Type of item '{name}' is '{item_type}', expected 'onehot'.")

        return cls._avl_io_items[name]["num_classes"]

    @classmethod
    def get_model_config(cls, model_name: str) -> dict:
        """Return configuration dict for a registered model."""
        registered_models = get_model_list()

        if model_name not in registered_models:
            raise NotImplementedError(
                f"Unknown model: '{model_name}', registered: {registered_models}"
            )

        tgt_model_conf_keys = [
            re_name for re_name in cls.models if re.findall(re_name, model_name)
        ]
        if len(tgt_model_conf_keys) < 1:
            raise KeyError(f"Missing configuration for model '{model_name}'.")
        if len(tgt_model_conf_keys) > 1:
            raise ValueError(
                f"Model '{model_name}' matches multiple configurations: {tgt_model_conf_keys}"
            )

        return cls.models[tgt_model_conf_keys[0]]

    @classmethod
    def get_model_config_(cls, model_name: str, *attrs) -> Any:
        """Return one or more specific configuration attributes for a model."""
        model_conf = cls.get_model_config(model_name=model_name)
        attrs_conf = []
        for attr_name in attrs:
            if attr_name not in model_conf:
                raise KeyError(
                    f"Unknown attribute '{attr_name}', supported: {list(model_conf)}"
                )
            attrs_conf.append(model_conf[attr_name])
        return attrs_conf[0] if len(attrs_conf) == 1 else tuple(attrs_conf)

    @classmethod
    def get_num_inchannels(cls, model_name: str) -> int:
        """Return the number of waveform input channels."""
        in_channels = 0
        inps = cls.get_model_config_(model_name, "inputs")
        for inp in inps:
            if isinstance(inp, (list, tuple)):
                if cls._avl_io_items[inp[0]]["type"] == "soft":
                    in_channels = len(inp)
                    break

        if in_channels < 1:
            raise ValueError(
                f"Incorrect input channels for model '{model_name}'. Inputs: {inps}"
            )
        return in_channels

    @classmethod
    def get_metrics(cls, item_name: str) -> list:
        """Return evaluation metric names for an I/O item."""
        if item_name not in cls._avl_io_items:
            raise KeyError(
                f"Unknown item '{item_name}', supported: {list(cls._avl_io_items)}"
            )
        return cls._avl_io_items[item_name]["metrics"]

    @classmethod
    def get_loss(cls, model_name: str):
        """Instantiate the loss module for a given model."""
        loss_cls = cls.get_model_config(model_name)["loss"]
        return loss_cls()


Config.check_and_init()