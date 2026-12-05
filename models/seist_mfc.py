import math
import os
import types
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from ._factory import register_model
from .seist import SeismogramTransformer, HeadRegression, ScaledActivation
from .seist_care import CAREHeadRegression


class MeshFreeConv1d(nn.Module):
    """
    1D Mesh-Free Convolution (1D-MFC) for continuous spectral attenuation and phase transport.
    G_c(u) = exp(-alpha_c * u^2) * (gamma0_c + i * gamma1_c * u) * exp(-i * pi * u * delta_c).
    Strictly linearly homogeneous (no normalization, bias=False) to preserve physical amplitude scale.
    """

    def __init__(self, channels: int, max_shift: float = 2.0):
        super().__init__()
        self.channels = channels
        self.max_shift = max_shift

        # Multi-scale log-uniform initialization in [0.05, 4.0] via inverse softplus
        alpha_init = torch.exp(torch.linspace(math.log(0.05), math.log(4.0), channels))
        self.raw_alpha = nn.Parameter(torch.log(torch.expm1(alpha_init)))
        self.gamma0 = nn.Parameter(torch.ones(channels))
        self.gamma1 = nn.Parameter(torch.zeros(channels))
        self.raw_delta = nn.Parameter(torch.zeros(channels))

        # Bias-free pointwise channel mixing to preserve exact positive linear homogeneity
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        nn.init.trunc_normal_(self.pw_conv.weight, std=0.02)

        # Zero-initialized per-channel residual gate for identity initialization
        self.res_scale = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        L = x.size(-1)
        n_fft = 2 * L

        x_f = x.float()
        x_fft = torch.fft.rfft(x_f, n=n_fft, dim=-1)

        u = torch.linspace(
            0.0, 1.0, n_fft // 2 + 1, device=x.device, dtype=torch.float32
        ).view(1, 1, -1)

        alpha = F.softplus(self.raw_alpha).view(1, -1, 1)
        gamma0 = self.gamma0.view(1, -1, 1)
        gamma1 = self.gamma1.view(1, -1, 1)
        delta = (self.max_shift * torch.tanh(self.raw_delta)).view(1, -1, 1)

        atten = torch.exp(-alpha * (u ** 2))
        theta = -math.pi * u * delta
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        real_k = atten * (gamma0 * cos_t - gamma1 * u * sin_t)
        imag_k = atten * (gamma0 * sin_t + gamma1 * u * cos_t)
        kernel = torch.complex(real_k, imag_k)

        y = torch.fft.irfft(x_fft * kernel, n=n_fft, dim=-1)[..., :L].to(orig_dtype)
        y = self.pw_conv(y)
        return x + self.res_scale * y


class SeismogramTransformerMFC(SeismogramTransformer):
    """SeisT-S hierarchical encoder augmented with inter-stage 1D-MFC spectral operators."""

    def __init__(self, **kwargs):
        layer_channels = kwargs.get("layer_channels", [16, 24, 32, 64])
        super().__init__(**kwargs)
        # Defined after super().__init__ so _init_weights does not overwrite 1D-MFC initialization
        self.mfc_layers = nn.ModuleList([MeshFreeConv1d(c) for c in layer_channels])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_input = x
        x = self.stem(x)
        for layer, mfc in zip(self.encoder_layers, self.mfc_layers):
            if self.use_checkpoint and not (
                torch.jit.is_tracing() or torch.jit.is_scripting()
            ):
                x = checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
            x = mfc(x)
        x = self.out_head(x, x_input)
        return x


def _seist_s_common_kwargs(kwargs):
    cfg = dict(
        in_channels=kwargs.pop("in_channels", 3),
        stem_channels=[16, 8, 16, 16],
        stem_kernel_sizes=[11, 5, 5, 7],
        stem_strides=[2, 1, 1, 2],
        layer_blocks=[2, 2, 3, 2],
        layer_channels=[16, 24, 32, 64],
        attn_blocks=[1, 1, 1, 1],
        stage_aggr_ratios=[2, 2, 2, 2],
        attn_aggr_ratios=[8, 4, 2, 1],
        head_dims=[8, 8, 8, 16],
        msmc_kernel_sizes=[5, 7],
        path_drop_rate=0.1,
        attn_drop_rate=0.1,
        key_drop_rate=0.1,
        mlp_drop_rate=0.1,
        other_drop_rate=0.1,
        attn_ratio=0.6,
        mlp_ratio=2,
    )
    cfg.update(kwargs)
    return cfg


@register_model
def seist_s_mfc_emg(**kwargs):
    """Stage-1 spectral-augmented backbone (SeisT-S + 1D-MFC) for magnitude estimation."""
    return SeismogramTransformerMFC(
        output_head=partial(
            HeadRegression,
            out_act_layer=partial(ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8),
        ),
        **_seist_s_common_kwargs(kwargs),
    )


@register_model
def seist_s_mfc_care_emg(**kwargs):
    """Joint end-to-end variant (SeisT-S + 1D-MFC + CARE) for ablation comparison."""
    return SeismogramTransformerMFC(
        output_head=partial(
            CAREHeadRegression,
            out_act_layer=partial(ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8),
        ),
        **_seist_s_common_kwargs(kwargs),
    )


@register_model
def seist_s_mfc_care_ft_emg(**kwargs):
    """
    PhysSeis-Mag (Stage-2 Decoupled Calibration):
    Freezes the pre-trained Stage-1 backbone (SeisT-S + 1D-MFC) and base linear head,
    keeping BatchNorm running statistics fixed and Dropout disabled while training only CARE.
    """
    has_stage1 = "stage1_ckpt_path" in kwargs
    stage1_ckpt = kwargs.pop("stage1_ckpt_path", None)
    has_mfc = "mfc_ckpt_path" in kwargs
    mfc_ckpt = kwargs.pop("mfc_ckpt_path", None)

    if has_stage1:
        ckpt_path = stage1_ckpt
    elif has_mfc:
        ckpt_path = mfc_ckpt
    else:
        ckpt_path = os.environ.get(
            "MFC_CKPT_PATH", "checkpoints/seist_s_mfc_stage1_nied.pth"
        )

    model = SeismogramTransformerMFC(
        output_head=partial(
            CAREHeadRegression,
            out_act_layer=partial(ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8),
        ),
        **_seist_s_common_kwargs(kwargs),
    )

    if ckpt_path is not None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Stage-1 backbone checkpoint not found: '{ckpt_path}'. "
                "Provide a valid path via `stage1_ckpt_path` / `mfc_ckpt_path` "
                "or set the `MFC_CKPT_PATH` environment variable."
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = ckpt["model_dict"] if isinstance(ckpt, dict) and "model_dict" in ckpt else ckpt
        clean_sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw_sd.items()}
        msg = model.load_state_dict(clean_sd, strict=False)

        expected_missing = {
            "out_head.phys_bn.weight",
            "out_head.phys_bn.bias",
            "out_head.phys_bn.running_mean",
            "out_head.phys_bn.running_var",
            "out_head.calib_fc1.weight",
            "out_head.calib_fc1.bias",
            "out_head.calib_out_weight",
        }
        assert set(msg.missing_keys) == expected_missing, (
            f"Unexpected missing keys when loading Stage-1 checkpoint: {msg.missing_keys}"
        )
        assert len(msg.unexpected_keys) == 0, (
            f"Unexpected extra keys when loading Stage-1 checkpoint: {msg.unexpected_keys}"
        )

    # Freeze backbone and base regression head; only CARE parameters remain trainable
    trainable_keys = ("out_head.phys_bn.", "out_head.calib_")
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(trainable_keys)

    # Lock frozen backbone and base head in eval() mode to keep BN stats and Dropout fixed
    orig_train = type(model).train

    def _frozen_train(self, mode: bool = True):
        orig_train(self, mode)
        if mode:
            for cname, child in self.named_children():
                if cname != "out_head":
                    child.eval()
            self.out_head.lin.eval()
        return self

    model.train = types.MethodType(_frozen_train, model)
    model.train(True)
    return model
