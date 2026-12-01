import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from ._factory import register_model
from .seist import ScaledActivation, SeismogramTransformer


class CAREHeadRegression(nn.Module):
    """
    Context-Conditioned Physical Residual Calibration (CARE) head.
    Extracts 17 parameter-free amplitude, period, and spectral-ratio descriptors directly
    from raw three-component accelerograms and predicts a bounded residual adjustment
    Delta_M in (-0.5, +0.5) conditioned on the frozen/deep waveform embedding.
    """

    def __init__(self, feature_channels: int, out_act_layer, **kwargs):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten(1, -1)
        self.lin = nn.Linear(feature_channels, 1)
        self.out_act = out_act_layer()

        self.phys_dim = 17
        self.phys_bn = nn.BatchNorm1d(self.phys_dim)
        self.calib_fc1 = nn.Linear(feature_channels + self.phys_dim, 32)
        self.calib_act = nn.SiLU()
        self.calib_drop = nn.Dropout(0.1)
        self.calib_out_weight = nn.Parameter(torch.zeros(1, 32))

    def _extract_physical_features(self, x_input: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        x_f = x_input.float()
        abs_x = x_f.abs()

        # 1. Per-component log peak, log RMS, and crest factor (9D) + 3D vector norms (2D)
        peak_full = torch.log10(abs_x.amax(dim=-1) + eps)
        rms_full = torch.log10(torch.sqrt((x_f ** 2).mean(dim=-1) + eps))
        norm_3d = torch.linalg.vector_norm(x_f, dim=1)
        peak_3d = torch.log10(norm_3d.amax(dim=-1, keepdim=True) + eps)
        rms_3d = torch.log10(torch.sqrt((norm_3d ** 2).mean(dim=-1, keepdim=True) + eps))
        crest_factor = peak_full - rms_full

        # 2. Discrete predominant-period proxy log10(tau_c) per component (3D)
        dx = x_f[..., 1:] - x_f[..., :-1]
        tau_c = 2.0 * math.pi * torch.sqrt(
            (x_f ** 2).mean(dim=-1) / ((dx ** 2).mean(dim=-1) + eps) + eps
        )
        log_tau_c = torch.log10(tau_c + eps)

        # 3. High-to-low frequency power ratio per component (3D)
        spec_pow = torch.fft.rfft(x_f, dim=-1).abs().pow(2)
        F_bins = spec_pow.size(-1)
        lf_end = max(2, int(F_bins * 0.10))
        hf_start = max(lf_end + 1, int(F_bins * 0.20))
        e_lf = spec_pow[..., 1:lf_end].mean(dim=-1)
        e_hf = spec_pow[..., hf_start:].mean(dim=-1)
        hf_lf_ratio = torch.log10(e_hf + eps) - torch.log10(e_lf + eps)

        phys = torch.cat(
            [peak_full, rms_full, peak_3d, rms_3d, crest_factor, log_tau_c, hf_lf_ratio],
            dim=-1,
        )
        return phys

    def forward(self, x: torch.Tensor, x_input: torch.Tensor = None) -> torch.Tensor:
        h = self.flatten(self.pool(x))
        base_mag = self.out_act(self.lin(h))
        if x_input is None:
            return base_mag

        phys_feat = self._extract_physical_features(x_input).to(h.dtype)
        phys_norm = self.phys_bn(phys_feat)
        hidden = self.calib_drop(
            self.calib_act(self.calib_fc1(torch.cat([h, phys_norm], dim=-1)))
        )
        raw_delta = F.linear(hidden, self.calib_out_weight)
        delta_mag = 0.5 * torch.tanh(raw_delta)
        return base_mag + delta_mag


class SeismogramTransformerCARE(SeismogramTransformer):
    """SeisT-S encoder paired directly with the CARE residual calibration head."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_input = x
        x = self.stem(x)
        for layer in self.encoder_layers:
            if self.use_checkpoint and not (
                torch.jit.is_tracing() or torch.jit.is_scripting()
            ):
                x = checkpoint.checkpoint(layer, x)
            else:
                x = layer(x)
        x = self.out_head(x, x_input)
        return x


@register_model
def seist_s_care_emg(**kwargs):
    """Ablation variant: SeisT-S + CARE (without 1D-MFC) for magnitude estimation."""
    return SeismogramTransformerCARE(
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
        output_head=partial(
            CAREHeadRegression,
            out_act_layer=partial(ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8),
        ),
        **kwargs,
    )