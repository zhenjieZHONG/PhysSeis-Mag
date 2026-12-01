import os
import types
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._factory import register_model
from .seist import HeadRegression, ScaledActivation, SeismogramTransformer
from .seist_care import CAREHeadRegression
from .seist_mfc import SeismogramTransformerMFC, _seist_s_common_kwargs


class MORSEUncertaintyHead(nn.Module):
    """
    Auxiliary aleatoric uncertainty estimation head (MORSE ablation variant).
    Predicts positive standard deviation sigma from detached latent and physical features.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        phys_dim: int = 17,
        hidden_dim: int = 32,
        min_sigma: float = 1e-3,
    ):
        super().__init__()
        self.phys_dim = phys_dim
        self.min_sigma = min_sigma
        self.net = nn.Sequential(
            nn.Linear(latent_dim + phys_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, h_latent: torch.Tensor, x_phys: torch.Tensor = None
    ) -> torch.Tensor:
        h_safe = h_latent.detach()
        if self.phys_dim > 0 and x_phys is not None:
            feat = torch.cat([h_safe, x_phys.detach()], dim=-1)
        else:
            feat = h_safe
        return F.softplus(self.net(feat).squeeze(-1)) + self.min_sigma


def apply_observability_mask(
    wave: torch.Tensor, min_ratio: float = 0.15, max_ratio: float = 0.35
) -> torch.Tensor:
    """Zero-masks a contiguous temporal segment per sample to simulate partial observability."""
    masked = wave.clone()
    L = wave.size(-1)
    for i in range(wave.size(0)):
        ratio = torch.empty(1, device=wave.device).uniform_(min_ratio, max_ratio).item()
        mlen = max(1, int(L * ratio))
        st = torch.randint(0, max(1, L - mlen + 1), (1,), device=wave.device).item()
        masked[i, :, st : st + mlen] = 0.0
    return masked


class SeisTMORSELoss(nn.Module):
    """Gaussian NLL loss with observability-masking monotonicity regularization."""

    def __init__(self, mask_weight: float = 0.5, mono_weight: float = 0.2):
        super().__init__()
        self.mask_weight = mask_weight
        self.mono_weight = mono_weight
        self.huber = nn.HuberLoss()

    @staticmethod
    def _nll(y: torch.Tensor, m: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        var = s.view(-1) ** 2
        return (
            0.5 * torch.log(var)
            + 0.5 * ((y.view(-1) - m.detach().view(-1)) ** 2) / var
        ).mean()

    def forward(self, out: dict, targets: torch.Tensor) -> torch.Tensor:
        nll_c = self._nll(targets, out["mag"], out["sigma"])
        if "sigma_masked" in out:
            nll_m = self._nll(targets, out["mag_masked"], out["sigma_masked"])
            mono = F.relu(
                out["sigma"].detach().view(-1) - out["sigma_masked"].view(-1)
            ).mean()
            loss = nll_c + self.mask_weight * nll_m + self.mono_weight * mono
            if out.get("train_mean", False):
                return self.huber(out["mag"], targets) + loss
            return loss

        if out.get("train_mean", False):
            return self.huber(out["mag"], targets) + 0.2 * nll_c
        return nll_c


class SeismogramTransformerMORSE(SeismogramTransformer):
    """SeisT-S paired with the MORSE uncertainty head (ablation variant)."""

    def __init__(self, **kwargs):
        super().__init__(
            output_head=partial(
                HeadRegression,
                out_act_layer=partial(
                    ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8
                ),
            ),
            **_seist_s_common_kwargs(kwargs),
        )
        self.morse_head = MORSEUncertaintyHead(latent_dim=64, phys_dim=0, hidden_dim=32)

    def _fwd_base(self, x: torch.Tensor):
        feat = self.stem(x)
        for layer in self.encoder_layers:
            feat = layer(feat)
        h = self.out_head.flatten(self.out_head.pool(feat))
        mag = self.out_head.out_act(self.out_head.lin(h))
        return h, None, mag

    def forward(self, x: torch.Tensor) -> dict:
        hc, pc, mc = self._fwd_base(x)
        out = {
            "mag": mc,
            "sigma": self.morse_head(hc, pc).unsqueeze(-1),
            "train_mean": True,
        }
        if self.training:
            with torch.no_grad():
                hm, pm, mm = self._fwd_base(apply_observability_mask(x))
            out["mag_masked"] = mm
            out["sigma_masked"] = self.morse_head(hm, pm).unsqueeze(-1)
        return out


class SeismogramTransformerMFCCAREMORSE(SeismogramTransformerMFC):
    """PhysSeis-Mag (1D-MFC + CARE) augmented with a frozen-base MORSE uncertainty head."""

    def __init__(self, **kwargs):
        super().__init__(
            output_head=partial(
                CAREHeadRegression,
                out_act_layer=partial(
                    ScaledActivation, act_layer=nn.Sigmoid, scale_factor=8
                ),
            ),
            **_seist_s_common_kwargs(kwargs),
        )
        self.morse_head = MORSEUncertaintyHead(
            latent_dim=64, phys_dim=17, hidden_dim=32
        )

    def _fwd_base(self, x: torch.Tensor):
        feat = self.stem(x)
        for layer, mfc in zip(self.encoder_layers, self.mfc_layers):
            feat = mfc(layer(feat))
        h = self.out_head.flatten(self.out_head.pool(feat))
        base_mag = self.out_head.out_act(self.out_head.lin(h))
        pnorm = self.out_head.phys_bn(
            self.out_head._extract_physical_features(x).to(h.dtype)
        )
        hid = self.out_head.calib_drop(
            self.out_head.calib_act(
                self.out_head.calib_fc1(torch.cat([h, pnorm], dim=-1))
            )
        )
        delta_mag = 0.5 * torch.tanh(F.linear(hid, self.out_head.calib_out_weight))
        return h, pnorm, base_mag + delta_mag

    def forward(self, x: torch.Tensor) -> dict:
        hc, pc, mc = self._fwd_base(x)
        out = {
            "mag": mc,
            "sigma": self.morse_head(hc, pc).unsqueeze(-1),
            "train_mean": False,
        }
        if self.training:
            with torch.no_grad():
                hm, pm, mm = self._fwd_base(apply_observability_mask(x))
            out["mag_masked"] = mm
            out["sigma_masked"] = self.morse_head(hm, pm).unsqueeze(-1)
        return out


@register_model
def seist_s_morse(**kwargs):
    """Ablation variant: SeisT-S + MORSE uncertainty head."""
    return SeismogramTransformerMORSE(**kwargs)


@register_model
def seist_s_mfc_care_morse_ft(**kwargs):
    """Ablation variant: Frozen PhysSeis-Mag with fine-tuned MORSE uncertainty head."""
    ckpt_path = kwargs.pop(
        "stage2_ckpt_path",
        os.environ.get("STAGE2_CKPT_PATH", "checkpoints/physseis_mag_nied.pth"),
    )
    model = SeismogramTransformerMFCCAREMORSE(**kwargs)

    if ckpt_path is not None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Stage-2 checkpoint not found: '{ckpt_path}'. "
                "Provide a valid path via `stage2_ckpt_path` or set `STAGE2_CKPT_PATH`."
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd = (
            ckpt["model_dict"] if isinstance(ckpt, dict) and "model_dict" in ckpt else ckpt
        )
        clean_sd = {
            k.replace("_orig_mod.", "").replace("module.", ""): v
            for k, v in raw_sd.items()
        }
        msg = model.load_state_dict(clean_sd, strict=False)
        assert all(k.startswith("morse_head.") for k in msg.missing_keys), (
            f"Unexpected missing keys: {msg.missing_keys}"
        )
        assert len(msg.unexpected_keys) == 0, (
            f"Unexpected extra keys: {msg.unexpected_keys}"
        )

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("morse_head.")

    orig_train = type(model).train

    def _frozen_train(self, mode: bool = True):
        orig_train(self, mode)
        if mode:
            for cname, child in self.named_children():
                if cname != "morse_head":
                    child.eval()
        return self

    model.train = types.MethodType(_frozen_train, model)
    model.train(True)
    return model