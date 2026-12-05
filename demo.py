"""
Minimal self-contained inference demo (smoke test) for PhysSeis-Mag.

Because raw NIED K-NET/KiK-net waveforms cannot be redistributed under NIED's
data policy, this script generates synthetic three-component strong-motion
accelerograms (in cm/s^2, 100 Hz, 10 s post-P window) to verify environment
setup, checkpoint loading, 1D-MFC + CARE forward inference, and runtime latency.
"""

import argparse
import os
import time

import numpy as np
import torch

from models import create_model, load_checkpoint


def generate_synthetic_waveforms(seed: int = 42) -> tuple[np.ndarray, list[str]]:
    """Generate three synthetic (Z, N, E) accelerograms in physical units (cm/s^2)."""
    rng = np.random.default_rng(seed)
    fs = 100.0
    n_samples = 1000  # 10 s post-P window at 100 Hz
    t = np.arange(n_samples, dtype=np.float32) / fs

    # (label, target_pga_cm_s2, p_freq_hz, s_freq_hz, s_onset_s, coda_decay)
    scenarios = [
        ("Weak / small-event synthetic trace", 1.5, 9.0, 6.0, 1.8, 0.70),
        ("Moderate synthetic trace", 25.0, 5.5, 3.0, 2.5, 0.45),
        ("Strong near-source synthetic trace", 180.0, 3.5, 1.5, 2.0, 0.30),
    ]

    waveforms = []
    labels = []

    for label, target_pga, f_p, f_s, t_s, decay in scenarios:
        p_env = np.exp(-0.9 * t) * (1.0 - np.exp(-8.0 * t))
        s_dt = np.maximum(t - t_s, 0.0)
        s_env = (t >= t_s).astype(np.float32) * (
            np.exp(-decay * s_dt) * (1.0 - np.exp(-4.0 * s_dt))
        )

        ch_list = []
        # Channel order expected inside PhysSeis-Mag: (Z, N, E)
        for ch_idx in range(3):
            p_weight = 0.65 if ch_idx == 0 else 0.30
            s_weight = 0.55 if ch_idx == 0 else 1.00
            phase_p = rng.uniform(0.0, 2.0 * np.pi)
            phase_s = rng.uniform(0.0, 2.0 * np.pi)

            sig_p = p_weight * p_env * np.sin(2.0 * np.pi * f_p * t + phase_p)
            sig_s = s_weight * s_env * (
                0.7 * np.sin(2.0 * np.pi * f_s * t + phase_s)
                + 0.3 * np.sin(2.0 * np.pi * (1.7 * f_s) * t + 0.5 * phase_s)
            )
            noise = rng.normal(0.0, 0.03, size=n_samples).astype(np.float32)
            ch_list.append(sig_p + sig_s + noise)

        trace = np.stack(ch_list, axis=0).astype(np.float32)
        peak = float(np.max(np.abs(trace))) + 1e-8
        trace = trace * (target_pga / peak)

        waveforms.append(trace)
        labels.append(label)

    return np.stack(waveforms, axis=0), labels


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a self-contained PhysSeis-Mag inference smoke test."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/physseis_mag_nied.pth",
        help="Path to the pretrained PhysSeis-Mag checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Execution device ('cuda:0' or 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic waveform generation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA not available; falling back to CPU instead of '{args.device}'.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found at '{args.checkpoint}'. "
            "Verify that the pretrained weights are present in ./checkpoints/."
        )

    # Instantiate PhysSeis-Mag (1D-MFC + CARE) without requiring the Stage-1 checkpoint
    model = create_model("seist_s_mfc_care_ft_emg", mfc_ckpt_path=None)
    ckpt = load_checkpoint(args.checkpoint, device=device)
    model.load_state_dict(ckpt["model_dict"], strict=True)
    model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    x_np, labels = generate_synthetic_waveforms(seed=args.seed)
    x_tensor = torch.from_numpy(x_np).to(device)

    with torch.no_grad():
        # Warm-up pass for accurate timing
        _ = model(x_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        m_hat = model(x_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Decompose M_hat = M_base + Delta_M for interpretability
        feat = model.stem(x_tensor)
        for layer, mfc in zip(model.encoder_layers, model.mfc_layers):
            feat = mfc(layer(feat))
        m_base = model.out_head(feat, None)
        delta_m = m_hat - m_base

    m_base_np = m_base.squeeze(-1).cpu().numpy()
    delta_m_np = delta_m.squeeze(-1).cpu().numpy()
    m_hat_np = m_hat.squeeze(-1).cpu().numpy()

    print("=" * 72)
    print("PhysSeis-Mag Self-Contained Inference Demo (Synthetic Smoke Test)")
    print("=" * 72)
    print(f"Device          : {device}")
    print(f"Checkpoint      : {args.checkpoint}")
    print(f"Total parameters: {n_params:,}")
    print(f"Input tensor    : {tuple(x_tensor.shape)} (N, C=[Z,N,E], L=1000 @ 100 Hz)")
    print(
        f"Batch latency   : {elapsed_ms:.2f} ms total "
        f"({elapsed_ms / len(labels):.2f} ms / waveform)"
    )
    print("-" * 72)
    print(
        "Note: Inputs below are synthetic accelerograms for pipeline verification "
        "only,\n      not real earthquake catalog records."
    )
    print("-" * 72)

    for i, label in enumerate(labels):
        pga = float(np.max(np.abs(x_np[i])))
        print(
            f"[{i + 1}] {label}\n"
            f"    Peak accel: {pga:6.2f} cm/s^2 | "
            f"M_base: {m_base_np[i]:.3f} | "
            f"Delta_M (CARE): {delta_m_np[i]:+.3f} | "
            f"M_hat: {m_hat_np[i]:.3f}"
        )
    print("=" * 72)
    print("Smoke test passed successfully.")


if __name__ == "__main__":
    main()