"""
Evaluation and visualization script.

Usage:
    python evaluate.py --model_path outputs/best_model.pt
    python evaluate.py --model_path outputs/best_model.pt --n_samples 30
"""
import os
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from src.dataset import BoneFractureDataset
from src.model   import BoneReconstructionNet
from src.metrics import evaluate_reconstruction


# ── Visualization ──────────────────────────────────────────────────────────────

FRAGMENT_COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]

def plot_triplet(fragmented, predicted, healthy, fragment_ids, title, path):
    """Three-panel figure: fragmented | predicted | healthy."""
    fig = plt.figure(figsize=(14, 4.5))
    n_frags = int(fragment_ids.max()) + 1

    axes_titles = ["Hueso Fragmentado", "Reconstrucción Predicha", "Referencia Sana"]
    clouds      = [fragmented, predicted, healthy]

    for col, (cloud, ax_title) in enumerate(zip(clouds, axes_titles)):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        ax.set_title(ax_title, fontsize=10)
        ax.set_xlabel("X", fontsize=7); ax.set_ylabel("Y", fontsize=7); ax.set_zlabel("Z", fontsize=7)
        ax.tick_params(labelsize=6)

        if col < 2:
            for fid in range(n_frags):
                mask = fragment_ids == fid
                pts  = cloud[mask]
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                           c=FRAGMENT_COLORS[fid % len(FRAGMENT_COLORS)],
                           s=1.5, alpha=0.7, linewidths=0)
        else:
            ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                       c="#607D8B", s=1.5, alpha=0.7, linewidths=0)

    fig.suptitle(title, fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history_path, save_path):
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].semilogy(epochs, h["train_loss"], label="Entrenamiento", lw=1.5)
    axes[0].semilogy(epochs, h["val_loss"],   label="Validación",    lw=1.5)
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Chamfer Distance (log)")
    axes[0].set_title("Curvas de Aprendizaje"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(epochs, h["lr"], color="seagreen", lw=1.5)
    axes[1].set_xlabel("Época"); axes[1].set_ylabel("Tasa de aprendizaje (log)")
    axes[1].set_title("LR Schedule (Cosine Annealing)"); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_metrics_summary(all_metrics, save_path):
    """Bar chart of mean metrics across all evaluated samples."""
    keys   = ["chamfer_distance", "chamfer_baseline", "volume_error", "axis_align_error_deg"]
    labels = ["CD Predicho",      "CD Entrada",       "Vol. Error",   "Eje Err. (°)"]
    means  = [np.mean([m[k] for m in all_metrics if k in m]) for k in keys]
    stds   = [np.std( [m[k] for m in all_metrics if k in m]) for k in keys]

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(keys))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#2196F3","#F44336","#FF9800","#4CAF50"],
                  alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Valor"); ax.set_title("Métricas de Reconstrucción (media ± std)")
    ax.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


# ── Evaluation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(args):
    device = torch.device("cpu")

    checkpoint = torch.load(args.model_path, map_location=device)
    model = BoneReconstructionNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ckpt_args = checkpoint.get("args", {})
    n_points  = ckpt_args.get("n_points",  args.n_points)
    n_bones   = ckpt_args.get("n_bones",   50)
    fpb       = ckpt_args.get("fractures_per_bone", 10)
    seed      = ckpt_args.get("seed",      42)

    print(f"Loaded checkpoint  epoch={checkpoint['epoch']}  "
          f"val_CD={checkpoint['val_loss']:.6f}")

    val_ds = BoneFractureDataset(
        n_bones=n_bones, fractures_per_bone=fpb,
        n_points=n_points, split="val", seed=seed,
    )

    vis_dir = os.path.join(args.output_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    all_metrics = []
    n_eval = min(args.n_samples, len(val_ds))

    for i in range(n_eval):
        sample = val_ds[i]
        frag    = sample["fragmented"].unsqueeze(0).to(device)
        healthy = sample["healthy"].unsqueeze(0).to(device)
        frag_ids = sample["fragment_ids"].numpy()

        pred = model(frag)

        m = evaluate_reconstruction(pred[0], healthy[0], frag[0])
        all_metrics.append(m)

        if i < args.n_vis:
            cd_str = f"CD={m['chamfer_distance']:.4f} | baseline={m.get('chamfer_baseline',0):.4f}"
            plot_triplet(
                frag[0].numpy(), pred[0].numpy(), healthy[0].numpy(),
                frag_ids,
                title=f"Muestra {i+1} | {cd_str} | cortes={sample['n_cuts']}",
                path=os.path.join(vis_dir, f"sample_{i+1:03d}.png"),
            )

    # Print summary table
    print("\n" + "=" * 62)
    print("  RESULTADOS DE VALIDACIÓN GEOMÉTRICA")
    print("=" * 62)
    for key in all_metrics[0]:
        vals = [m[key] for m in all_metrics]
        print(f"  {key:<30s} {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    print("=" * 62)

    # Save metrics JSON
    metrics_path = os.path.join(args.output_dir, "eval_metrics.json")
    with open(metrics_path, "w") as f:
        summary = {
            k: {"mean": float(np.mean([m[k] for m in all_metrics])),
                "std":  float(np.std( [m[k] for m in all_metrics])),
                "min":  float(np.min( [m[k] for m in all_metrics])),
                "max":  float(np.max( [m[k] for m in all_metrics]))}
            for k in all_metrics[0]
        }
        json.dump({"summary": summary, "per_sample": all_metrics}, f, indent=2)
    print(f"\nMetrics saved → {metrics_path}")

    plot_metrics_summary(all_metrics, os.path.join(args.output_dir, "metrics_summary.png"))

    return all_metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path",  type=str, default="outputs/best_model.pt")
    p.add_argument("--output_dir",  type=str, default="outputs")
    p.add_argument("--n_samples",   type=int, default=50,
                   help="Validation samples to evaluate")
    p.add_argument("--n_vis",       type=int, default=8,
                   help="Samples to generate triplet visualizations for")
    p.add_argument("--n_points",    type=int, default=512)
    args = p.parse_args()

    all_m = evaluate_model(args)

    history_path = os.path.join(args.output_dir, "history.json")
    if os.path.exists(history_path):
        plot_training_curves(history_path, os.path.join(args.output_dir, "training_curves.png"))
