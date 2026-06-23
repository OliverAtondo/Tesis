"""
Full experiment runner: train → evaluate → report.

Quick demo (< 5 min on CPU):
    python run_experiment.py --quick

Full experiment (paper hyperparameters, ~30 min CPU):
    python run_experiment.py

Custom:
    python run_experiment.py --epochs 300 --n_points 1024 --n_bones 80
"""
import os
import argparse
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train    as train_module
import evaluate as eval_module


def build_args(quick: bool, custom: dict = None):
    """Construct a namespace of hyperparameters."""
    defaults = dict(
        # Data
        n_bones            = 50,
        fractures_per_bone = 10,
        n_points           = 512,
        train_ratio        = 0.80,
        max_rotation       = 45.0,
        max_translation    = 0.15,
        seed               = 42,
        # Model
        dropout            = 0.3,
        # Training
        epochs             = 100,
        batch_size         = 16,
        lr                 = 1e-4,
        output_dir         = "outputs",
    )

    if quick:
        defaults.update(
            n_bones=20, fractures_per_bone=8, n_points=256, epochs=30, batch_size=8
        )

    if custom:
        defaults.update(custom)

    import types
    return types.SimpleNamespace(**defaults)


def print_banner(text):
    bar = "=" * 60
    print(f"\n{bar}\n  {text}\n{bar}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",      action="store_true",
                   help="Quick smoke-test (small data, 30 epochs)")
    p.add_argument("--epochs",     type=int,   default=None)
    p.add_argument("--n_points",   type=int,   default=None)
    p.add_argument("--n_bones",    type=int,   default=None)
    p.add_argument("--batch_size", type=int,   default=None)
    p.add_argument("--output_dir", type=str,   default="outputs")
    cli = p.parse_args()

    custom = {k: v for k, v in vars(cli).items()
              if v is not None and k not in ("quick",)}
    args = build_args(quick=cli.quick, custom=custom)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Training ────────────────────────────────────────────────
    print_banner("PASO 1: ENTRENAMIENTO")
    print(f"  n_bones            = {args.n_bones}")
    print(f"  fractures_per_bone = {args.fractures_per_bone}")
    print(f"  n_points           = {args.n_points}")
    print(f"  epochs             = {args.epochs}")
    print(f"  batch_size         = {args.batch_size}")
    print(f"  lr                 = {args.lr}")
    print(f"  max_rotation       = {args.max_rotation}°")
    print(f"  max_translation    = {args.max_translation}")
    print(f"  output_dir         = {args.output_dir}\n")

    history, best_val = train_module.main(args)

    # ── 2. Evaluation ──────────────────────────────────────────────
    print_banner("PASO 2: EVALUACIÓN GEOMÉTRICA")

    import types
    eval_args = types.SimpleNamespace(
        model_path = os.path.join(args.output_dir, "best_model.pt"),
        output_dir = args.output_dir,
        n_samples  = 50,
        n_vis      = 8,
        n_points   = args.n_points,
    )
    all_metrics = eval_module.evaluate_model(eval_args)

    history_path = os.path.join(args.output_dir, "history.json")
    eval_module.plot_training_curves(
        history_path,
        os.path.join(args.output_dir, "training_curves.png"),
    )

    # ── 3. Summary report ─────────────────────────────────────────
    print_banner("RESUMEN DEL EXPERIMENTO")

    cd_vals    = [m["chamfer_distance"]    for m in all_metrics]
    base_vals  = [m.get("chamfer_baseline", np.nan) for m in all_metrics]
    vol_vals   = [m["volume_error"]        for m in all_metrics]
    axis_vals  = [m["axis_align_error_deg"]for m in all_metrics]
    impr_vals  = [m.get("chamfer_improvement", 0) for m in all_metrics]

    report = {
        "n_points":              args.n_points,
        "n_bones":               args.n_bones,
        "fractures_per_bone":    args.fractures_per_bone,
        "epochs_trained":        args.epochs,
        "best_val_chamfer":      float(best_val),
        "eval_chamfer_mean":     float(np.nanmean(cd_vals)),
        "eval_chamfer_std":      float(np.nanstd(cd_vals)),
        "eval_chamfer_baseline": float(np.nanmean(base_vals)),
        "eval_improvement_mean": float(np.nanmean(impr_vals)),
        "eval_volume_error_mean":float(np.nanmean(vol_vals)),
        "eval_axis_error_deg":   float(np.nanmean(axis_vals)),
    }

    report_path = os.path.join(args.output_dir, "experiment_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  {'Épocas entrenadas':35s}: {args.epochs}")
    print(f"  {'Mejor val Chamfer (train)':35s}: {best_val:.6f}")
    print(f"  {'CD predicho (eval)':35s}: {np.nanmean(cd_vals):.4f} ± {np.nanstd(cd_vals):.4f}")
    print(f"  {'CD entrada (baseline)':35s}: {np.nanmean(base_vals):.4f}")
    print(f"  {'Mejora Chamfer (relativa)':35s}: {np.nanmean(impr_vals)*100:.1f}%")
    print(f"  {'Error de volumen (1-IoU)':35s}: {np.nanmean(vol_vals):.4f}")
    print(f"  {'Error alineación eje (°)':35s}: {np.nanmean(axis_vals):.2f}°")
    print(f"\n  Reporte guardado → {report_path}")
    print(f"  Visualizaciones  → {os.path.join(args.output_dir, 'visualizations/')}")

    print("\nExperimento completado exitosamente.")


if __name__ == "__main__":
    main()
