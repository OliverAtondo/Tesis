"""
Visual PDF report for the bone reconstruction experiment.

Layout per sample page (landscape):
  Row 0: 3D scatter (diagonal)  ×3 bones + 3D scatter (front view) ×3 bones
  Row 1: 2D front projection X-Z ×3      + 2D side projection Y-Z ×3
  Footer: per-sample metrics

Usage:
    python generate_report.py --model_path outputs_v3/best_model.pt \
                               --output_dir outputs_v3 --n_samples 10
"""
import os, json, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401

from src.dataset import BoneFractureDataset
from src.model   import BoneReconstructionNet
from src.metrics import evaluate_reconstruction


# ── Colour palette ────────────────────────────────────────────────────────────
_FRAG_COLORS = ["#1565C0", "#C62828", "#2E7D32", "#E65100"]   # blue red green orange
_HEALTHY_C   = "#37474F"
_BG          = "white"


# ── 3D / 2D helpers ──────────────────────────────────────────────────────────

def _style3d(ax):
    ax.set_facecolor(_BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#d0d0d0")
    ax.tick_params(labelsize=5)
    ax.set_xlabel("X", fontsize=6, labelpad=1)
    ax.set_ylabel("Y", fontsize=6, labelpad=1)
    ax.set_zlabel("Z", fontsize=6, labelpad=1)


def _equal3d(ax):
    lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    origin = lims.mean(1)
    r = 0.5 * np.abs(lims[:, 1] - lims[:, 0]).max()
    ax.set_xlim3d([origin[0]-r, origin[0]+r])
    ax.set_ylim3d([origin[1]-r, origin[1]+r])
    ax.set_zlim3d([origin[2]-r, origin[2]+r])


def scatter3d(ax, pts, frag_ids, mode="fragmented", elev=20, azim=45, s=2.0):
    if mode == "healthy":
        ax.scatter(pts[:,0], pts[:,1], pts[:,2],
                   c=_HEALTHY_C, s=s, alpha=0.65, linewidths=0)
    else:
        n = int(frag_ids.max()) + 1
        for fid in range(n):
            m = frag_ids == fid
            ax.scatter(pts[m,0], pts[m,1], pts[m,2],
                       c=_FRAG_COLORS[fid % len(_FRAG_COLORS)],
                       s=s, alpha=0.75, linewidths=0)
    ax.view_init(elev=elev, azim=azim)
    _style3d(ax)
    _equal3d(ax)


def scatter2d(ax, pts, frag_ids, xi, yi, xlabel, ylabel, mode, s=1.5, alpha=0.60):
    if mode == "healthy":
        ax.scatter(pts[:,xi], pts[:,yi], c=_HEALTHY_C,
                   s=s, alpha=alpha, linewidths=0)
    else:
        n = int(frag_ids.max()) + 1
        for fid in range(n):
            m = frag_ids == fid
            ax.scatter(pts[m,xi], pts[m,yi],
                       c=_FRAG_COLORS[fid % len(_FRAG_COLORS)],
                       s=s, alpha=alpha+0.1, linewidths=0)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.15, linewidth=0.4)


def overlay2d(ax, pred, healthy, xi, yi, xlabel, ylabel):
    """Predicted (blue) vs healthy reference (red) — overlap shows accuracy."""
    ax.scatter(healthy[:,xi], healthy[:,yi],
               c="#B71C1C", s=1.5, alpha=0.30, linewidths=0, label="Sano (ref)")
    ax.scatter(pred[:,xi],    pred[:,yi],
               c="#0D47A1", s=1.5, alpha=0.45, linewidths=0, label="Predicho")
    ax.set_xlabel(xlabel, fontsize=7); ax.set_ylabel(ylabel, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.15, linewidth=0.4)
    ax.legend(fontsize=6, markerscale=4, loc="best",
              framealpha=0.7, handlelength=0.8)


def _frag_legend_ax(ax, n_frags):
    import matplotlib.patches as mpatches
    patches = [
        mpatches.Patch(color=_FRAG_COLORS[i],
                       label="Fragmento 0 (fijo)" if i == 0 else f"Fragmento {i}")
        for i in range(n_frags)
    ]
    patches.append(mpatches.Patch(color=_HEALTHY_C, label="Referencia sana"))
    ax.legend(handles=patches, fontsize=7.5, loc="center",
              framealpha=0.9, handlelength=1.2, borderpad=1)
    ax.axis("off")


# ── Page builders ─────────────────────────────────────────────────────────────

def page_cover(pdf, report, ckpt_args):
    fig = plt.figure(figsize=(8.5, 11))
    ax  = fig.add_axes([0, 0, 1, 1]); ax.axis("off")

    ax.text(0.5, 0.94,
            "Planeación preoperatoria de reducción de fracturas",
            ha="center", fontsize=14, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.89,
            "Modelo ligero basado en PointNet — Reporte Experimental (datos sintéticos)",
            ha="center", fontsize=10, style="italic", transform=ax.transAxes)
    ax.axhline(0.87, 0.08, 0.92, color="#78909C", lw=0.8)

    params = [
        ("Arquitectura",       "PointNet encoder  +  decoder regresión  (conexión residual)"),
        ("Pérdida entren.",    "MSE punto-a-punto  (correspondencias exactas, dato sintético)"),
        ("Pérdida evaluación", "Chamfer Distance bidireccional (métrica estándar literatura)"),
        ("Parámetros",         f"{871363:,}  ({871363*4/1e6:.2f} MB float32)"),
        ("Puntos / nube",      str(report.get("n_points", 1024))),
        ("Tibias sintéticas",  f"{report.get('n_bones',80)}  "
                               f"(×{report.get('fractures_per_bone',10)} fracturas)"),
        ("División",           "80% entrenamiento / 20% validación"),
        ("Épocas",             str(report.get("epochs_trained", "—"))),
        ("Optimizador",        "AdamW  lr=1×10⁻⁴  →  Cosine Annealing"),
        ("Rotación máx. frag.",f"{ckpt_args.get('max_rotation', 45)}°  |  "
                               f"Traslación máx. {ckpt_args.get('max_translation', 0.15)}"),
        ("Alineación canon.",  "Eje Z = longitud hueso, Z > 0 = extremo proximal (platillo tibial)"),
    ]

    y = 0.82
    for lbl, val in params:
        ax.text(0.10, y, f"• {lbl}:",    ha="left", fontsize=8.5, fontweight="bold", transform=ax.transAxes)
        ax.text(0.43, y, val,             ha="left", fontsize=8.5,                   transform=ax.transAxes)
        y -= 0.050

    ax.axhline(y + 0.006, 0.08, 0.92, color="#78909C", lw=0.8)
    y -= 0.022

    ax.text(0.5, y, "RESULTADOS PRINCIPALES", ha="center", fontsize=10,
            fontweight="bold", color="#1A237E", transform=ax.transAxes)
    y -= 0.045

    results = [
        ("Mejor val. CD (entrenamiento)",   f"{report.get('best_val_chamfer', 0):.5f}"),
        ("CD predicho (eval, euclidiano)",  f"{report.get('eval_chamfer_mean', 0):.4f} "
                                            f"± {report.get('eval_chamfer_std', 0):.4f}"),
        ("CD baseline (entrada fragmentada)", f"{report.get('eval_chamfer_baseline', 0):.4f}"),
        ("Mejora sobre baseline",           f"+{report.get('eval_improvement_mean', 0)*100:.1f} %"),
        ("Error alineación eje longitudinal", f"{report.get('eval_axis_error_deg', 0):.2f}°"),
        ("Tamaño modelo",                   "3.49 MB float32  →  viable en dispositivo móvil"),
    ]
    for lbl, val in results:
        ax.text(0.10, y, f"• {lbl}:", ha="left", fontsize=8.5, fontweight="bold", transform=ax.transAxes)
        ax.text(0.65, y, val,          ha="left", fontsize=8.5, color="#1A237E",   transform=ax.transAxes)
        y -= 0.048

    ax.text(0.5, 0.025,
            "Universidad Internacional de La Rioja (UNIR)  |  "
            "Atondo Gastelum Oliver Daniel  |  2026",
            ha="center", fontsize=7.5, color="#546E7A", transform=ax.transAxes)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_training(pdf, history_path):
    with open(history_path) as f:
        h = json.load(f)
    epochs = np.arange(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Curvas de Entrenamiento", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.semilogy(epochs, h["train_loss"], "#1565C0", lw=1.5, label="Entrenamiento (MSE)")
    ax.semilogy(epochs, h["val_loss"],   "#C62828", lw=1.5, label="Validación (Chamfer)")
    best = int(np.argmin(h["val_loss"]))
    bv   = h["val_loss"][best]
    ax.annotate(f"mejor: {bv:.5f}\nép. {best+1}",
                xy=(best+1, bv), xytext=(best+len(epochs)*0.10+1, bv*3.5),
                arrowprops=dict(arrowstyle="->", color="#2E7D32"),
                fontsize=8, color="#2E7D32")
    ax.set_xlabel("Época"); ax.set_ylabel("Pérdida (log)")
    ax.set_title("Pérdida de entrenamiento vs validación")
    ax.legend(); ax.grid(True, alpha=0.2)

    ax2 = axes[1]
    ax2.semilogy(epochs, h["lr"], "#6A1B9A", lw=1.5)
    ax2.set_xlabel("Época"); ax2.set_ylabel("LR")
    ax2.set_title("Learning-rate schedule (Cosine Annealing)")
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_stats(pdf, all_metrics):
    fig = plt.figure(figsize=(13, 8))
    fig.suptitle("Análisis Estadístico — Validación Geométrica",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    cd_vals   = [m["chamfer_distance"]       for m in all_metrics]
    base_vals = [m.get("chamfer_baseline", 0) for m in all_metrics]
    impr_vals = [m.get("chamfer_improvement", 0)*100 for m in all_metrics]
    ax_errs   = [m["axis_align_error_deg"]    for m in all_metrics]
    n_cuts_l  = [m.get("n_cuts", 1)           for m in all_metrics]

    # 1 — CD distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(base_vals, bins=15, color="#C62828", alpha=0.55, label="Baseline (entrada)")
    ax1.hist(cd_vals,   bins=15, color="#1565C0", alpha=0.70, label="Predicho")
    ax1.axvline(np.mean(base_vals), color="#B71C1C", lw=1.8, ls="--")
    ax1.axvline(np.mean(cd_vals),   color="#0D47A1", lw=1.8, ls="--")
    ax1.set_xlabel("Chamfer Distance"); ax1.set_ylabel("N muestras")
    ax1.set_title("Distribución CD"); ax1.legend(fontsize=7); ax1.grid(True, alpha=0.2)

    # 2 — Improvement sorted bar
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_i = sorted(impr_vals)
    colors   = ["#2E7D32" if v >= 0 else "#C62828" for v in sorted_i]
    ax2.bar(range(len(sorted_i)), sorted_i, color=colors, alpha=0.82, edgecolor="none")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axhline(np.mean(impr_vals), color="#E65100", lw=1.6, ls="--",
                label=f"media = {np.mean(impr_vals):.1f}%")
    ax2.set_xlabel("Muestra (ordenada)"); ax2.set_ylabel("Mejora (%)")
    ax2.set_title("Mejora sobre baseline por muestra")
    ax2.legend(fontsize=7); ax2.grid(True, alpha=0.2, axis="y")

    # 3 — Axis alignment
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(ax_errs, bins=15, color="#6A1B9A", alpha=0.75)
    ax3.axvline(np.mean(ax_errs), color="#4A148C", lw=1.8, ls="--",
                label=f"media = {np.mean(ax_errs):.1f}°")
    ax3.set_xlabel("Error de alineación (°)"); ax3.set_ylabel("N muestras")
    ax3.set_title("Error de eje longitudinal"); ax3.legend(fontsize=7); ax3.grid(True, alpha=0.2)

    # 4 — CD by n_cuts
    ax4 = fig.add_subplot(gs[1, 0])
    for nc in sorted(set(n_cuts_l)):
        m  = [i for i,c in enumerate(n_cuts_l) if c == nc]
        vc = [cd_vals[i] for i in m]
        ax4.scatter([nc]*len(vc), vc, s=25, alpha=0.65,
                    label=f"{nc} corte{'s' if nc>1 else ''}",
                    c=_FRAG_COLORS[(nc-1) % len(_FRAG_COLORS)])
        ax4.hlines(np.mean(vc), nc-0.12, nc+0.12, lw=2.5,
                   colors=_FRAG_COLORS[(nc-1) % len(_FRAG_COLORS)])
    ax4.set_xlabel("N° de cortes de fractura"); ax4.set_ylabel("CD predicho")
    ax4.set_title("CD predicho vs complejidad fractura")
    ax4.legend(fontsize=7); ax4.grid(True, alpha=0.2)

    # 5 — Scatter: baseline vs predicted
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(base_vals, cd_vals, s=20, alpha=0.65, c="#1565C0")
    lo = min(min(base_vals), min(cd_vals))*0.9
    hi = max(max(base_vals), max(cd_vals))*1.1
    ax5.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="y = x (sin mejora)")
    ax5.set_xlabel("CD baseline"); ax5.set_ylabel("CD predicho")
    ax5.set_title("Baseline vs Predicho\n(puntos bajo la diagonal = mejora)")
    ax5.legend(fontsize=7); ax5.grid(True, alpha=0.2)

    # 6 — Metrics table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    keys   = ["chamfer_distance", "chamfer_baseline", "chamfer_improvement",
              "axis_align_error_deg", "volume_error"]
    labels = ["CD predicho", "CD baseline", "Mejora (%)", "Error eje (°)", "Error vol."]
    fmts   = [".4f", ".4f", ".1f", ".2f", ".3f"]
    mults  = [1, 1, 100, 1, 1]
    rows   = []
    for k, lbl, fmt, mul in zip(keys, labels, fmts, mults):
        v = np.array([m[k] for m in all_metrics if k in m]) * mul
        rows.append([lbl, f"{v.mean():{fmt}}", f"{v.std():{fmt}}",
                     f"{v.min():{fmt}}", f"{v.max():{fmt}}"])
    t = ax6.table(cellText=rows,
                  colLabels=["Métrica", "Media", "Std", "Mín", "Máx"],
                  cellLoc="center", loc="center", bbox=[0, 0.05, 1, 0.95])
    t.auto_set_font_size(False); t.set_fontsize(8.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_linewidth(0.35)
        if r == 0:
            cell.set_facecolor("#1565C0"); cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#EEF2F7")
    ax6.set_title("Tabla resumen", fontsize=9.5, fontweight="bold", pad=4)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_sample(pdf, frag, pred, healthy, frag_ids, metrics, idx):
    """
    One landscape page per sample.

    Layout (2 rows × 6 cols):
      Row 0: 3D diagonal   ×3   |  3D front (azim=270)  ×3
      Row 1: 2D proj X-Z   ×3   |  2D proj Y-Z           ×3
    Footer banner: metrics text
    """
    n_frags = int(frag_ids.max()) + 1
    cd      = metrics.get("chamfer_distance",    0)
    base    = metrics.get("chamfer_baseline",    0)
    impr    = metrics.get("chamfer_improvement", 0) * 100
    ax_err  = metrics.get("axis_align_error_deg",0)
    n_cuts  = metrics.get("n_cuts",              "—")

    fig = plt.figure(figsize=(15, 9))
    fig.patch.set_facecolor(_BG)

    hdr = (f"Muestra {idx+1}  |  {n_frags} fragmentos ({n_cuts} corte{'s' if n_cuts>1 else ''})"
           f"  ·  CD predicho = {cd:.4f}  ·  CD baseline = {base:.4f}"
           f"  ·  Mejora = {impr:+.1f}%  ·  Error eje = {ax_err:.1f}°")
    fig.suptitle(hdr, fontsize=9, fontweight="bold", y=0.99)

    # Outer grid: 3 rows (3D diagonal | 2D projs | legend+overlay)
    outer = gridspec.GridSpec(3, 1, figure=fig,
                              height_ratios=[1.6, 1.0, 0.85],
                              hspace=0.28,
                              left=0.03, right=0.97, top=0.95, bottom=0.03)

    clouds = [frag, pred, healthy]
    modes  = ["fragmented", "predicted", "healthy"]
    titles = ["Fragmentado", "Reconstruido", "Sano (referencia)"]

    # ── Row 0: 3D diagonal + 3D front view ──────────────────────────────────
    row0 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[0],
                                            wspace=0.05)
    for c, (cloud, mode, title) in enumerate(zip(clouds, modes, titles)):
        # Diagonal 3D view
        ax = fig.add_subplot(row0[c], projection="3d")
        scatter3d(ax, cloud, frag_ids, mode=mode, elev=20, azim=45, s=1.8)
        ax.set_title(f"{title}\n(vista diagonal)", fontsize=8, fontweight="bold", pad=3)

        # Front 3D view (looking from -Y, bone vertical)
        ax2 = fig.add_subplot(row0[c+3], projection="3d")
        scatter3d(ax2, cloud, frag_ids, mode=mode, elev=5, azim=270, s=1.8)
        ax2.set_title(f"{title}\n(vista frontal)", fontsize=8, fontweight="bold", pad=3)

    # ── Row 1: 2D projections X-Z and Y-Z ───────────────────────────────────
    row1 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1],
                                            wspace=0.30)
    proj_params = [(0, 2, "X", "Z  (eje long.)"), (1, 2, "Y", "Z  (eje long.)")]
    for col_base, (xi, yi, xlabel, ylabel) in enumerate(proj_params):
        for c, (cloud, mode, title) in enumerate(zip(clouds, modes, titles)):
            ax = fig.add_subplot(row1[col_base*3 + c])
            scatter2d(ax, cloud, frag_ids, xi, yi, xlabel, ylabel, mode)
            ax.set_title(f"{title}  {'X-Z' if col_base==0 else 'Y-Z'}",
                         fontsize=7.5, pad=2)

    # ── Row 2: overlay X-Z + overlay Y-Z + legend ───────────────────────────
    row2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2],
                                            wspace=0.35)
    ax_ov_xz = fig.add_subplot(row2[0])
    overlay2d(ax_ov_xz, pred, healthy, 0, 2, "X", "Z (eje long.)")
    ax_ov_xz.set_title("Superposición X-Z  (predicho vs ref.)", fontsize=8, fontweight="bold")

    ax_ov_yz = fig.add_subplot(row2[1])
    overlay2d(ax_ov_yz, pred, healthy, 1, 2, "Y", "Z (eje long.)")
    ax_ov_yz.set_title("Superposición Y-Z  (predicho vs ref.)", fontsize=8, fontweight="bold")

    ax_leg = fig.add_subplot(row2[2])
    _frag_legend_ax(ax_leg, n_frags)
    ax_leg.set_title("Leyenda", fontsize=8, fontweight="bold", pad=2)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate_report(args):
    device = torch.device("cpu")

    ckpt  = torch.load(args.model_path, map_location=device)
    model = BoneReconstructionNet().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ca = ckpt.get("args", {})
    n_points = ca.get("n_points",  args.n_points)
    n_bones  = ca.get("n_bones",   80)
    fpb      = ca.get("fractures_per_bone", 10)
    seed     = ca.get("seed",      42)

    print(f"Modelo cargado  época={ckpt['epoch']}  val_CD={ckpt['val_loss']:.6f}")

    val_ds = BoneFractureDataset(
        n_bones=n_bones, fractures_per_bone=fpb,
        n_points=n_points, split="val", seed=seed,
    )

    n_eval = min(args.n_samples, len(val_ds))
    samples, all_metrics = [], []

    for i in range(n_eval):
        s       = val_ds[i]
        frag    = s["fragmented"].unsqueeze(0).to(device)
        healthy = s["healthy"].unsqueeze(0).to(device)
        pred    = model(frag)
        m       = evaluate_reconstruction(pred[0], healthy[0], frag[0])
        m["n_cuts"] = s["n_cuts"]
        all_metrics.append(m)
        samples.append({
            "frag":     frag[0].numpy(),
            "pred":     pred[0].numpy(),
            "healthy":  healthy[0].numpy(),
            "frag_ids": s["fragment_ids"].numpy(),
        })
        if (i+1) % 5 == 0:
            print(f"  {i+1}/{n_eval} …")

    # Load/build report dict
    report_path = os.path.join(args.output_dir, "experiment_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)
    else:
        report = {k: ca.get(k, v) for k, v in
                  [("n_points",1024),("n_bones",80),("fractures_per_bone",10),
                   ("epochs_trained","?")]}
        report["best_val_chamfer"]      = float(ckpt["val_loss"])
        report["eval_chamfer_mean"]     = float(np.mean([m["chamfer_distance"] for m in all_metrics]))
        report["eval_chamfer_std"]      = float(np.std( [m["chamfer_distance"] for m in all_metrics]))
        report["eval_chamfer_baseline"] = float(np.mean([m.get("chamfer_baseline",0) for m in all_metrics]))
        report["eval_improvement_mean"] = float(np.mean([m.get("chamfer_improvement",0) for m in all_metrics]))
        report["eval_axis_error_deg"]   = float(np.mean([m["axis_align_error_deg"] for m in all_metrics]))

    pdf_path = os.path.join(args.output_dir, "reporte_visual.pdf")
    history_path = os.path.join(args.output_dir, "history.json")

    with PdfPages(pdf_path) as pdf:
        print("Página 1: portada …")
        page_cover(pdf, report, ca)

        if os.path.exists(history_path):
            print("Página 2: curvas de entrenamiento …")
            page_training(pdf, history_path)

        print("Página 3: estadísticas …")
        page_stats(pdf, all_metrics)

        print(f"Páginas de muestras ({n_eval}) …")
        for i, (s, m) in enumerate(zip(samples, all_metrics)):
            print(f"  {i+1}/{n_eval}  CD={m['chamfer_distance']:.4f}"
                  f"  mejora={m.get('chamfer_improvement',0)*100:+.1f}%")
            page_sample(pdf, s["frag"], s["pred"], s["healthy"],
                        s["frag_ids"], m, i)

        d = pdf.infodict()
        d["Title"]  = "Bone Reconstruction — PointNet Experiment"
        d["Author"] = "Atondo Gastelum Oliver Daniel"

    print(f"\nReporte → {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="outputs_v3/best_model.pt")
    p.add_argument("--output_dir", type=str, default="outputs_v3")
    p.add_argument("--n_samples",  type=int, default=10)
    p.add_argument("--n_points",   type=int, default=1024)
    args = p.parse_args()
    generate_report(args)
