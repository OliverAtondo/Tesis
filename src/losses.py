"""
Loss functions for bone reconstruction training.

Training loss  → point_mse  (usamos correspondencias exactas del dato sintético)
Evaluation     → chamfer_distance (métrica estándar en la literatura)

Por qué MSE para entrenamiento:
  En datos sintéticos conocemos la correspondencia exacta: fragmented[i] debe
  ir a healthy[i].  Con Chamfer el modelo puede "engañar" colapsando todos los
  puntos hacia el centro y seguir obteniendo gradiente pequeño — visualmente el
  hueso se ve más delgado/comprimido.  MSE no permite ese truco: fuerza cada
  punto predicho a su posición correcta de forma individual.

Por qué Chamfer para evaluación:
  Es la métrica estándar en reconstrucción de nubes de puntos y no requiere
  correspondencias explícitas, por lo que es comparable con trabajos reales.
"""
import torch
import torch.nn.functional as F


def point_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Point-to-point MSE loss.
    Requires exact index correspondences: predicted[b,i] ↔ target[b,i].

    Parameters
    ----------
    predicted : (B, N, 3)
    target    : (B, N, 3)  — same indices as input fragmented cloud

    Returns
    -------
    Scalar MSE averaged over batch, points, and coordinates.
    """
    return F.mse_loss(predicted, target)


def chamfer_distance(pc1: torch.Tensor, pc2: torch.Tensor) -> torch.Tensor:
    """
    Bidirectional Chamfer Distance (squared, differentiable).
    Used as evaluation metric and optional secondary loss term.

    Parameters
    ----------
    pc1 : (B, N, 3)
    pc2 : (B, M, 3)
    """
    sq1   = (pc1 ** 2).sum(dim=2, keepdim=True)
    sq2   = (pc2 ** 2).sum(dim=2, keepdim=True)
    cross = torch.bmm(pc1, pc2.transpose(1, 2))
    dist2 = (sq1 + sq2.transpose(1, 2) - 2.0 * cross).clamp(min=0.0)
    d_fwd = dist2.min(dim=2)[0].mean(dim=1)
    d_bwd = dist2.min(dim=1)[0].mean(dim=1)
    return (d_fwd + d_bwd).mean()
