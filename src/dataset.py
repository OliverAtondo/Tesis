"""
PyTorch Dataset: (fragmented bone, healthy bone) pairs.
Healthy bones are synthetic tibias; fractured versions are generated on the fly.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .bone_generator import generate_tibia_population
from .fracture_simulator import simulate_fracture


class BoneFractureDataset(Dataset):
    """
    Generates (fragmented, healthy) point cloud pairs for supervised training.

    For each synthetic tibia, `fractures_per_bone` fractured variants are created.
    Both clouds live in the same normalized coordinate frame (from the healthy bone).

    Parameters
    ----------
    n_bones           : number of distinct synthetic tibias
    fractures_per_bone: fractured instances per tibia
    n_points          : points sampled per cloud
    split             : 'train' or 'val'
    train_ratio       : fraction of bones used for training
    max_rotation_deg  : max fragment rotation (degrees)
    max_translation   : max fragment displacement (normalized units)
    seed              : master random seed
    """

    def __init__(
        self,
        n_bones=50,
        fractures_per_bone=10,
        n_points=512,
        split="train",
        train_ratio=0.80,
        max_rotation_deg=45.0,
        max_translation=0.15,
        seed=42,
    ):
        super().__init__()
        self.n_points = n_points

        rng = np.random.default_rng(seed)

        all_tibias = generate_tibia_population(n_bones=n_bones, n_points=n_points, seed=seed)

        n_train = int(n_bones * train_ratio)
        if split == "train":
            tibias = all_tibias[:n_train]
        else:
            tibias = all_tibias[n_train:]

        self.samples = []
        for tibia in tibias:
            for _ in range(fractures_per_bone):
                frac_seed = int(rng.integers(0, 999_999))
                n_cuts    = int(rng.integers(1, 4))

                fragmented, healthy, frag_ids = simulate_fracture(
                    tibia,
                    n_cuts=n_cuts,
                    max_rotation_deg=max_rotation_deg,
                    max_translation=max_translation,
                    seed=frac_seed,
                )
                self.samples.append({
                    "fragmented":   fragmented,   # (N, 3) — displaced fragments
                    "healthy":      healthy,       # (N, 3) — normalized healthy reference
                    "fragment_ids": frag_ids,      # (N,)  — fragment labels
                    "n_cuts":       n_cuts,
                })

        print(f"[Dataset {split:5s}] {len(self.samples):4d} samples "
              f"from {len(tibias)} bones × {fractures_per_bone} fractures each")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "fragmented":   torch.from_numpy(s["fragmented"]),
            "healthy":      torch.from_numpy(s["healthy"]),
            "fragment_ids": torch.from_numpy(s["fragment_ids"]),
            "n_cuts":       s["n_cuts"],
        }
