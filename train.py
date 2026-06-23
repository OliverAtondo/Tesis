"""
Training script for the PointNet-based bone reconstruction model.

Usage:
    python train.py                          # default hyperparameters
    python train.py --epochs 300 --n_points 1024
"""
import os
import json
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BoneFractureDataset
from src.model   import BoneReconstructionNet
from src.losses  import point_mse, chamfer_distance


def _make_loader(split, args):
    ds = BoneFractureDataset(
        n_bones=args.n_bones,
        fractures_per_bone=args.fractures_per_bone,
        n_points=args.n_points,
        split=split,
        train_ratio=args.train_ratio,
        max_rotation_deg=args.max_rotation,
        max_translation=args.max_translation,
        seed=args.seed,
    )
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(split == "train"),
        num_workers=0,
        pin_memory=False,
    )


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        frag    = batch["fragmented"].to(device)
        healthy = batch["healthy"].to(device)

        optimizer.zero_grad()
        pred = model(frag)
        # MSE punto a punto: explotamos las correspondencias exactas del dato
        # sintético. Chamfer no sirve aquí — el modelo colapsa puntos al centro.
        loss = point_mse(pred, healthy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total += loss.item()
        n     += 1
    return total / n


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        frag    = batch["fragmented"].to(device)
        healthy = batch["healthy"].to(device)
        pred    = model(frag)
        total  += chamfer_distance(pred, healthy).item()
        n      += 1
    return total / n


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    device = (
        torch.device("cuda")  if torch.cuda.is_available()          else
        torch.device("mps")   if torch.backends.mps.is_available()  else
        torch.device("cpu")
    )
    print(f"Device : {device}")

    print("\nBuilding datasets …")
    train_loader = _make_loader("train", args)
    val_loader   = _make_loader("val",   args)

    model = BoneReconstructionNet(dropout=args.dropout).to(device)
    n_params = model.count_parameters()
    print(f"Model  : {n_params:,} parameters  ({model.model_size_mb():.2f} MB float32)\n")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    history    = {"train_loss": [], "val_loss": [], "lr": []}
    best_val   = float("inf")
    best_path  = os.path.join(args.output_dir, "best_model.pt")

    header = f"{'Epoch':>6}  {'Train MSE':>10}  {'Val CD':>10}  {'LR':>9}"
    print(header)
    print("-" * len(header))

    for epoch in tqdm(range(1, args.epochs + 1), desc="Training", unit="epoch"):
        tr_loss  = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate(model, val_loader, device)
        scheduler.step()

        lr = scheduler.get_last_lr()[0]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(lr)

        if epoch % max(1, args.epochs // 20) == 0 or epoch == 1:
            tqdm.write(f"{epoch:6d}  {tr_loss:10.6f}  {val_loss:10.6f}  {lr:9.2e}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "val_loss": val_loss, "args": vars(args)},
                best_path,
            )

    # Save final weights + history
    torch.save(model.state_dict(), os.path.join(args.output_dir, "final_model.pt"))
    with open(os.path.join(args.output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete.  Best val CD = {best_val:.6f}")
    print(f"Best model saved → {best_path}")
    return history, best_val


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train bone reconstruction PointNet")
    p.add_argument("--n_bones",            type=int,   default=50)
    p.add_argument("--fractures_per_bone", type=int,   default=10)
    p.add_argument("--n_points",           type=int,   default=512)
    p.add_argument("--epochs",             type=int,   default=100)
    p.add_argument("--batch_size",         type=int,   default=16)
    p.add_argument("--lr",                 type=float, default=1e-4)
    p.add_argument("--dropout",            type=float, default=0.3)
    p.add_argument("--max_rotation",       type=float, default=45.0,
                   help="Max fragment rotation (degrees)")
    p.add_argument("--max_translation",    type=float, default=0.15,
                   help="Max fragment translation (normalized units)")
    p.add_argument("--train_ratio",        type=float, default=0.80)
    p.add_argument("--seed",               type=int,   default=42)
    p.add_argument("--output_dir",         type=str,   default="outputs")
    main(p.parse_args())
