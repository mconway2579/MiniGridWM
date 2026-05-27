import os
import sys
from datetime import datetime

# Anchor everything to the project root so the script runs from any cwd and
# any invocation form (`python train_encoder.py`, `python AutoEncoders/...`,
# `python -m AutoEncoders.train_encoder`).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.data_loaders import get_transition_data_loaders, decode_partial_obs_rgb
from AutoEncoders.modules import MiniGridObsEncoder, MiniGridObsDecoder

OUT_DIR = "AutoEncoders_runs"


def visualize(encoder, decoder, loader, n=8, path="reconstruction.png",
              writer=None, step=None):
    encoder.eval()
    decoder.eval()
    batch = next(iter(loader))
    img = batch["image"][:n]            # uint8 (n, 7, 7, 3) on CPU
    direction = batch["direction"][:n]  # int64 (n,) on CPU
    with torch.no_grad():
        z = encoder({"image": img, "direction": direction})         # (n, encoding_dim)
        out = decoder(z)
        pred_obj   = out["object_logits"].argmax(dim=-1)            # (n, H, W) ints
        pred_color = out["color_logits"].argmax(dim=-1)
        pred_state = out["state_logits"].argmax(dim=-1)
        pred_img = torch.stack([pred_obj, pred_color, pred_state], dim=-1).cpu().numpy().astype(np.uint8)
        pred_dir_probs = torch.softmax(out["direction"], dim=-1).cpu().numpy()

    true_img = img.numpy().astype(np.uint8)
    true_dir = direction.numpy()

    fig, axes = plt.subplots(4, n, figsize=(2 * n, 7.5))
    for j in range(n):
        axes[0, j].imshow(decode_partial_obs_rgb(true_img[j]))
        axes[0, j].set_title("true image", fontsize=9)
        axes[0, j].axis("off")

        axes[1, j].imshow(decode_partial_obs_rgb(pred_img[j]))
        axes[1, j].set_title("decoded image", fontsize=9)
        axes[1, j].axis("off")

        true_onehot = np.zeros(4)
        true_onehot[true_dir[j]] = 1.0
        axes[2, j].bar(range(4), true_onehot, color="C0")
        axes[2, j].set_ylim(0, 1.05)
        axes[2, j].set_xticks(range(4))
        axes[2, j].set_title(f"true dir={true_dir[j]}", fontsize=9)

        axes[3, j].bar(range(4), pred_dir_probs[j], color="C1")
        axes[3, j].set_ylim(0, 1.05)
        axes[3, j].set_xticks(range(4))
        axes[3, j].set_title(f"decoded dir={pred_dir_probs[j].argmax()}", fontsize=9)

    fig.suptitle("encoder/decoder reconstruction (rows: true img / decoded img / true dir / decoded dir)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    if writer is not None:
        writer.add_figure("reconstruction", fig, step)
    plt.close(fig)
    print(f"saved {path}")


def _image_ce(out: dict, img: torch.Tensor) -> torch.Tensor:
    """Sum of per-channel cross-entropies over the three categorical image channels.
    img: (B, H, W, 3) int64 indices. out: decoder dict with *_logits (B, H, W, C)."""
    obj   = F.cross_entropy(out["object_logits"].permute(0, 3, 1, 2),  img[..., 0])
    color = F.cross_entropy(out["color_logits"].permute(0, 3, 1, 2),   img[..., 1])
    state = F.cross_entropy(out["state_logits"].permute(0, 3, 1, 2),   img[..., 2])
    return obj + color + state


@torch.no_grad()
def evaluate(encoder, decoder, loader):
    encoder.eval()
    decoder.eval()
    device = next(encoder.parameters()).device
    sum_img = sum_dir = 0.0
    n_batches = 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True).long()
        direction = batch["direction"].to(device, non_blocking=True)
        z = encoder({"image": img, "direction": direction})
        out = decoder(z)
        sum_img += _image_ce(out, img).item()
        sum_dir += F.cross_entropy(out["direction"], direction).item()
        n_batches += 1
    return sum_img / n_batches, sum_dir / n_batches


def main(encoding_dim: int = 32, h_dim: int = 256, lr: float = 3e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}  (encoding_dim={encoding_dim}, h_dim={h_dim}, lr={lr:g})")

    num_epochs = 32
    batch_size = 1024
    visualize_steps = 8   # epochs between reconstruction snapshots
    num_workers = 16

    train_loader, val_loader = get_transition_data_loaders(batch_size=batch_size, num_workers=num_workers)

    encoder = MiniGridObsEncoder(image_shape=(7, 7), h_dim=h_dim, encoding_dim=encoding_dim).to(device)
    decoder = MiniGridObsDecoder(image_shape=(7, 7), h_dim=h_dim, encoding_dim=encoding_dim).to(device)
    optimizer = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=lr,
    )

    run_name = f"enc{encoding_dim}_h{h_dim}_bs{batch_size}_lr{lr:g}_ep{num_epochs}"
    run_dir = os.path.join(_PROJECT_ROOT, "runs", OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=run_dir)
    print(f"run dir: {run_dir}")

    for epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        sum_img = sum_dir = 0.0
        n_batches = 0
        batch_iter = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{num_epochs}",
            leave=False,
        )
        for batch in batch_iter:
            img = batch["image"].to(device, non_blocking=True).long()     # int (B, 7, 7, 3) indices
            direction = batch["direction"].to(device, non_blocking=True)  # int64 (B,)

            z = encoder({"image": img, "direction": direction})  # (B, encoding_dim)
            out = decoder(z)                                     # {object_logits, color_logits, state_logits, direction}

            img_loss = _image_ce(out, img)
            dir_loss = F.cross_entropy(out["direction"], direction)
            loss = img_loss + dir_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sum_img += img_loss.item()
            sum_dir += dir_loss.item()
            n_batches += 1
            batch_iter.set_postfix(
                img_ce=f"{sum_img / n_batches:.4f}",
                dir_ce=f"{sum_dir / n_batches:.4f}",
            )

        train_img = sum_img / n_batches
        train_dir = sum_dir / n_batches
        val_img_avg_loss, val_dir_avg_loss = evaluate(encoder, decoder, val_loader)

        step = epoch + 1
        writer.add_scalar("loss/img_ce/train", train_img, step)
        writer.add_scalar("loss/img_ce/val", val_img_avg_loss, step)
        writer.add_scalar("loss/dir_ce/train", train_dir, step)
        writer.add_scalar("loss/dir_ce/val", val_dir_avg_loss, step)

        print(
            f"epoch {step:2d}: "
            f"img_ce train {train_img:.4f} val {val_img_avg_loss:.4f}  "
            f"dir_ce train {train_dir:.4f} val {val_dir_avg_loss:.4f}"
        )

        if step % visualize_steps == 0 or step == num_epochs:
            visualize(
                encoder, decoder, val_loader,
                n=8, path=os.path.join(run_dir, f"reconstruction_{step}.png"),
                writer=writer, step=step,
            )

    model_path = os.path.join(run_dir, "encoder_decoder.pt")
    torch.save(
        {"encoder": encoder.state_dict(), "decoder": decoder.state_dict()},
        model_path,
    )
    print(f"saved {model_path}")

    writer.close()


if __name__ == "__main__":
    # Grid search: full 32-epoch runs of every (encoding_dim, h_dim, lr) combo. Each
    # combination gets its own runs/AutoEncoders_runs/<run_name>/ via the existing run_name
    # templating, so TB will show all of them side-by-side.
    for encoding_dim in (32, 64):
        for h_dim in (128, 256, 512):
            for lr in (1e-2, 1e-4):
                main(encoding_dim=encoding_dim, h_dim=h_dim, lr=lr)
