"""Train the WorldModelTransformer on encoded MiniGrid trajectories.

Loads every locally-present minigrid/* Minari dataset, encodes each episode's
observations once with a frozen pre-trained MiniGridObsEncoder, then trains
WorldModelTransformer on next-latent prediction (masked MSE). Splits 80/10/10
by episode (seeded). Per-epoch eval logs train/val loss; the final epoch also
logs test loss. Periodically renders the autoregressive rollout of a few
held-out episodes against their true observations and pushes the figure to
TensorBoard under `runs/WorldModels_runs/<run_name>/`.
"""
import argparse
import os
import re
import sys
from datetime import datetime

# Anchor everything to the project root so the script runs from any cwd and
# any invocation form (`python train_worldmodel.py`, `python WorldModels/...`,
# `python -m WorldModels.train_worldmodel`).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Must be set before importing minari so it picks up the override.
os.environ.setdefault(
    "MINARI_DATASETS_PATH",
    os.path.join(_PROJECT_ROOT, "dataset"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from AutoEncoders.modules import MiniGridObsEncoder, MiniGridObsDecoder
from dataset.data_loaders import decode_partial_obs_rgb, get_trajectory_data_loaders
from WorldModels.modules import WorldModelTransformer

OUT_DIR = "WorldModels_runs"
DEFAULT_ENCODER_CKPT = os.path.join(
    _PROJECT_ROOT,
    "runs", "AutoEncoders_runs",
    "enc64_h256_bs1024_lr0.0001_ep32_20260522-222542",
    "encoder_decoder.pt",
)


def parse_encoder_dims(ckpt_path: str) -> tuple[int, int]:
    """Extract (encoding_dim, h_dim) from a path like '.../enc32_h256_...'."""
    m = re.search(r"enc(\d+)_h(\d+)", ckpt_path)
    if not m:
        raise ValueError(
            f"can't parse encNN_hMMM_ from {ckpt_path!r} — pass --encoding-dim "
            "and --h-dim explicitly or rename the checkpoint dir."
        )
    return int(m.group(1)), int(m.group(2))


def masked_mse(predictions, targets, mask):
    """MSE averaged over valid timesteps (mask in {0, 1})."""
    per_step = (predictions - targets).pow(2).mean(dim=-1)   # (B, L)
    denom = mask.sum().clamp(min=1.0)
    return (per_step * mask).sum() / denom


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    n_batches = 0
    for batch in loader:
        state_encodings = batch["state_encodings"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        predictions = model(state_encodings[:, :-1], actions)
        targets = state_encodings[:, 1:]
        total += masked_mse(predictions, targets, mask).item()
        n_batches += 1
    return total / max(n_batches, 1)


@torch.no_grad()
def rollout(model, s0, actions, device):
    """Autoregressive: given true s_0 and the full action sequence, predict
    s_1..s_L (the model only ever sees its own predictions after t=0).
    Returns (L, D) on CPU."""
    model.eval()
    L = actions.shape[0]
    D = s0.shape[0]
    history = s0.view(1, 1, D).to(device)
    actions_dev = actions.view(1, L).to(device)
    pred_states = torch.empty(L, D)
    for t in range(L):
        pred = model(history, actions_dev[:, : t + 1])  # (1, t+1, D)
        next_state = pred[:, -1:, :]                    # (1, 1, D)
        pred_states[t] = next_state.squeeze(0).squeeze(0).cpu()
        history = torch.cat([history, next_state], dim=1)
    return pred_states


@torch.no_grad()
def _decode_obs(decoder, latents, device):
    """latents: (T, D) -> dict of CPU tensors
        image:     (T, H, W, 3) int64 categorical argmax
        direction: (T,)         int64 categorical argmax"""
    out = decoder(latents.to(device))
    img = torch.stack(
        [
            out["object_logits"].argmax(-1),
            out["color_logits"].argmax(-1),
            out["state_logits"].argmax(-1),
        ],
        dim=-1,
    ).cpu()
    direction = out["direction"].argmax(-1).cpu()
    return {"image": img, "direction": direction}


def visualize_trajectories(
    model, decoder, viz_episodes, path, writer, step, device, max_frames=48
):
    """Render rollout vs ground truth for a handful of held-out episodes."""
    K = len(viz_episodes)
    if K == 0:
        return
    clipped_T = [min(ep["actions"].shape[0] + 1, max_frames) for ep in viz_episodes]
    T_max = max(clipped_T)

    fig, axes = plt.subplots(
        2 * K, T_max, figsize=(1.4 * T_max, 2.0 * K + 0.6), squeeze=False
    )

    for k, ep in enumerate(viz_episodes):
        T = clipped_T[k]
        s0 = ep["state_encodings"][0]
        pred_states = rollout(model, s0, ep["actions"], device)              # (L, D)
        all_pred = torch.cat([s0.unsqueeze(0), pred_states], dim=0)          # (L+1, D)
        decoded = _decode_obs(decoder, all_pred[:T], device)

        true_img = ep["image"][:T].numpy().astype(np.uint8)
        true_dir = ep["direction"][:T].numpy()
        pred_img = decoded["image"].numpy().astype(np.uint8)
        pred_dir = decoded["direction"].numpy()

        for t in range(T):
            ax_true = axes[2 * k, t]
            ax_pred = axes[2 * k + 1, t]
            ax_true.imshow(decode_partial_obs_rgb(true_img[t]))
            ax_pred.imshow(decode_partial_obs_rgb(pred_img[t]))
            for ax in (ax_true, ax_pred):
                ax.set_xticks([]); ax.set_yticks([])
            ax_true.set_title(f"t={t} d={true_dir[t]}", fontsize=7)
            ax_pred.set_title(f"t={t} d={pred_dir[t]}", fontsize=7)
        for t in range(T, T_max):
            axes[2 * k, t].axis("off")
            axes[2 * k + 1, t].axis("off")
        axes[2 * k, 0].set_ylabel(f"ep{k}\ntrue", fontsize=8)
        axes[2 * k + 1, 0].set_ylabel(f"ep{k}\npred", fontsize=8)

    fig.suptitle(
        f"world-model rollout @ step {step}: each pair of rows is one held-out "
        f"episode (top=true obs, bottom=decoded autoregressive prediction; "
        f"frame 0 matches because rollout starts from true s_0)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    if writer is not None:
        writer.add_figure("rollout", fig, step)
    plt.close(fig)
    print(f"saved {path}")


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder-ckpt", default=DEFAULT_ENCODER_CKPT)
    parser.add_argument("--num-epochs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="episodes per batch (not observations)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num-actions", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-viz-episodes", type=int, default=3)
    parser.add_argument("--visualize-every", type=int, default=4,
                        help="render rollout figure every N epochs (last epoch always rendered)")
    parser.add_argument("--viz-max-frames", type=int, default=48,
                        help="cap visualization width at this many timesteps")
    parser.add_argument("--encoder-batch-size", type=int, default=1024,
                        help="batch size for the one-shot pre-encoding pass")
    args = parser.parse_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device: {device}")
    print(f"args: {vars(args)}")

    encoding_dim, h_dim = parse_encoder_dims(args.encoder_ckpt)
    print(f"loading encoder/decoder (encoding_dim={encoding_dim}, h_dim={h_dim})")
    encoder = MiniGridObsEncoder(image_shape=(7, 7), h_dim=h_dim, encoding_dim=encoding_dim).to(device)
    decoder = MiniGridObsDecoder(image_shape=(7, 7), h_dim=h_dim, encoding_dim=encoding_dim).to(device)
    ckpt = torch.load(args.encoder_ckpt, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    for p in encoder.parameters():
        p.requires_grad = False
    for p in decoder.parameters():
        p.requires_grad = False
    encoder.eval()
    decoder.eval()

    train_loader, val_loader, test_loader = get_trajectory_data_loaders(
        encoder,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=8,
        encoder_batch_size=args.encoder_batch_size,
    )

    model = WorldModelTransformer(
        encoding_dim=encoding_dim,
        num_actions=args.num_actions,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = (
        f"wm_L{args.num_layers}_H{args.num_heads}_ff{args.ff_dim}"
        f"_lr{args.lr:g}_bs{args.batch_size}_ep{args.num_epochs}_{timestamp}"
    )
    run_dir = os.path.join(_PROJECT_ROOT, "runs", OUT_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=run_dir)
    print(f"run dir: {run_dir}")

    # Pre-pick viz episodes from the val set: the underlying dataset still
    # holds raw image/direction alongside the encoded latents, so we just
    # index in directly (val_loader has shuffle=False, so [:n_viz] is stable).
    n_viz = min(args.num_viz_episodes, len(val_loader.dataset))
    viz_episodes = [val_loader.dataset[i] for i in range(n_viz)]

    for epoch in range(args.num_epochs):
        model.train()
        sum_loss = 0.0
        n_batches = 0
        batch_iter = tqdm(
            train_loader,
            desc=f"epoch {epoch + 1}/{args.num_epochs}",
            leave=False,
        )
        for batch in batch_iter:
            state_encodings = batch["state_encodings"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            predictions = model(state_encodings[:, :-1], actions)
            targets = state_encodings[:, 1:]
            loss = masked_mse(predictions, targets, mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sum_loss += loss.item()
            n_batches += 1
            batch_iter.set_postfix(loss=f"{sum_loss / n_batches:.5f}")

        train_loss = sum_loss / max(n_batches, 1)
        val_loss = evaluate(model, val_loader, device)
        step = epoch + 1
        writer.add_scalar("loss/wm_train", train_loss, step)
        writer.add_scalar("loss/wm_val", val_loss, step)
        print(f"epoch {step:2d}: train {train_loss:.5f}  val {val_loss:.5f}")

        if step % args.visualize_every == 0 or step == args.num_epochs:
            visualize_trajectories(
                model, decoder, viz_episodes,
                path=os.path.join(run_dir, f"rollout_{step}.png"),
                writer=writer, step=step, device=device,
                max_frames=args.viz_max_frames,
            )

    test_loss = evaluate(model, test_loader, device)
    writer.add_scalar("loss/wm_test", test_loss, args.num_epochs)
    print(f"final test loss: {test_loss:.5f}")

    model_path = os.path.join(run_dir, "world_model.pt")
    torch.save(
        {
            "world_model": model.state_dict(),
            "encoder_ckpt": args.encoder_ckpt,
            "encoding_dim": encoding_dim,
            "h_dim": h_dim,
            "config": vars(args),
        },
        model_path,
    )
    print(f"saved {model_path}")

    writer.close()
    return val_loss


if __name__ == "__main__":
    # Sweep + final combo test. Walks each of num_heads / num_layers / ff_dim
    # one at a time around BASELINE; afterwards picks the best value on each
    # axis by final val loss and runs ONE more "combo" config that applies all
    # three picks together — to check whether per-axis wins actually compose.
    #
    # Each SWEEPS entry is an override-dict applied on top of argparse
    # defaults; only listed keys get overridden, and each combo gets its own
    # runs/WorldModels_runs/<run_name>/ so TB shows them side-by-side.
    #
    # Baseline is the best config from the previous (num_layers, ff_dim, lr)
    # cartesian sweep: runs/WorldModels_runs/wm_L4_H4_ff256_lr0.001_ep32_20260523-014542.
    # num_heads must divide encoding_dim (64 for the default ckpt) and does
    # NOT change parameter count.
    BASELINE = {"num_layers": 4, "ff_dim": 256, "lr": 1e-3}

    SWEEPS: list[dict] = [
        BASELINE,
        # num_heads axis (argparse default 4 = baseline; param count unchanged)
        {**BASELINE, "num_heads": 1},
        {**BASELINE, "num_heads": 2},
        {**BASELINE, "num_heads": 8},
        {**BASELINE, "num_heads": 16},
        # num_layers axis (depth → param count)
        {**BASELINE, "num_layers": 1},
        {**BASELINE, "num_layers": 2},
        {**BASELINE, "num_layers": 6},
        {**BASELINE, "num_layers": 8},
        # ff_dim axis (FFN width → param count)
        {**BASELINE, "ff_dim": 64},
        {**BASELINE, "ff_dim": 128},
        {**BASELINE, "ff_dim": 512},
        {**BASELINE, "ff_dim": 1024},
    ]

    SWEPT_AXES = ("num_heads", "num_layers", "ff_dim")
    # Per-axis baseline value: from BASELINE if listed, else the argparse default.
    AXIS_BASELINE = {"num_heads": 4, "num_layers": 4, "ff_dim": 256}

    def _cli_for(cfg: dict) -> list[str]:
        return [
            arg
            for k, v in cfg.items()
            for arg in (f"--{k.replace('_', '-')}", str(v))
        ]

    results: list[tuple[dict, float]] = []
    for cfg in SWEEPS:
        val_loss = main(_cli_for(cfg))
        results.append((cfg, val_loss))

    # Each non-baseline SWEEPS entry varies exactly one axis. BASELINE itself
    # is a valid candidate for every axis (it tests the axis-baseline value).
    best_per_axis: dict = {}
    print("\n=== per-axis bests (by final val loss) ===")
    for axis in SWEPT_AXES:
        candidates = [
            (cfg.get(axis, AXIS_BASELINE[axis]), vl)
            for cfg, vl in results
            if (set(cfg.keys()) - set(BASELINE.keys())) <= {axis}
        ]
        v_best, vl_best = min(candidates, key=lambda r: r[1])
        best_per_axis[axis] = v_best
        print(f"  {axis}: {v_best}  (val {vl_best:.5f})")

    if all(best_per_axis[a] == AXIS_BASELINE[a] for a in SWEPT_AXES):
        print("\nbest combo equals baseline on every axis; skipping combo run")
    else:
        combo = {**BASELINE, **best_per_axis}
        print(f"\n=== final combo run: {combo} ===")
        main(_cli_for(combo))
