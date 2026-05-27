import torch
import torch.nn as nn
import torch.nn.functional as F


# MiniGrid observation channel vocabularies (safe upper bounds; the local dataset's
# actual maxes are 7, 5, 2 — slightly oversized embedding tables are negligible).
NUM_OBJECTS = 11   # OBJECT_TO_IDX: unseen, empty, wall, floor, door, key, ball, box, goal, lava, agent
NUM_COLORS  = 6    # COLOR_TO_IDX:  red, green, blue, purple, yellow, grey
NUM_STATES  = 3    # STATE_TO_IDX:  open, closed, locked


class MiniGridObsEncoder(nn.Module):
    def __init__(self,
                image_shape: tuple[int, int],
                h_dim: int = 16,
                encoding_dim: int = 16,
                num_directions: int = 4,
                channel_embed_dim: int = 8,
                num_objects: int = NUM_OBJECTS,
                num_colors:  int = NUM_COLORS,
                num_states:  int = NUM_STATES,
                ):
        super().__init__()
        self.num_directions = num_directions
        self.image_shape = image_shape

        self.obj_embed   = nn.Embedding(num_objects, channel_embed_dim)
        self.color_embed = nn.Embedding(num_colors,  channel_embed_dim)
        self.state_embed = nn.Embedding(num_states,  channel_embed_dim)
        in_channels = 3 * channel_embed_dim

        h, w = image_shape
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * h * w, h_dim),
            nn.ReLU(inplace=True),
        )

        self.projection = nn.Sequential(
            nn.Linear(h_dim + num_directions, encoding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoding_dim, encoding_dim),
        )

    def forward(self, obs: dict) -> torch.Tensor:
        device = next(self.parameters()).device
        image = torch.as_tensor(obs["image"], device=device).long()
        if image.dim() == 3:
            image = image.unsqueeze(0)                                       # (B, H, W, 3)

        obj_emb = self.obj_embed(image[..., 0])                              # (B, H, W, E)
        col_emb = self.color_embed(image[..., 1])
        st_emb  = self.state_embed(image[..., 2])
        x = torch.cat([obj_emb, col_emb, st_emb], dim=-1)                    # (B, H, W, 3E)
        x = x.permute(0, 3, 1, 2)                                            # (B, 3E, H, W)

        direction = torch.as_tensor(obs["direction"], device=device).long().view(-1)
        direction_onehot = F.one_hot(direction, num_classes=self.num_directions).float()

        h = self.cnn(x)
        emb = self.projection(torch.cat([h, direction_onehot], dim=-1))
        return emb


class MiniGridObsDecoder(nn.Module):
    """Mirror of MiniGridObsEncoder: maps an encoding back to (per-channel logits, direction)."""

    def __init__(self,
                 image_shape: tuple[int, int],
                 h_dim: int = 16,
                 encoding_dim: int = 16,
                 num_directions: int = 4,
                 num_objects: int = NUM_OBJECTS,
                 num_colors:  int = NUM_COLORS,
                 num_states:  int = NUM_STATES,
                 ):
        super().__init__()
        self.image_shape = image_shape
        self.h_dim = h_dim
        self.num_directions = num_directions
        self.num_objects = num_objects
        self.num_colors  = num_colors
        self.num_states  = num_states
        h, w = image_shape

        self.projection = nn.Sequential(
            nn.Linear(encoding_dim, encoding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoding_dim, h_dim + num_directions),
        )

        out_channels = num_objects + num_colors + num_states
        self.cnn = nn.Sequential(
            nn.Linear(h_dim, 64 * h * w),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, h, w)),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, encoding: torch.Tensor) -> dict:
        """
        encoding: (B, encoding_dim) or (encoding_dim,)

        Returns dict with:
          object_logits: (B, H, W, num_objects) — logits per cell for the object channel
          color_logits:  (B, H, W, num_colors)
          state_logits:  (B, H, W, num_states)
          direction:     (B, num_directions) — logits, for cross-entropy against obs['direction']
        """
        if encoding.dim() == 1:
            encoding = encoding.unsqueeze(0)                                 # (1, encoding_dim)
        h = self.projection(encoding)                                        # (B, h_dim + num_directions)
        image_h, direction_logits = h.split([self.h_dim, self.num_directions], dim=-1)
        x = self.cnn(image_h)                                                # (B, out_channels, H, W)
        x = x.permute(0, 2, 3, 1)                                            # (B, H, W, out_channels)
        obj_logits, color_logits, state_logits = x.split(
            [self.num_objects, self.num_colors, self.num_states], dim=-1,
        )
        return {
            "object_logits": obj_logits,
            "color_logits":  color_logits,
            "state_logits":  state_logits,
            "direction":     direction_logits,
        }
