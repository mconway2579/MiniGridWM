import torch
import torch.nn as nn
import torch.nn.functional as F


class WorldModelTransformer(nn.Module):
    def __init__(
        self,
        encoding_dim: int = 16,
        num_actions: int = 7,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoding_dim = encoding_dim

        self.action_embedding = nn.Embedding(num_actions, encoding_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=encoding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(encoding_dim)
        self.head = nn.Linear(encoding_dim, encoding_dim)

    def forward(self, state_encodings: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        state_encodings: (B, T, encoding_dim) — encoded observations s_0..s_{T-1}
        actions:         (B, T)               — action a_t taken from state s_t

        Token sequence (length 2T): s_0, a_0, s_1, a_1, ..., s_{T-1}, a_{T-1}.
        Returns (B, T, encoding_dim): output[:, t] = prediction of s_{t+1} read off
        the action-token position 2t+1 (so it has seen s_t and a_t but no future tokens).
        """
        B, T, D = state_encodings.shape                                              # state_encodings: (B, T, D); actions: (B, T)
        action_emb = self.action_embedding(actions)                                  # (B, T, D)
        tokens = torch.stack([state_encodings, action_emb], dim=2).reshape(B, 2 * T, D)  # interleave -> (B, 2T, D)

        L = 2 * T
        pos = torch.arange(L, device=tokens.device, dtype=tokens.dtype).unsqueeze(1)         # (L, 1)
        inv_freq = 10000.0 ** (-2.0 * torch.arange(D // 2, device=tokens.device, dtype=tokens.dtype) / D)  # (D/2,)
        angles = pos * inv_freq                                                              # (L, D/2)
        pe = torch.empty(L, D, device=tokens.device, dtype=tokens.dtype)                     # (L, D)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        tokens = tokens + pe                                                                 # (B, 2T, D)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(2 * T).to(tokens.device)  # (2T, 2T)
        h = self.transformer(tokens, mask=causal_mask, is_causal=True)               # (B, 2T, D)
        attended_actions = h[:, 1::2]                                 # action-token outputs -> (B, T, D)
        pred_state_encodings = self.head(self.norm(attended_actions))                # LayerNorm then linear -> (B, T, D)
        return pred_state_encodings

    def get_loss(self, state_encodings: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        state_encodings: (B, T+1, encoding_dim) — s_0..s_T
        actions:         (B, T)                 — a_0..a_{T-1}

        Mean-squared error between predicted s_{t+1} and actual s_{t+1} for t=0..T-1.
        """
        predictions = self(state_encodings[:, :-1], actions)                         # (B, T, D)
        targets = state_encodings[:, 1:]                                             # (B, T, D)
        return F.mse_loss(predictions, targets)                                      # scalar
