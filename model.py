"""Decision Transformer (Chen et al., 2021) with an optional regime embedding.

Each timestep contributes three tokens: return-to-go, state, action. A causal
transformer reads the interleaved sequence and the action at step t is
predicted from the output at the state token of step t, so it sees R_<=t,
s_<=t and a_<t only. If n_regimes > 0, a learned regime embedding is added to
all three tokens of each step.

With see_actions=False the model gets no information about its own past
positions: action tokens are a constant and the last state column (the
current position) is zeroed. This tests whether the policy is just copying
its previous action.
"""

import torch
from torch import nn


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        state_dim,
        n_actions=3,
        n_regimes=0,
        context=24,
        d_model=64,
        n_layers=2,
        n_heads=4,
        dropout=0.1,
        see_actions=True,
    ):
        super().__init__()
        self.see_actions = see_actions
        self.embed_rtg = nn.Linear(1, d_model)
        self.embed_state = nn.Linear(state_dim, d_model)
        self.embed_action = nn.Embedding(n_actions, d_model)
        self.embed_time = nn.Embedding(context, d_model)
        self.embed_regime = nn.Embedding(n_regimes, d_model) if n_regimes else None
        self.norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, n_actions)

    def forward(self, rtg, states, actions, regimes=None):
        """rtg (B,T), states (B,T,F), actions (B,T) long, regimes (B,T) long.
        Returns action logits (B,T,n_actions). actions[:, t] is never used to
        predict step t, so any placeholder works for the current step."""
        B, T = actions.shape
        if not self.see_actions:
            actions = torch.zeros_like(actions)
            states = torch.cat([states[..., :-1], torch.zeros_like(states[..., -1:])], -1)
        step = self.embed_time(torch.arange(T, device=actions.device))
        if self.embed_regime is not None:
            step = step + self.embed_regime(regimes)
        tokens = torch.stack(
            [
                self.embed_rtg(rtg.unsqueeze(-1)) + step,
                self.embed_state(states) + step,
                self.embed_action(actions) + step,
            ],
            dim=2,
        )
        tokens = self.norm(tokens.reshape(B, 3 * T, -1))
        mask = nn.Transformer.generate_square_subsequent_mask(3 * T, device=actions.device)
        h = self.transformer(tokens, mask=mask, is_causal=True)
        return self.head(h[:, 1::3])
