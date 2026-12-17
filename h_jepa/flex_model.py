"""Top-level predictor over frozen latents, for segments of any length.

Same architecture and sizes as the released FourRoom level-3 predictor, with two differences:
the macro-action encoder reads the raw actions of a segment (so it works for any length), and a
small head scores how long the segment takes. Scores are only trained against each other.
"""

import torch
from torch import nn

from models.encoders.seq_encoder import SequenceEncoder
from models.jepa import ProjectedPredictor
from models.module import MLP, Embedder
from models.predictors.predictors import ARPredictor

# Number of consecutive segments per training sample (the released models use 3 as well).
HISTORY = 3


class SegmentPredictor(nn.Module):
    def __init__(self, embed_dim: int, action_dim: int, max_len: int, macro_dim: int = 4,
                 depth: int = 4, heads: int = 8, mlp_dim: int = 1024, dropout: float = 0.1,
                 time_shapes_code: bool = False):
        super().__init__()
        self.config = dict(embed_dim=embed_dim, action_dim=action_dim, max_len=max_len, macro_dim=macro_dim,
                           depth=depth, heads=heads, mlp_dim=mlp_dim, dropout=dropout,
                           time_shapes_code=time_shapes_code)
        self.max_len = int(max_len)
        # Whether the time loss may change the macro-action code, or only read it.
        self.time_shapes_code = time_shapes_code
        self.action_encoder = SequenceEncoder(output_dim=macro_dim, input_dim=action_dim, max_chunk=max_len)
        self.action_embed = Embedder(input_dim=macro_dim, emb_dim=embed_dim, patch_embed=False)
        self.predictor = ProjectedPredictor(
            ARPredictor(num_frames=HISTORY, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_head=64,
                        input_dim=embed_dim, hidden_dim=embed_dim, output_dim=embed_dim, dropout=dropout),
            MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=nn.BatchNorm1d),
        )
        self.time_head = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, 1))

    def forward(self, states: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor):
        """states (B, T, D): segment starts. actions (B, T, max_len, A): each segment's actions,
        padded. lengths (B, T): actions per segment. Returns the predicted segment ends (B, T, D)
        and log time-scores (B, T)."""
        padding = torch.arange(actions.size(2), device=actions.device) >= lengths[..., None]
        actions = actions.masked_fill(padding[..., None], 0.0)
        macro = self.action_embed(self.action_encoder(actions, padding))
        time_input = macro if self.time_shapes_code else macro.detach()
        return self.predictor(states, macro), self.time_head(torch.cat([states, time_input], dim=-1)).squeeze(-1)


def time_ratio_loss(log_score: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Squared error of log duration ratios between the segments of each sample. Adding any
    constant to a sample's log scores, i.e. changing the unit of time, leaves it unchanged."""
    target = lengths.to(log_score.dtype).log()
    error = (log_score - log_score.mean(1, keepdim=True)) - (target - target.mean(1, keepdim=True))
    return error.square().mean()


def segment_actions(actions: torch.Tensor, starts: torch.Tensor, max_len: int) -> torch.Tensor:
    """(..., max_len, A) actions from each start row on; rows past the end are clamped (callers
    mask everything beyond a segment's length)."""
    index = starts[..., None] + torch.arange(max_len, device=starts.device)
    return actions[index.clamp(max=actions.size(0) - 1)]


def save_model(model: SegmentPredictor, path, **info) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict(), "info": info}, path)


def load_model(path, device="cuda") -> tuple[SegmentPredictor, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = SegmentPredictor(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved["info"]
