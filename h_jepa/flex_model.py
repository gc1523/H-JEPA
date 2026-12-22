"""Top-level predictor over frozen latents, for segments of any length.

Same architecture as the released level-3 predictors, with two differences: the macro-action
encoder reads the raw actions of a segment (so it works for any length), and a small head scores
how long the segment takes. By default (time_mode "ratio") scores are only trained against each
other; with time_mode "absolute" the head predicts the log of the segment's length in env steps.

The default sizes (depth 4, 8 heads, feed-forward 1024, width = latent size) are those of the
released FourRoom level 3, whose latents have 192 numbers. The released AntMaze level 3 has depth
5, 12 heads, feed-forward 1536 and width 224 on 384-number latents (config/train/ant_hjepa_l3.yaml);
pass those sizes to match it.
"""

import torch
from torch import nn

from models.encoders.seq_encoder import SequenceEncoder
from models.jepa import ProjectedPredictor
from models.module import MLP, Embedder
from models.predictors.predictors import ARPredictor

# Number of consecutive segments per training sample (the released models use 3 as well).
HISTORY = 3
# What the time head is trained to predict: "ratio", log time-scores whose differences are the log
# ratios of segment durations (no unit); "absolute", the log duration in env steps.
TIME_MODES = ("ratio", "absolute")


class SegmentPredictor(nn.Module):
    def __init__(self, embed_dim: int, action_dim: int, max_len: int, macro_dim: int = 4,
                 depth: int = 4, heads: int = 8, mlp_dim: int = 1024, dropout: float = 0.1,
                 time_shapes_code: bool = False, width: int | None = None, time_mode: str = "ratio"):
        super().__init__()
        if time_mode not in TIME_MODES:
            raise ValueError(f"time_mode must be one of {TIME_MODES}, got {time_mode!r}")
        self.config = dict(embed_dim=embed_dim, action_dim=action_dim, max_len=max_len, macro_dim=macro_dim,
                           depth=depth, heads=heads, mlp_dim=mlp_dim, dropout=dropout,
                           time_shapes_code=time_shapes_code, width=width, time_mode=time_mode)
        self.max_len = int(max_len)
        self.time_mode = time_mode
        # Whether the time loss may change the macro-action code, or only read it.
        self.time_shapes_code = time_shapes_code
        self.action_encoder = SequenceEncoder(output_dim=macro_dim, input_dim=action_dim, max_chunk=max_len)
        self.action_embed = Embedder(input_dim=macro_dim, emb_dim=embed_dim, patch_embed=False)
        self.predictor = ProjectedPredictor(
            ARPredictor(num_frames=HISTORY, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_head=64,
                        input_dim=embed_dim, hidden_dim=width or embed_dim, output_dim=embed_dim, dropout=dropout),
            MLP(input_dim=embed_dim, output_dim=embed_dim, hidden_dim=2048, norm_fn=nn.BatchNorm1d),
        )
        self.time_head = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, 1))

    def macro_actions(self, actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The (B, T, macro_dim) codes of segments of raw actions."""
        padding = torch.arange(actions.size(2), device=actions.device) >= lengths[..., None]
        return self.action_encoder(actions.masked_fill(padding[..., None], 0.0), padding)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, lengths: torch.Tensor):
        """states (B, T, D): segment starts. actions (B, T, max_len, A): each segment's actions,
        padded. lengths (B, T): actions per segment. Returns the predicted segment ends (B, T, D)
        and log time-scores (B, T)."""
        macro = self.action_embed(self.macro_actions(actions, lengths))
        time_input = macro if self.time_shapes_code else macro.detach()
        return self.predictor(states, macro), self.log_time(states, time_input)

    def log_time(self, states: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        """(..., D) start states and embedded macro-actions -> (...) log time-scores. In "ratio"
        mode only differences between scores mean anything; in "absolute" mode a score is the log
        duration in env steps."""
        return self.time_head(torch.cat([states, macro], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def _ruler_embeddings(self, ruler: torch.Tensor) -> torch.Tensor:
        """(R, D) embedded macro-actions of the (R, L, A) ruler sequences. They do not depend on
        the state, so they are computed once per ruler tensor (planning only: the weights must not change)."""
        cached = getattr(self, "_ruler_cache", None)
        if cached is not None and cached[0] is ruler:
            return cached[1]
        r, length = len(ruler), ruler.size(1)
        actions = ruler.new_zeros(r, 1, self.max_len, ruler.size(2))
        actions[:, 0, :length] = ruler
        lengths = torch.full((r, 1), length, device=ruler.device)
        rulers = self.action_embed(self.macro_actions(actions, lengths))[:, 0]
        self._ruler_cache = (ruler, rulers)
        return rulers

    @torch.no_grad()
    def durations(self, states: torch.Tensor, codes: torch.Tensor, ruler: torch.Tensor) -> torch.Tensor:
        """(N,) how many times longer than ``ruler`` the segments with these (N, macro_dim) codes
        take from the (N, D) states. ruler: (R, L, A) raw action sequences of one common length,
        scored from the same states and averaged. In "absolute" mode the predicted env steps are
        divided by the ruler's length L; its actions are not used."""
        if self.time_mode == "absolute":
            return self.log_time(states, self.action_embed(codes[:, None])[:, 0]).exp() / ruler.size(1)
        n, r = len(states), len(ruler)
        rulers = self._ruler_embeddings(ruler)                                           # (R, D)
        unit = self.log_time(states[:, None].expand(n, r, -1), rulers[None].expand(n, r, -1)).mean(1)
        # one step, as the embedder expects a time axis
        return (self.log_time(states, self.action_embed(codes[:, None])[:, 0]) - unit).exp()


def time_ratio_loss(log_score: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Squared error of log duration ratios between the segments of each sample. Adding any
    constant to a sample's log scores, i.e. changing the unit of time, leaves it unchanged."""
    target = lengths.to(log_score.dtype).log()
    error = (log_score - log_score.mean(1, keepdim=True)) - (target - target.mean(1, keepdim=True))
    return error.square().mean()


def absolute_time_loss(log_score: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Squared error of log durations in env steps. Equals time_ratio_loss plus the squared mean
    error of each sample, so the two losses are on the same scale."""
    return (log_score - lengths.to(log_score.dtype).log()).square().mean()


def time_loss(log_score: torch.Tensor, lengths: torch.Tensor, time_mode: str) -> torch.Tensor:
    """The time head's training loss for the given time_mode."""
    return absolute_time_loss(log_score, lengths) if time_mode == "absolute" else time_ratio_loss(log_score, lengths)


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


class _NoActionPooling(nn.Module):
    def forward(self, *args, **kwargs):
        raise NotImplementedError("a segment predictor encodes raw actions, not the level below's macro-actions: "
                                  "plan with action_cost_weight 0 at the level below")


def install_top_level(hierarchy, model_dir) -> SegmentPredictor:
    """Replace the top level's predictor and macro-actions with a trained SegmentPredictor.

    The encoders stay. ``model_dir`` holds model.pt and prior.pt (scripts/add_action_prior.py): the
    macro-actions the planner starts from and is clipped to, as the released models store in their queue.
    """
    from pathlib import Path
    segments, info = load_model(Path(model_dir) / "model.pt", device="cpu")
    prior = torch.load(Path(model_dir) / "prior.pt", map_location="cpu", weights_only=True)
    if prior.shape[1] != segments.config["macro_dim"]:
        raise ValueError(f"{model_dir}: prior has {prior.shape[1]} dims, model {segments.config['macro_dim']}")
    top = hierarchy.get_level(hierarchy.num_levels)
    device = next(top.parameters()).device
    segments = segments.to(device)
    # Every segment's length if the model was trained on one length only, else None.
    segments.fixed_len = info["fixed_len"] if info["mode"] == "fixed" else None
    top.predictor, top.action_embed, top.action_encoder = segments.predictor, segments.action_embed, _NoActionPooling()
    top.segment_model = segments   # for its time head and raw-action encoder
    top.action_queue_size = len(prior)
    top._buffers["latent_action_queue"] = prior.to(device)
    return segments
