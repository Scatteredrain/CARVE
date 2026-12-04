"""CARVE: Cross-slice Anisotropic Reallocation of Visual Evidence.

Training-free anisotropic 2.5D token reallocation for 3D medical VLMs.
This module implements the paper pipeline against the carve
``SelectorContext`` / ``SelectorOutput`` contract.

Design principles:
  F1  blind scaling saturates      -> reallocation, not uniform pruning
  F2  in-plane res > slice count    -> depth compressed hard, in-plane preserved
  F3  slice redundancy is structured-> segment at anatomical transitions

Pipeline:
  Stage 1  Depth redundancy profiling & adaptive windowing
  Stage 2  Anisotropic budget allocation (change + residual + coverage; no
           cross-slice attention)
  Stage 3  Context branch: representative slices + multi-granular in-plane
           quadtree merge (attention used only in-plane)
  Stage 4  Detail branch: slice-normalized residual, boundary-decoupled, NMS
  Stage 5  Position-preserving local merge (fold dropped tokens into nearest
           same-window anchor)

All similarity / merge computations are done in the RAW (ViT) feature space,
because the framework re-projects ``compressed_raw_features`` through the
``mm_projector`` before the LLM.  The output row order must match
``torch.where(selected_mask)[0]`` ascending.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import torch

from .base import SelectorContext, SelectorOutput
from .common import l2_normalize, make_meta, mask_from_indices, normalize_scores, target_tokens


@dataclass(frozen=True)
class CARVEConfig:
    # --- detail budget ---
    rho: float = 0.25
    # --- Stage 1 adaptive windowing ---
    tau: float = 1.0
    L_min: int = 2
    L_max: int = 8
    delta: int = 1
    uniform_S: int = 4  # fallback segments for near-uniform volumes
    # --- Stage 2 budget weights ---
    b1: float = 1.0
    b2: float = 1.0
    b3: float = 0.5
    beta_temp: float = 4.0
    K_min: int = 1
    # When True, drop the b3*log1p(window_size) term from the budget so
    # allocation is driven purely by change and residual information instead of
    # window size.
    drop_size_term: bool = False
    # When True, disable pinning the first/last slice on transition-tagged
    # windows in _pick_representative_slices and _pick_slices_query_coverage.
    # The transition label is still computed and stored in meta, but no longer
    # alters selection.
    drop_transition_pin: bool = False
    # --- Stage 3 quadtree ---
    target_tokens_per_slice: int = 32
    theta_merge: float = 0.1
    att_w: float = 1.0
    # --- Stage 4 detail ---
    gamma_q: float = 0.9
    eta: float = 0.6
    boundary_down: float = 0.3
    nms_r: int = 2
    # --- Stage 5 local merge ---
    kappa: int = 2
    weighted_merge: bool = True
    merge_tau: float = 0.1
    # Similarity basis for the weighted merge aggregation (Stage 5 / _assemble):
    # "feature" = raw ViT cosine (default);
    # "attn_key" = MedPruner-style attention-key cosine, requires attn_key in the
    # attention summary (falls back to feature cosine if unavailable/misaligned).
    # Aggregation always uses raw ViT features regardless of this basis.
    merge_basis: str = "feature"
    # --- optional query-aware detail rerank ---
    zeta: float = 0.0
    # --- attention (in-plane only) ---
    use_attention: bool = True
    # --- window-type residual-density threshold (quantile) ---
    high_residual_q: float = 0.6
    # --- query-guided anisotropy (all gated by use_query_guidance) ---
    # When off (default), window budget and slice selection follow the
    # feature-only path. When on AND a valid query embedding is present (same
    # d_llm as mm_features), query relevance drives window-budget allocation and
    # within-window slice selection; in-plane token selection stays query-agnostic.
    use_query_guidance: bool = False
    q_pool: str = "topk_mean"  # per-slice qrel pooling: "max" | "topk_mean"
    q_topk: int = 8
    w_qrel: float = 1.0  # weight of query relevance in slice/window score
    w_change: float = 1.0  # weight of feature change/residual in slice/window score
    window_agg: str = "q90"  # window change aggregation: "max" | "q90" | "mean"
    slice_coverage: float = 0.5  # farthest-point spread weight in slice picking
    min_skip_ratio: float = 0.0  # optional cap so m <= (1-min_skip_ratio)*n (0=off)
    # --- soft continuous allocation (carve_soft; all gated by use_soft_alloc) ---
    # When off (default), Stage-2 budget and Stage-3 slice picking follow the
    # feature-only path. When on, a continuous per-slice importance
    # profile rho(z) (change + edge-debiased residual, min-max bounded with a floor)
    # drives window budget, and per-window slice count m is set by cumulative change
    # (decoupled from budget), giving controlled anisotropy with a coverage floor.
    # Purely feature-based -- no query. Window *types* are ignored on this path.
    use_soft_alloc: bool = False
    soft_rho_min: float = 0.25  # coverage floor for rho(z) in [0,1] (lower => more fluctuation)
    soft_w_change: float = 1.0  # weight of inter-slice change in rho
    soft_w_res: float = 0.5  # weight of edge-debiased residual in rho
    soft_temp: float = 1.0  # budget softmax temperature over per-window sum(rho)
    soft_coverage: float = 0.5  # farthest-point spread weight in soft slice picking
    soft_res_edge_debias: bool = True  # clamp cross-slice z-scored residual to curb end-slice inflation
    # --- ablation flags (paper Stage-1 / Stage-5 component removal) ---
    # force_uniform_windows: replace adaptive mu+tau*sigma windowing with equal-size
    #   windows (Stage-1 ablation). disable_merge: drop unselected tokens instead of
    #   folding them into an anchor (Stage-5 "fold vs drop"). merge_ignore_window:
    #   fold into the nearest anchor regardless of window (Stage-5 anatomy-confinement).
    force_uniform_windows: bool = False
    disable_merge: bool = False
    merge_ignore_window: bool = False
    # force_grid_ctx: Stage-3 ablation -- replace the multi-granular budgeted
    #   quadtree with a fixed uniform grid partition (rows*cols <= slice budget),
    #   keeping rep picking and folding unchanged.
    force_grid_ctx: bool = False
    # detail_att_w: fuse attention saliency into the Stage-4 detail/focal branch.
    #   0.0 (default) => detail scores purely on residual (original behavior).
    #   >0 => score = minmax(res) + detail_att_w * minmax(column_score) before the
    #   gamma_q gate, so the focal branch prefers salient, high-fluctuation regions.
    detail_att_w: float = 0.0


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------
def _build_grid_index(coords: torch.Tensor) -> tuple[int, int, int, torch.Tensor]:
    """Return (T, H, W, grid[z,y,x]=token_idx) with -1 for missing cells."""
    device = coords.device
    T = int(coords[:, 0].max().item()) + 1
    H = int(coords[:, 1].max().item()) + 1
    W = int(coords[:, 2].max().item()) + 1
    grid = torch.full((T, H, W), -1, dtype=torch.long, device=device)
    grid[coords[:, 0], coords[:, 1], coords[:, 2]] = torch.arange(
        coords.shape[0], dtype=torch.long, device=device
    )
    return T, H, W, grid


# ---------------------------------------------------------------------------
# Query relevance (d_llm space vs mm_features)
# ---------------------------------------------------------------------------
def _token_query_relevance(
    mm_features: torch.Tensor | None, query: torch.Tensor | None
) -> torch.Tensor | None:
    """token_qrel[i] = max_j cos(mm_features[i], query[j]); None if unusable.

    Both sides live in d_llm (post-projector visual tokens vs LLM input-embedded
    question tokens). Rows of ``query`` that are all-zero (padding) are dropped.
    Returns a [N] tensor in [-1, 1] or None on dim mismatch / empty query.
    """
    if mm_features is None or query is None:
        return None
    if query.dim() == 1:
        query = query.reshape(1, -1)
    if query.dim() != 2 or mm_features.dim() != 2:
        return None
    if int(query.shape[1]) != int(mm_features.shape[1]):
        return None
    q = query.float()
    row_norm = q.norm(dim=1)
    q = q[row_norm > 1e-8]
    if int(q.shape[0]) == 0:
        return None
    qn = l2_normalize(q)
    fn = l2_normalize(mm_features.float())
    sim = fn @ qn.T  # [N, L_q]
    return sim.max(dim=1).values


def _slice_query_relevance(
    token_qrel: torch.Tensor, coords_z: torch.Tensor, zs: int, ze: int, cfg: CARVEConfig
) -> float:
    """Pool token-level query relevance to a single-slice scalar (max/topk-mean)."""
    m = (coords_z >= zs) & (coords_z < ze)
    vals = token_qrel[m]
    if int(vals.numel()) == 0:
        return 0.0
    if cfg.q_pool == "max":
        return float(vals.max())
    k = min(int(cfg.q_topk), int(vals.numel()))
    top = torch.topk(vals, k=k).values
    return float(top.mean())


def _zscore(values: list[float]) -> torch.Tensor:
    t = torch.tensor(values, dtype=torch.float32)
    if int(t.numel()) <= 1:
        return torch.zeros_like(t)
    mu = float(t.mean())
    sd = float(t.std())
    if sd < 1e-8:
        return torch.zeros_like(t)
    return (t - mu) / sd


def _minmax01(t: torch.Tensor) -> torch.Tensor:
    """Min-max scale to [0,1]; all-equal -> zeros (bounded, no domination)."""
    if int(t.numel()) == 0:
        return t
    lo = float(t.min())
    hi = float(t.max())
    if (hi - lo) < 1e-8:
        return torch.zeros_like(t)
    return (t - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# carve_soft: continuous per-slice importance + soft allocation (feature-only)
# ---------------------------------------------------------------------------
def _slice_importance_profile(
    g: torch.Tensor, res: torch.Tensor, coords_z: torch.Tensor, T: int, cfg: CARVEConfig
) -> torch.Tensor:
    """Return rho[T]: continuous per-slice importance.

    change(z) = max(g[z-1], g[z]) (one-sided at ends), min-max scaled.
    res_slice(z) = mean residual over slice z; optionally edge-debiased by
    clamping the cross-slice z-score to [-2,2] to curb the one-sided inflation
    at the volume ends. rho = rho_min + (1-rho_min)*minmax(w_c*change+w_r*res),
    bounded in [rho_min, 1] so every slice keeps a coverage floor.
    """
    device = res.device
    change = torch.zeros(T, device=device)
    gn = int(g.numel())
    for z in range(T):
        left = float(g[z - 1]) if 0 <= z - 1 < gn else 0.0
        right = float(g[z]) if z < gn else 0.0
        change[z] = max(left, right)
    res_slice = torch.zeros(T, device=device)
    for z in range(T):
        m = coords_z == z
        res_slice[z] = float(res[m].mean()) if bool(m.any()) else 0.0
    if cfg.soft_res_edge_debias and T > 1:
        mu = float(res_slice.mean())
        sd = float(res_slice.std())
        if sd >= 1e-8:
            res_slice = ((res_slice - mu) / sd).clamp(-2.0, 2.0)
    change_n = _minmax01(change)
    res_n = _minmax01(res_slice)
    rho_raw = cfg.soft_w_change * change_n + cfg.soft_w_res * res_n
    rho = float(cfg.soft_rho_min) + (1.0 - float(cfg.soft_rho_min)) * _minmax01(rho_raw)
    return rho


def _allocate_window_budget_soft(
    windows: list[tuple[int, int, str]],
    rho: torch.Tensor,
    coords_z: torch.Tensor,
    K_ctx: int,
    cfg: CARVEConfig,
) -> list[int]:
    """Budget per window proportional to sum(rho) over its slices (info mass, not
    raw size), with a Kmin floor and a bounded-temperature softmax so it tilts
    rather than collapses. Reuses the same rounding-fix contract (sum == K_ctx).
    """
    S = len(windows)
    if S == 0:
        return []
    Kmin = max(0, int(cfg.K_min))
    w = torch.zeros(S)
    for s, (zs, ze, _wt) in enumerate(windows):
        zr = torch.arange(zs, ze, device=rho.device)
        w[s] = float(rho[zr].sum()) if int(zr.numel()) > 0 else 0.0
    if K_ctx <= 0:
        return [0] * S
    if K_ctx < S * Kmin:
        order = torch.argsort(w, descending=True).tolist()
        budgets = [0] * S
        for i in range(int(K_ctx)):
            budgets[order[i % S]] += 1
        return budgets
    bonus_total = K_ctx - S * Kmin
    if bonus_total <= 0:
        return [Kmin] * S
    logits = float(cfg.soft_temp) * (w - w.max())
    share = torch.softmax(logits, dim=0) * float(bonus_total)
    base = [Kmin + int(math.floor(v)) for v in share.tolist()]
    deficit = int(K_ctx - sum(base))
    frac = [(share[s].item() - math.floor(share[s].item()), s) for s in range(S)]
    frac.sort(reverse=True)
    i = 0
    while deficit > 0 and S > 0:
        base[frac[i % S][1]] += 1
        deficit -= 1
        i += 1
    while deficit < 0:
        for _, s in sorted(frac):
            if base[s] > Kmin:
                base[s] -= 1
                deficit += 1
                break
        else:
            break
    return base


def _pick_slices_soft(
    coords_z: torch.Tensor,
    zs: int,
    ze: int,
    k_s: int,
    rho: torch.Tensor,
    cfg: CARVEConfig,
) -> list[int]:
    """Pick m representative slices. m spreads the window budget so no single
    slice is over-packed: m = clamp(ceil(k_s / target_tokens_per_slice), 1, n).
    Because k_s is soft/rho-driven, m fluctuates across windows (redundancy enters
    through rho -> budget -> m). Greedy selection by rho(z) + coverage *
    farthest-point distance. Window types are ignored -- high inter-slice change
    already lifts boundary slices via the change term inside rho.
    """
    n = ze - zs
    if n <= 1:
        return [zs]
    zlist = list(range(zs, ze))
    tps = max(1, int(cfg.target_tokens_per_slice))
    m = max(1, min(n, int(math.ceil(int(k_s) / tps))))
    z_span = max(1, n - 1)
    picked: list[int] = []
    remaining = list(zlist)
    while len(picked) < m and remaining:
        best_z, best_val = None, float("-inf")
        for z in remaining:
            s = float(rho[z])
            if picked:
                mind = min(abs(z - p) for p in picked) / z_span
                s = s + float(cfg.soft_coverage) * mind
            if s > best_val:
                best_val, best_z = s, z
        picked.append(best_z)
        remaining.remove(best_z)
    return sorted(picked)


# ---------------------------------------------------------------------------
# Stage 1: profiling & windowing
# ---------------------------------------------------------------------------
def _inter_slice_change(x_raw: torch.Tensor, coords: torch.Tensor, T: int) -> torch.Tensor:
    """g[t] = 1 - cos(mean_pool(slice_t), mean_pool(slice_{t+1})), t in [0, T-2]."""
    if T <= 1:
        return torch.zeros(0, device=x_raw.device)
    d = x_raw.shape[1]
    fbar = torch.zeros(T, d, device=x_raw.device)
    zs = coords[:, 0].long()
    for z in range(T):
        m = zs == z
        if bool(m.any()):
            fbar[z] = x_raw[m].mean(0)
    fbar = l2_normalize(fbar)
    g = 1.0 - (fbar[:-1] * fbar[1:]).sum(-1)
    return g.clamp(min=0.0)


def _local_residual(x_raw: torch.Tensor, grid: torch.Tensor, T: int, H: int, W: int) -> torch.Tensor:
    """Slice-normalized ±1 z-neighbor cosine-distance residual per token."""
    n = x_raw.shape[0]
    device = x_raw.device
    xn = l2_normalize(x_raw)
    acc = torch.zeros(n, device=device)
    cnt = torch.zeros(n, device=device)
    for z in range(T):
        cur = grid[z]  # [H, W]
        for dz in (-1, 1):
            zz = z + dz
            if 0 <= zz < T:
                nb = grid[zz]
                valid = (cur >= 0) & (nb >= 0)
                if bool(valid.any()):
                    ci = cur[valid]
                    ni = nb[valid]
                    sim = (xn[ci] * xn[ni]).sum(-1)
                    acc[ci] += (1.0 - sim).clamp(min=0.0)
                    cnt[ci] += 1.0
    res = torch.where(cnt > 0, acc / cnt.clamp(min=1.0), torch.zeros_like(acc))
    # slice-normalize: subtract per-slice median, clamp >= 0 (removes whole-slice transition)
    coords_z = torch.zeros(n, dtype=torch.long, device=device)
    # recover z per token from grid (grid holds token idx); build inverse via argwhere
    # cheaper: derive from grid coordinates
    zz_grid, yy_grid, xx_grid = torch.where(grid >= 0)
    tok = grid[zz_grid, yy_grid, xx_grid]
    coords_z[tok] = zz_grid
    for z in range(T):
        m = coords_z == z
        if bool(m.any()):
            med = res[m].median()
            res[m] = (res[m] - med).clamp(min=0.0)
    return normalize_scores(res)


def _cuts_to_windows(cuts: list[int], T: int) -> list[tuple[int, int]]:
    """cuts[i]=t means a boundary between slice t and t+1. Return [zs, ze) windows."""
    bounds = sorted(set(int(c) + 1 for c in cuts if 0 <= c < T - 1))
    wins: list[tuple[int, int]] = []
    prev = 0
    for b in bounds:
        if b > prev:
            wins.append((prev, b))
            prev = b
    if prev < T:
        wins.append((prev, T))
    return wins or [(0, T)]


def _enforce_min_len(wins: list[tuple[int, int]], L_min: int) -> list[tuple[int, int]]:
    if len(wins) <= 1:
        return wins
    out = [list(wins[0])]
    for zs, ze in wins[1:]:
        if (ze - zs) < L_min and out:
            out[-1][1] = ze  # merge into previous
        else:
            out.append([zs, ze])
    # merge a too-short leading window forward
    if len(out) > 1 and (out[0][1] - out[0][0]) < L_min:
        out[1][0] = out[0][0]
        out = out[1:]
    return [(int(a), int(b)) for a, b in out]


def _enforce_max_len(wins: list[tuple[int, int]], L_max: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for zs, ze in wins:
        n = ze - zs
        if n <= L_max:
            out.append((zs, ze))
            continue
        n_sub = int(math.ceil(n / L_max))
        step = int(math.ceil(n / n_sub))
        s = zs
        while s < ze:
            e = min(s + step, ze)
            out.append((s, e))
            s = e
    return out


def _adaptive_windows(g: torch.Tensor, T: int, cfg: CARVEConfig) -> list[tuple[int, int]]:
    if T <= max(1, cfg.L_min):
        return [(0, T)]
    if cfg.force_uniform_windows:
        # Stage-1 ablation: equal-size windows (~L_max wide) instead of mu+tau*sigma.
        span = max(1, min(int(cfg.L_max), T))
        n_sub = max(1, int(math.ceil(T / span)))
        step = int(math.ceil(T / n_sub))
        return [(s, min(s + step, T)) for s in range(0, T, step)]
    if g.numel() == 0 or float(g.max()) < 1e-6:
        # near-uniform: uniform segmentation
        n_sub = max(1, min(int(cfg.uniform_S), T))
        step = int(math.ceil(T / n_sub))
        return [(s, min(s + step, T)) for s in range(0, T, step)]
    mu = float(g.mean())
    sigma = float(g.std())
    thr = mu + cfg.tau * sigma
    cuts = torch.where(g > thr)[0].tolist()
    wins = _cuts_to_windows(cuts, T)
    wins = _enforce_min_len(wins, cfg.L_min)
    wins = _enforce_max_len(wins, cfg.L_max)
    return wins


def _tag_window_types(
    wins: list[tuple[int, int]],
    g: torch.Tensor,
    res: torch.Tensor,
    coords_z: torch.Tensor,
    cfg: CARVEConfig,
) -> list[tuple[int, int, str]]:
    if not wins:
        return []
    # residual density per window
    dens = []
    for zs, ze in wins:
        m = (coords_z >= zs) & (coords_z < ze)
        dens.append(float(res[m].mean()) if bool(m.any()) else 0.0)
    dens_t = torch.tensor(dens)
    hi_thr = float(torch.quantile(dens_t, cfg.high_residual_q)) if dens_t.numel() > 1 else float("inf")
    gmu = float(g.mean()) if g.numel() else 0.0
    gsd = float(g.std()) if g.numel() else 0.0
    g_thr = gmu + cfg.tau * gsd
    tagged: list[tuple[int, int, str]] = []
    for (zs, ze), dv in zip(wins, dens):
        gbar = float(g[zs : max(zs, ze - 1)].mean()) if (ze - zs) > 1 and g.numel() else 0.0
        if gbar > g_thr:
            wtype = "transition"
        elif dv >= hi_thr:
            wtype = "high-residual"
        else:
            wtype = "homogeneous"
        tagged.append((zs, ze, wtype))
    return tagged


# ---------------------------------------------------------------------------
# Stage 2: anisotropic budget allocation
# ---------------------------------------------------------------------------
def _allocate_window_budget(
    windows: list[tuple[int, int, str]],
    g: torch.Tensor,
    res: torch.Tensor,
    coords_z: torch.Tensor,
    K_ctx: int,
    cfg: CARVEConfig,
    token_qrel: torch.Tensor | None = None,
) -> list[int]:
    S = len(windows)
    if S == 0:
        return []
    Kmin = max(0, int(cfg.K_min))
    # window weights (cross-window comparable; deliberately no attention)
    w = torch.zeros(S)
    if cfg.use_query_guidance and token_qrel is not None:
        # Query-guided: z-score each term across windows (fixes scale-domination
        # by the old size term) and aggregate change with max/q90 (not mean, which
        # washed out boundary spikes). No size term -- context already spreads by
        # slice count, so log1p(n_s) double-counted.
        change_raw: list[float] = []
        res_raw: list[float] = []
        qrel_raw: list[float] = []
        for zs, ze, _wt in windows:
            gwin = g[zs : max(zs, ze - 1)] if (ze - zs) > 1 and g.numel() else g[:0]
            if int(gin_n := gwin.numel()) == 0:
                cval = 0.0
            elif cfg.window_agg == "max":
                cval = float(gwin.max())
            elif cfg.window_agg == "mean":
                cval = float(gwin.mean())
            else:  # q90
                cval = float(torch.quantile(gwin, 0.9)) if gin_n > 1 else float(gwin.max())
            m = (coords_z >= zs) & (coords_z < ze)
            rval = float(res[m].mean()) if bool(m.any()) else 0.0
            qval = _slice_query_relevance(token_qrel, coords_z, zs, ze, cfg)
            change_raw.append(cval)
            res_raw.append(rval)
            qrel_raw.append(qval)
        w = (
            cfg.w_qrel * _zscore(qrel_raw)
            + cfg.w_change * _zscore(change_raw)
            + cfg.w_change * _zscore(res_raw)
        )
    else:
        for s, (zs, ze, _wt) in enumerate(windows):
            gbar = float(g[zs : max(zs, ze - 1)].mean()) if (ze - zs) > 1 and g.numel() else 0.0
            m = (coords_z >= zs) & (coords_z < ze)
            rbar = float(res[m].mean()) if bool(m.any()) else 0.0
            n_s = ze - zs
            size_term = 0.0 if cfg.drop_size_term else cfg.b3 * math.log1p(n_s)
            w[s] = cfg.b1 * gbar + cfg.b2 * rbar + size_term

    if K_ctx <= 0:
        return [0] * S
    if K_ctx < S * Kmin:
        # not enough for base everywhere: top windows by weight get 1 each
        order = torch.argsort(w, descending=True).tolist()
        budgets = [0] * S
        for i in range(int(K_ctx)):
            budgets[order[i % S]] += 1
        return budgets

    bonus_total = K_ctx - S * Kmin
    if bonus_total <= 0:
        return [Kmin] * S
    logits = cfg.beta_temp * (w - w.max())
    share = torch.softmax(logits, dim=0) * float(bonus_total)
    base = [Kmin + int(math.floor(v)) for v in share.tolist()]
    # rounding fix so sum == K_ctx
    deficit = int(K_ctx - sum(base))
    frac = [(share[s].item() - math.floor(share[s].item()), s) for s in range(S)]
    frac.sort(reverse=True)
    i = 0
    while deficit > 0 and S > 0:
        base[frac[i % S][1]] += 1
        deficit -= 1
        i += 1
    while deficit < 0:
        # remove from smallest-fraction windows that are above Kmin
        for _, s in sorted(frac):
            if base[s] > Kmin:
                base[s] -= 1
                deficit += 1
                break
        else:
            break
    return base


# ---------------------------------------------------------------------------
# Stage 3: context branch (representative slices + multi-granular quadtree)
# ---------------------------------------------------------------------------
def _pick_representative_slices(
    x_raw: torch.Tensor,
    coords_z: torch.Tensor,
    zs: int,
    ze: int,
    K_s: int,
    wtype: str,
    cfg: CARVEConfig,
    g: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
    token_qrel: torch.Tensor | None = None,
) -> list[int]:
    n = ze - zs
    if n <= 1:
        return [zs]
    m = max(1, min(n, int(round(K_s / max(1, cfg.target_tokens_per_slice)))))
    m = min(m, K_s if K_s > 0 else 1, n)
    if cfg.use_query_guidance and token_qrel is not None:
        # optional hard cap on how many slices we may keep (force skipping)
        if cfg.min_skip_ratio > 0.0:
            m = min(m, max(1, int(math.floor((1.0 - cfg.min_skip_ratio) * n))))
        return _pick_slices_query_coverage(coords_z, zs, ze, m, wtype, cfg, g, res, token_qrel)
    d = x_raw.shape[1]
    fbar = torch.zeros(n, d, device=x_raw.device)
    for i, z in enumerate(range(zs, ze)):
        sm = coords_z == z
        if bool(sm.any()):
            fbar[i] = x_raw[sm].mean(0)
    fbar = l2_normalize(fbar)
    centrality = (fbar @ fbar.T).mean(1)
    reps = set((zs + torch.topk(centrality, k=m).indices).tolist())
    if wtype == "transition" and not cfg.drop_transition_pin:
        reps.add(zs)
        reps.add(ze - 1)
    return sorted(reps)


def _pick_slices_query_coverage(
    coords_z: torch.Tensor,
    zs: int,
    ze: int,
    m: int,
    wtype: str,
    cfg: CARVEConfig,
    g: torch.Tensor | None,
    res: torch.Tensor | None,
    token_qrel: torch.Tensor,
) -> list[int]:
    """Greedy top-m by (query relevance + feature change/residual) with a
    farthest-point coverage bonus so picks spread along z instead of clustering.

    ``g`` is the inter-slice change [T-1]; the change entering slice z is
    max(g[z-1], g[z]). Selection is done on absolute z indices in [zs, ze).
    """
    n = ze - zs
    zlist = list(range(zs, ze))
    qrel = torch.tensor(
        [_slice_query_relevance(token_qrel, coords_z, z, z + 1, cfg) for z in zlist]
    )
    change = torch.zeros(n)
    if g is not None and int(g.numel()) > 0:
        for i, z in enumerate(zlist):
            left = float(g[z - 1]) if z - 1 >= 0 and z - 1 < int(g.numel()) else 0.0
            right = float(g[z]) if z < int(g.numel()) else 0.0
            change[i] = max(left, right)
    resid = torch.zeros(n)
    if res is not None:
        for i, z in enumerate(zlist):
            sm = coords_z == z
            resid[i] = float(res[sm].mean()) if bool(sm.any()) else 0.0
    base_score = (
        cfg.w_qrel * _zscore(qrel.tolist())
        + cfg.w_change * _zscore(change.tolist())
        + cfg.w_change * _zscore(resid.tolist())
    )
    z_span = max(1, n - 1)
    picked: list[int] = []
    if wtype == "transition" and not cfg.drop_transition_pin:
        picked = [zs, ze - 1]
    remaining = [z for z in zlist if z not in picked]
    while len(picked) < m and remaining:
        best_z, best_val = None, float("-inf")
        for z in remaining:
            s = float(base_score[z - zs])
            if picked:
                mind = min(abs(z - p) for p in picked) / z_span
                s = s + cfg.slice_coverage * mind
            if s > best_val:
                best_val, best_z = s, z
        picked.append(best_z)
        remaining.remove(best_z)
    return sorted(set(picked))


class _Block:
    __slots__ = ("y0", "y1", "x0", "x1")

    def __init__(self, y0: int, y1: int, x0: int, x1: int) -> None:
        self.y0, self.y1, self.x0, self.x1 = y0, y1, x0, x1

    def tokens(self, slice_grid: torch.Tensor) -> torch.Tensor:
        sub = slice_grid[self.y0 : self.y1, self.x0 : self.x1].reshape(-1)
        return sub[sub >= 0]

    def is_single(self) -> bool:
        return (self.y1 - self.y0) <= 1 and (self.x1 - self.x0) <= 1


def _block_priority(
    idx: torch.Tensor, xn: torch.Tensor, a: torch.Tensor, cfg: CARVEConfig
) -> float:
    if idx.numel() <= 1:
        return float("-inf")
    f = xn[idx]  # pre-normalized globally in select_carve (avoids per-call l2_normalize)
    het = float(1.0 - (f @ f.mean(0)).mean())
    att = float(a[idx].max()) if cfg.use_attention else 0.0
    return het + cfg.att_w * att


def _split_quadrants(blk: _Block) -> list[_Block]:
    ymid = (blk.y0 + blk.y1 + 1) // 2
    xmid = (blk.x0 + blk.x1 + 1) // 2
    cand = [
        _Block(blk.y0, ymid, blk.x0, xmid),
        _Block(blk.y0, ymid, xmid, blk.x1),
        _Block(ymid, blk.y1, blk.x0, xmid),
        _Block(ymid, blk.y1, xmid, blk.x1),
    ]
    return [c for c in cand if c.y1 > c.y0 and c.x1 > c.x0 and (c.y1 - c.y0) * (c.x1 - c.x0) > 0]


def _uniform_grid_blocks(
    slice_grid: torch.Tensor, budget: int, H: int, W: int
) -> list[torch.Tensor]:
    """Stage-3 ablation: fixed uniform grid partition (rows*cols <= budget).

    Cell edges are evenly spaced; empty cells are dropped, mirroring how the
    quadtree discards empty quadrants. Priority/heterogeneity plays no role.
    """
    if budget <= 0:
        return []
    rows = max(1, int(math.floor(math.sqrt(budget))))
    cols = max(1, budget // rows)
    rows = min(rows, H)
    cols = min(cols, W)
    y_edges = [int(round(i * H / rows)) for i in range(rows + 1)]
    x_edges = [int(round(j * W / cols)) for j in range(cols + 1)]
    blocks: list[torch.Tensor] = []
    for i in range(rows):
        for j in range(cols):
            y0, y1 = y_edges[i], y_edges[i + 1]
            x0, x1 = x_edges[j], x_edges[j + 1]
            if y1 <= y0 or x1 <= x0:
                continue
            sub = slice_grid[y0:y1, x0:x1].reshape(-1)
            tok = sub[sub >= 0]
            if tok.numel() > 0:
                blocks.append(tok)
    return blocks


def _budgeted_quadtree(
    slice_grid: torch.Tensor, xn: torch.Tensor, a: torch.Tensor, budget: int, H: int, W: int, cfg: CARVEConfig
) -> list[torch.Tensor]:
    """Coarse-to-fine: subdivide the highest-priority block until budget leaves.

    Each heap entry carries its token tensor so ``block.tokens(slice_grid)`` is
    computed exactly once per block (instead of 3-4x per iteration).
    """
    if budget <= 0:
        return []
    root = _Block(0, H, 0, W)
    root_tok = root.tokens(slice_grid)
    if root_tok.numel() == 0:
        return []
    counter = 0
    # max-heap via negated priority; tuple = (neg_priority, tiebreak, block, tokens)
    heap: list[tuple[float, int, _Block, torch.Tensor]] = [
        (-_block_priority(root_tok, xn, a, cfg), counter, root, root_tok)
    ]
    leaves: list[torch.Tensor] = []
    n_blocks = 1
    while heap and n_blocks < budget:
        neg_pr, _, blk, tok = heapq.heappop(heap)
        pr = -neg_pr
        if blk.is_single() or pr < cfg.theta_merge:
            leaves.append(tok)
            continue
        live = [(c, c.tokens(slice_grid)) for c in _split_quadrants(blk)]
        live = [(c, t) for c, t in live if t.numel() > 0]
        if len(live) <= 1:
            leaves.append(tok)
            continue
        n_blocks -= 1
        for c, t in live:
            counter += 1
            heapq.heappush(heap, (-_block_priority(t, xn, a, cfg), counter, c, t))
            n_blocks += 1
    leaves.extend(tok for _, _, _, tok in heap)
    return [tok for tok in leaves if tok.numel() > 0]


def _pick_block_representative(
    idx: torch.Tensor, xn: torch.Tensor, a: torch.Tensor, cfg: CARVEConfig
) -> int:
    if idx.numel() == 1:
        return int(idx.item())
    if cfg.use_attention and float(a[idx].max()) > 0:
        return int(idx[int(a[idx].argmax())].item())
    f = xn[idx]
    return int(idx[int((f @ f.mean(0)).argmax())].item())


# ---------------------------------------------------------------------------
# Stage 4: detail branch
# ---------------------------------------------------------------------------
def _select_detail(
    res: torch.Tensor,
    g: torch.Tensor,
    coords: torch.Tensor,
    coords_z: torch.Tensor,
    windows: list[tuple[int, int, str]],
    exclude: set[int],
    k: int,
    x_raw: torch.Tensor,
    cfg: CARVEConfig,
    a: torch.Tensor | None = None,
    q: torch.Tensor | None = None,
) -> list[int]:
    if k <= 0:
        return []
    n = res.shape[0]
    device = res.device
    if cfg.detail_att_w > 0 and a is not None and int(a.numel()) == n:
        score = _minmax01(res.float()) + cfg.detail_att_w * _minmax01(a.float().to(device))
    else:
        score = res.clone()
    if exclude:
        ex = torch.tensor(sorted(exclude), dtype=torch.long, device=device)
        score[ex] = float("-inf")
    # boundary decoupling: down-weight whole-slice transition slices
    if g.numel():
        gmu = float(g.mean())
        gsd = float(g.std())
        g_thr = gmu + cfg.eta * gsd
        hi_g = torch.where(g > g_thr)[0].tolist()
        for t in hi_g:
            for z in (t, t + 1):
                m = coords_z == z
                score[m] = score[m] * cfg.boundary_down
    finite = torch.isfinite(score)
    if not bool(finite.any()):
        return []
    thr = float(torch.quantile(score[finite], cfg.gamma_q))
    cand = torch.where(finite & (score >= thr))[0]
    if cand.numel() == 0:
        return []
    # optional query rerank
    if q is not None and cfg.zeta > 0 and int(q.numel()) > 0:
        qn = l2_normalize(q.float().to(device).reshape(1, -1))
        # project raw feature to query dim if dims match; else skip
        if qn.shape[1] == x_raw.shape[1]:
            fn = l2_normalize(x_raw[cand].float())
            score[cand] = score[cand] + cfg.zeta * (fn @ qn.T).squeeze(1)
    # per-window quota
    quota = max(1, int(math.ceil(k / max(1, len(windows)))))
    win_of = torch.full((n,), -1, dtype=torch.long, device=device)
    for wid, (zs, ze, _t) in enumerate(windows):
        win_of[(coords_z >= zs) & (coords_z < ze)] = wid
    # 3D-NMS by descending score, using an occupancy set for O(1) clash tests.
    # Marking a Chebyshev ball of radius r around each pick makes "candidate is
    # within r of some pick" a single set-membership lookup on its own cell.
    order = cand[torch.argsort(score[cand], descending=True)].tolist()
    coords_l = coords.cpu().tolist()  # pull once; avoids per-token GPU->CPU sync
    win_l = win_of.cpu().tolist()
    picked: list[int] = []
    used_per_win: dict[int, int] = {}
    occ: set[tuple[int, int, int]] = set()
    r = int(cfg.nms_r)
    for j in order:
        z, y, x = coords_l[j][0], coords_l[j][1], coords_l[j][2]
        wid = win_l[j]
        if used_per_win.get(wid, 0) >= quota:
            continue
        if (z, y, x) in occ:  # within Chebyshev radius r of an already-picked token
            continue
        picked.append(j)
        used_per_win[wid] = used_per_win.get(wid, 0) + 1
        for dz in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    occ.add((z + dz, y + dy, x + dx))
        if len(picked) >= k:
            break
    return picked


# ---------------------------------------------------------------------------
# Stage 5 + assembly
# ---------------------------------------------------------------------------
def _resolve_merge_basis(
    ctx: SelectorContext, cfg: CARVEConfig, device: torch.device
) -> tuple[torch.Tensor | None, str]:
    """L2-normalized similarity basis for the weighted merge. Returns attn_key
    (MedPruner-style) when requested and aligned to the token count, else None to
    signal the classic raw-ViT-feature cosine path."""
    if str(cfg.merge_basis).strip().lower() != "attn_key":
        return None, "feature_cosine"
    summary = ctx.attention_summary or {}
    attn_key = summary.get("attn_key")
    if isinstance(attn_key, torch.Tensor) and int(attn_key.shape[0]) == int(ctx.raw_features.shape[0]):
        return l2_normalize(attn_key.float().to(device=device)), "attn_key"
    return None, "feature_fallback_attn_key_unavailable"


def _assemble(
    n: int,
    x_raw: torch.Tensor,
    anchors: list[dict],
    detail_idx: list[int],
    ctx: SelectorContext,
    cfg: CARVEConfig,
    device: torch.device,
    meta_extra: dict,
) -> SelectorOutput:
    merge_basis, merge_basis_source = _resolve_merge_basis(ctx, cfg, device)
    meta_extra["carve_merge_basis"] = str(cfg.merge_basis)
    meta_extra["carve_merge_basis_source"] = merge_basis_source
    keep_idx: list[int] = []
    feats: list[torch.Tensor] = []
    for a in anchors:
        if cfg.disable_merge:
            # Stage-5 ablation: drop unselected tokens instead of folding.
            owned = [a["rep"]]
        else:
            owned = sorted(a["owned"])
            if not owned:
                owned = [a["rep"]]
        owned_t = torch.tensor(owned, dtype=torch.long, device=device)
        of = x_raw[owned_t]
        if cfg.weighted_merge and len(owned) > 1:
            if merge_basis is not None:
                rep_f = merge_basis[a["rep"]].reshape(1, -1)
                sim = (merge_basis[owned_t] @ rep_f.T).squeeze(1)
            else:
                rep_f = l2_normalize(x_raw[a["rep"]].reshape(1, -1))
                sim = (l2_normalize(of) @ rep_f.T).squeeze(1)
            wts = torch.softmax(sim / max(cfg.merge_tau, 1e-8), dim=0)
            feat = (of * wts.unsqueeze(1)).sum(0)
        else:
            feat = of.mean(0)
        keep_idx.append(int(a["rep"]))
        feats.append(feat)
    for j in detail_idx:
        keep_idx.append(int(j))
        feats.append(x_raw[j])

    if not keep_idx:
        keep_idx = [0]
        feats = [x_raw[0]]

    idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
    comp = torch.stack(feats, dim=0)
    # ascending-index ordering contract
    order = torch.argsort(idx_t)
    idx_t = idx_t[order]
    comp = comp[order]
    # dedup (anchor reps unique in theory; detail excludes context; defensive)
    if torch.unique(idx_t).numel() != idx_t.numel():
        seen: set[int] = set()
        keep_rows: list[int] = []
        for row, tok in enumerate(idx_t.tolist()):
            if tok not in seen:
                seen.add(tok)
                keep_rows.append(row)
        rows = torch.tensor(keep_rows, dtype=torch.long, device=device)
        idx_t = idx_t[rows]
        comp = comp[rows]

    mask = mask_from_indices(n, idx_t, device)
    # contract: if mask_from_indices had to force token 0, align comp
    if int(mask.sum()) != comp.shape[0]:
        sel = torch.where(mask)[0]
        comp = x_raw[sel]

    meta = make_meta(
        method="carve",
        family="anisotropic_2p5d_reallocation",
        selected_mask=mask,
        token_coords=ctx.token_coords,
        grid_thw=ctx.grid_thw,
        target_keep_ratio=ctx.target_keep_ratio,
        compression_stage="vision_encoder_after_projector_before",
        attention_source="hulu_vision_column_score_inplane" if cfg.use_attention else "feature_only",
        paper_fidelity="carve_v2_anisotropic",
        merge_tokens=True,
        extra=meta_extra,
    )
    return SelectorOutput(
        selected_mask=mask,
        meta=meta,
        compressed_raw_features=comp.to(ctx.raw_features.dtype),
    )


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def select_carve(
    ctx: SelectorContext,
    config: CARVEConfig,
    *,
    question_text: str = "",
) -> SelectorOutput:
    t0 = time.perf_counter()
    x_raw = ctx.raw_features.float()
    coords = ctx.token_coords.long()
    n = int(x_raw.shape[0])
    device = x_raw.device
    k_total = target_tokens(n, ctx.target_keep_ratio)

    # degenerate: keep all
    if k_total >= n or n <= 1:
        mask = torch.ones(n, dtype=torch.bool, device=device)
        meta = make_meta(
            method="carve", family="anisotropic_2p5d_reallocation", selected_mask=mask,
            token_coords=ctx.token_coords, grid_thw=ctx.grid_thw,
            target_keep_ratio=ctx.target_keep_ratio,
            compression_stage="vision_encoder_after_projector_before",
            attention_source="feature_only", paper_fidelity="carve_v2_anisotropic",
            merge_tokens=False, extra={"carve_degenerate": "keep_all"},
        )
        return SelectorOutput(selected_mask=mask, meta=meta, compressed_raw_features=x_raw.to(ctx.raw_features.dtype))

    T, H, W, grid = _build_grid_index(coords)
    coords_z = coords[:, 0].long()
    xn = l2_normalize(x_raw)  # global L2-normalized features, reused by Stage 3 quadtree

    # in-plane attention saliency (column_score), zeros if unavailable/disabled
    if (config.use_attention or config.detail_att_w > 0) and ctx.attention_summary is not None:
        col = ctx.attention_summary.get("column_score")
        a = normalize_scores(col.float().to(device)) if isinstance(col, torch.Tensor) and col.numel() == n else torch.zeros(n, device=device)
    else:
        a = torch.zeros(n, device=device)

    # query relevance in d_llm space (vs mm_features); None if guidance off/unusable.
    # Drives window-budget + slice selection only (never in-plane token selection).
    token_qrel = None
    if config.use_query_guidance:
        token_qrel = _token_query_relevance(
            ctx.mm_features if ctx.mm_features is None else ctx.mm_features.to(device),
            None if ctx.text_condition_embedding is None else ctx.text_condition_embedding.to(device),
        )
    query_guided = bool(config.use_query_guidance and token_qrel is not None)

    # ---- Stage 1 ----
    g = _inter_slice_change(x_raw, coords, T)
    res = _local_residual(x_raw, grid, T, H, W)
    win_bounds = _adaptive_windows(g, T, config)
    windows = _tag_window_types(win_bounds, g, res, coords_z, config)

    # soft continuous allocation (feature-only; window types ignored on this path)
    soft = bool(config.use_soft_alloc)
    rho_profile = None
    if soft:
        rho_profile = _slice_importance_profile(g, res, coords_z, T, config)

    # ---- Stage 2 ----
    k_detail = max(0, int(round(config.rho * k_total)))
    k_ctx = max(1, k_total - k_detail)
    if soft:
        budgets = _allocate_window_budget_soft(windows, rho_profile, coords_z, k_ctx, config)
    else:
        budgets = _allocate_window_budget(windows, g, res, coords_z, k_ctx, config, token_qrel)

    # ---- Stage 3: context branch ----
    slices_per_window = [0] * len(windows)
    anchors: list[dict] = []
    for wid, ((zs, ze, wtype), k_s) in enumerate(zip(windows, budgets)):
        if k_s <= 0:
            continue
        if soft:
            rep_slices = _pick_slices_soft(coords_z, zs, ze, k_s, rho_profile, config)
        else:
            rep_slices = _pick_representative_slices(
                x_raw, coords_z, zs, ze, k_s, wtype, config, g, res, token_qrel
            )
        if not rep_slices:
            continue
        slices_per_window[wid] = len(rep_slices)
        # split window budget across representative slices
        per = max(1, k_s // len(rep_slices))
        rem = k_s - per * len(rep_slices)
        for si, z in enumerate(rep_slices):
            slice_budget = per + (1 if si < rem else 0)
            if slice_budget <= 0:
                continue
            if config.force_grid_ctx:
                blocks = _uniform_grid_blocks(grid[z], slice_budget, H, W)
            else:
                blocks = _budgeted_quadtree(grid[z], xn, a, slice_budget, H, W, config)
            for blk in blocks:
                if blk.numel() == 0:
                    continue
                rep = _pick_block_representative(blk, xn, a, config)
                anchors.append({"rep": rep, "owned": set(blk.tolist()), "wid": wid})

    ctx_selected = {a_["rep"] for a_ in anchors}

    # ---- Stage 4: detail branch (full volume) ----
    detail_idx = _select_detail(
        res, g, coords, coords_z, windows, ctx_selected, k_detail, x_raw, config,
        a=a,
        q=ctx.text_condition_embedding,
    )
    detail_set = set(detail_idx)

    # ---- Stage 5: fold dropped tokens into nearest same-window anchor ----
    protected = ctx_selected | detail_set
    if anchors and not config.disable_merge:
        # window id per token (vectorized)
        win_of = torch.full((n,), -1, dtype=torch.long, device=device)
        for wid, (zs, ze, _t) in enumerate(windows):
            win_of[(coords_z >= zs) & (coords_z < ze)] = wid
        protected_mask = torch.zeros(n, dtype=torch.bool, device=device)
        if protected:
            protected_mask[torch.tensor(sorted(protected), dtype=torch.long, device=device)] = True
        anc_rep = torch.tensor([a_["rep"] for a_ in anchors], dtype=torch.long, device=device)
        anc_wid = torch.tensor([a_["wid"] for a_ in anchors], dtype=torch.long, device=device)
        anc_y = coords[anc_rep, 1]
        anc_x = coords[anc_rep, 2]
        ty, tx = coords[:, 1], coords[:, 2]
        assign = torch.full((n,), -1, dtype=torch.long, device=device)
        thr = 2 * int(config.kappa)
        if config.merge_ignore_window:
            # Stage-5 ablation: fold into nearest anchor ignoring window boundaries.
            tw = torch.where(~protected_mask)[0]
            if tw.numel() > 0 and anc_rep.numel() > 0:
                dist = (ty[tw].unsqueeze(1) - anc_y.unsqueeze(0)).abs() + (
                    tx[tw].unsqueeze(1) - anc_x.unsqueeze(0)
                ).abs()
                best_d, best_local = dist.min(dim=1)
                ok = best_d <= thr
                assign[tw[ok]] = best_local[ok]
        else:
            # per-window vectorized nearest-anchor (Manhattan in y,x); windows are few
            for wid in range(len(windows)):
                tw = torch.where((win_of == wid) & (~protected_mask))[0]
                if tw.numel() == 0:
                    continue
                al = torch.where(anc_wid == wid)[0]
                if al.numel() == 0:
                    continue
                dist = (ty[tw].unsqueeze(1) - anc_y[al].unsqueeze(0)).abs() + (
                    tx[tw].unsqueeze(1) - anc_x[al].unsqueeze(0)
                ).abs()
                best_d, best_local = dist.min(dim=1)
                ok = best_d <= thr
                assign[tw[ok]] = al[best_local[ok]]
        # scatter into anchor owned sets (single CPU pass over assigned tokens only)
        sel = torch.where(assign >= 0)[0]
        if sel.numel() > 0:
            for tok, ai in torch.stack([sel, assign[sel]], dim=1).cpu().tolist():
                anchors[ai]["owned"].add(int(tok))

    n_ctx = len(ctx_selected)
    n_detail = len(detail_set)

    # ---- tuning diagnostics ----
    gmean = float(g.mean()) if g.numel() else 0.0
    gstd = float(g.std()) if g.numel() else 0.0
    gmax = float(g.max()) if g.numel() else 0.0
    g_threshold = gmean + float(config.tau) * gstd
    window_bounds = [[int(zs), int(ze)] for (zs, ze, _wt) in windows]
    window_slices = [int(ze - zs) for (zs, ze, _wt) in windows]
    window_tokens = [
        int(((coords_z >= zs) & (coords_z < ze)).sum().item()) for (zs, ze, _wt) in windows
    ]
    # per-window context (anchor) counts
    ctx_per_window = [0] * len(windows)
    for a_ in anchors:
        wid = int(a_.get("wid", -1))
        if 0 <= wid < len(ctx_per_window):
            ctx_per_window[wid] += 1
    # per-window detail counts
    detail_per_window = [0] * len(windows)
    for j in detail_set:
        zj = int(coords_z[j])
        for wid, (zs, ze, _wt) in enumerate(windows):
            if zs <= zj < ze:
                detail_per_window[wid] += 1
                break
    # z-distribution of finally selected tokens (anchor reps + detail)
    sel_idx = sorted(ctx_selected | detail_set)
    if sel_idx:
        sel_z = coords_z[torch.tensor(sel_idx, dtype=torch.long, device=device)]
        z_hist = torch.bincount(sel_z, minlength=int(T)).tolist()
    else:
        z_hist = [0] * int(T)

    meta_extra = {
        "carve_n_windows": len(windows),
        "carve_window_types": [w[2] for w in windows],
        "carve_window_budgets": [int(x) for x in budgets],
        "carve_window_bounds": window_bounds,
        "carve_window_slices": window_slices,
        "carve_window_tokens": window_tokens,
        "carve_context_per_window": ctx_per_window,
        "carve_detail_per_window": detail_per_window,
        "carve_g_mean": gmean,
        "carve_g_std": gstd,
        "carve_g_max": gmax,
        "carve_g_threshold": g_threshold,
        "carve_residual_mean": float(res.mean()) if res.numel() else 0.0,
        "carve_grid_thw": [int(T), int(H), int(W)],
        "carve_selected_z_distribution": z_hist,
        "carve_k_total": int(k_total),
        "carve_k_context": int(k_ctx),
        "carve_k_detail": int(k_detail),
        "carve_context_selected": int(n_ctx),
        "carve_detail_selected": int(n_detail),
        "carve_use_attention": bool(config.use_attention),
        "carve_detail_att_w": float(config.detail_att_w),
        "carve_query_guided": bool(query_guided),
        "carve_qrel_mean": float(token_qrel.mean()) if token_qrel is not None else 0.0,
        "carve_qrel_max": float(token_qrel.max()) if token_qrel is not None else 0.0,
        "carve_m_per_window": [int(x) for x in slices_per_window],
        "carve_slices_selected_per_window": [int(x) for x in slices_per_window],
        "carve_soft_alloc": bool(soft),
        "carve_drop_size_term": bool(config.drop_size_term),
        "carve_drop_transition_pin": bool(config.drop_transition_pin),
        "carve_force_uniform_windows": bool(config.force_uniform_windows),
        "carve_disable_merge": bool(config.disable_merge),
        "carve_merge_ignore_window": bool(config.merge_ignore_window),
        "carve_rho_profile": [round(float(v), 4) for v in rho_profile.tolist()] if rho_profile is not None else [],
        "carve_soft_m_per_window": [int(x) for x in slices_per_window],
        "carve_selection_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return _assemble(n, x_raw, anchors, detail_idx, ctx, config, device, meta_extra)
