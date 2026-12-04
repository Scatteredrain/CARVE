"""carve_fast: vectorized acceleration of CARVE.

This module is a drop-in acceleration of :func:`carve.methods.carve.select_carve`
for the default ``carve`` operating point. It reuses every non-bottleneck
component from ``carve.py`` unchanged (Stage 1 windowing, Stage 2 budget/slice
selection, Stage 4 detail branch, all utilities) and replaces only the two hot
loops:

  * Stage 3 (context quadtree): block heterogeneity is computed via a per-slice
    2D integral image using the identity
        het(B) = 1 - || mean_{j in B} xn_j ||^2
    (where ``xn`` are the globally L2-normalized features), so each block priority
    is O(D) on CPU with zero per-block GPU dispatch. The best-first heap order and
    stop conditions match ``carve.py``; integral summation reorders floating-point
    additions, so near-ties can occasionally resolve to a different block.

  * Stage 5 (local evidence folding + merge): the per-anchor cosine/softmax loop is
    replaced by a single deduplicated ``(anchor, token)`` edge list plus a
    segment-softmax scatter, with the same owned-set semantics (including a token
    belonging to both its block anchor and a folded nearest anchor).

Because of the float-order difference above, ``selected_mask`` and
``compressed_raw_features`` closely track ``carve`` but are not bit-identical;
downstream generations may differ slightly.

Any non-default switch that is not part of the validated ``carve`` combo
(soft allocation, query guidance, ``disable_merge``, ``merge_ignore_window``, or a
non-feature ``merge_basis``) transparently falls back to ``select_carve`` so the
fast method is always a safe drop-in.
"""

from __future__ import annotations

import heapq
import time

import numpy as np
import torch

from .base import SelectorContext, SelectorOutput
from .carve import (
    CARVEConfig,
    _Block,
    _adaptive_windows,
    _allocate_window_budget,
    _build_grid_index,
    _inter_slice_change,
    _local_residual,
    _pick_representative_slices,
    _select_detail,
    _split_quadrants,
    _tag_window_types,
    select_carve,
)
from .common import l2_normalize, make_meta, mask_from_indices, normalize_scores, target_tokens


def _fast_path_supported(config: CARVEConfig) -> bool:
    """Only the validated carve default combo takes the fast path."""
    return (
        not config.use_soft_alloc
        and not config.use_query_guidance
        and not config.disable_merge
        and not config.merge_ignore_window
        and not config.force_grid_ctx
        and str(config.merge_basis).strip().lower() == "feature"
    )


def _corner(I: np.ndarray, y0: int, y1: int, x0: int, x1: int):
    """2D (optionally channel-carrying) inclusive integral lookup over [y0,y1)x[x0,x1).

    ``I`` is a padded prefix-sum with shape (H+1, W+1[, D])."""
    return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]


def _slice_integrals(
    slice_grid: torch.Tensor, xn_np: np.ndarray, H: int, W: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-slice integral images.

    Returns (Ifeat[H+1,W+1,D], Ipres[H+1,W+1], agrid_ready) where the feature and
    presence-count integrals support O(D)/O(1) block reductions. ``agrid`` is filled
    separately by the caller when attention is enabled.
    """
    idx = slice_grid.detach().cpu().numpy()  # (H,W) int64, -1 for empty cells
    pres = idx >= 0
    safe = np.where(pres, idx, 0)
    fgrid = xn_np[safe]  # (H,W,D)
    fgrid[~pres] = 0.0
    Ifeat = np.zeros((H + 1, W + 1, fgrid.shape[2]), dtype=np.float32)
    Ifeat[1:, 1:, :] = np.cumsum(np.cumsum(fgrid, axis=0), axis=1)
    Ipres = np.zeros((H + 1, W + 1), dtype=np.float32)
    Ipres[1:, 1:] = np.cumsum(np.cumsum(pres.astype(np.float32), axis=0), axis=1)
    return Ifeat, Ipres, idx


def _fast_quadtree(
    slice_grid: torch.Tensor,
    xn_np: np.ndarray,
    a_np: np.ndarray | None,
    agrid: np.ndarray | None,
    budget: int,
    H: int,
    W: int,
    cfg: CARVEConfig,
) -> list[torch.Tensor]:
    """Vectorized-priority coarse-to-fine quadtree.

    Priority uses het = 1 - ||fsum||^2 / area^2 from an integral image and the
    optional attention max, matching ``_block_priority`` up to float summation order.
    """
    if budget <= 0:
        return []
    Ifeat, Ipres, idx_np = _slice_integrals(slice_grid, xn_np, H, W)
    att_w = float(cfg.att_w)
    use_att = bool(cfg.use_attention)
    device = slice_grid.device

    def area_of(blk: _Block) -> float:
        return float(_corner(Ipres, blk.y0, blk.y1, blk.x0, blk.x1))

    def prio(blk: _Block, area: float) -> float:
        if area <= 1.0:
            return float("-inf")
        s = _corner(Ifeat, blk.y0, blk.y1, blk.x0, blk.x1)  # (D,)
        het = 1.0 - float(s @ s) / (area * area)
        att = 0.0
        if use_att and agrid is not None:
            att = float(np.max(agrid[blk.y0 : blk.y1, blk.x0 : blk.x1]))
            if not np.isfinite(att):
                att = 0.0
        return het + att_w * att

    def materialize(blk: _Block) -> torch.Tensor:
        sub = idx_np[blk.y0 : blk.y1, blk.x0 : blk.x1].reshape(-1)
        toks = sub[sub >= 0]
        return torch.as_tensor(toks, dtype=torch.long, device=device)

    root = _Block(0, H, 0, W)
    if area_of(root) <= 0.0:
        return []
    counter = 0
    # heap carries only blocks; token count comes from the presence integral so no
    # per-block torch op runs during traversal.
    heap: list[tuple[float, int, _Block]] = [(-prio(root, area_of(root)), counter, root)]
    leaves: list[_Block] = []
    n_blocks = 1
    while heap and n_blocks < budget:
        neg_pr, _, blk = heapq.heappop(heap)
        pr = -neg_pr
        if blk.is_single() or pr < cfg.theta_merge:
            leaves.append(blk)
            continue
        live = [(c, area_of(c)) for c in _split_quadrants(blk)]
        live = [(c, ar) for c, ar in live if ar > 0.0]
        if len(live) <= 1:
            leaves.append(blk)
            continue
        n_blocks -= 1
        for c, ar in live:
            counter += 1
            heapq.heappush(heap, (-prio(c, ar), counter, c))
            n_blocks += 1
    leaves.extend(blk for _, _, blk in heap)
    toks = [materialize(blk) for blk in leaves]
    return [t for t in toks if t.numel() > 0]


def _fast_block_representative(
    idx: torch.Tensor, xn_np: np.ndarray, a_np: np.ndarray | None, cfg: CARVEConfig
) -> int:
    """Equivalent of ``_pick_block_representative`` on CPU numpy features."""
    if idx.numel() == 1:
        return int(idx.item())
    toks = idx.detach().cpu().numpy()
    if cfg.use_attention and a_np is not None and float(a_np[toks].max()) > 0:
        return int(toks[int(a_np[toks].argmax())])
    f = xn_np[toks]  # (m,D), already L2-normalized
    fbar = f.mean(0)
    return int(toks[int((f @ fbar).argmax())])


def _assemble_vectorized(
    n: int,
    x_raw: torch.Tensor,
    anc_rep: list[int],
    block_memb: list[int],
    block_seg: list[int],
    assign: torch.Tensor | None,
    detail_idx: list[int],
    cfg: CARVEConfig,
    device: torch.device,
    meta_extra: dict,
    ctx: SelectorContext,
) -> SelectorOutput:
    meta_extra["carve_merge_basis"] = str(cfg.merge_basis)
    meta_extra["carve_merge_basis_source"] = "feature_cosine"
    A = len(anc_rep)

    if A == 0:
        keep_idx = torch.tensor([0], dtype=torch.long, device=device)
        comp = x_raw[keep_idx]
    else:
        rep_t = torch.tensor(anc_rep, dtype=torch.long, device=device)
        # ---- owned edges: block ownership + folded nearest-anchor assignment ----
        memb = torch.tensor(block_memb, dtype=torch.long, device=device)
        seg = torch.tensor(block_seg, dtype=torch.long, device=device)
        if assign is not None:
            sel = torch.where(assign >= 0)[0]
            if sel.numel() > 0:
                memb = torch.cat([memb, sel])
                seg = torch.cat([seg, assign[sel]])
        # dedup (anchor, token); torch.unique sorts -> ascending token per anchor,
        # matching carve.py's sorted(owned) and giving a deterministic sum order.
        key = seg.to(torch.int64) * n + memb.to(torch.int64)
        key = torch.unique(key)
        seg = torch.div(key, n, rounding_mode="floor")
        memb = key - seg * n

        of = x_raw[memb]
        if cfg.weighted_merge:
            of_n = l2_normalize(of)
            rep_n = l2_normalize(x_raw[rep_t])  # (A,D)
            sim = (of_n * rep_n[seg]).sum(-1)  # (M,)
            tau = max(cfg.merge_tau, 1e-8)
            seg_max = torch.full((A,), float("-inf"), device=device)
            seg_max = seg_max.scatter_reduce(0, seg, sim, reduce="amax", include_self=True)
            e = torch.exp((sim - seg_max[seg]) / tau)
            denom = torch.zeros(A, device=device).index_add_(0, seg, e)
            w = e / denom[seg].clamp_min(1e-20)
            feats = torch.zeros(A, of.shape[1], device=device).index_add_(
                0, seg, of * w.unsqueeze(1)
            )
        else:
            cnt = torch.zeros(A, device=device).index_add_(
                0, seg, torch.ones_like(seg, dtype=of.dtype)
            )
            feats = torch.zeros(A, of.shape[1], device=device).index_add_(0, seg, of)
            feats = feats / cnt.clamp_min(1.0).unsqueeze(1)

        keep_idx = rep_t
        comp = feats
        if detail_idx:
            d_t = torch.tensor(detail_idx, dtype=torch.long, device=device)
            keep_idx = torch.cat([keep_idx, d_t])
            comp = torch.cat([comp, x_raw[d_t]], dim=0)

    # ascending-index ordering contract + defensive dedup (mirrors _assemble)
    order = torch.argsort(keep_idx)
    keep_idx = keep_idx[order]
    comp = comp[order]
    if torch.unique(keep_idx).numel() != keep_idx.numel():
        seen: set[int] = set()
        keep_rows: list[int] = []
        for row, tok in enumerate(keep_idx.tolist()):
            if tok not in seen:
                seen.add(tok)
                keep_rows.append(row)
        rows = torch.tensor(keep_rows, dtype=torch.long, device=device)
        keep_idx = keep_idx[rows]
        comp = comp[rows]

    mask = mask_from_indices(n, keep_idx, device)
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


def select_carve_fast(
    ctx: SelectorContext,
    config: CARVEConfig,
    *,
    question_text: str = "",
) -> SelectorOutput:
    """Vectorized CARVE. Falls back to ``select_carve`` for unsupported configs."""
    if not _fast_path_supported(config):
        return select_carve(ctx, config, question_text=question_text)

    t0 = time.perf_counter()
    x_raw = ctx.raw_features.float()
    coords = ctx.token_coords.long()
    n = int(x_raw.shape[0])
    device = x_raw.device
    k_total = target_tokens(n, ctx.target_keep_ratio)

    if k_total >= n or n <= 1:
        mask = torch.ones(n, dtype=torch.bool, device=device)
        meta = make_meta(
            method="carve", family="anisotropic_2p5d_reallocation", selected_mask=mask,
            token_coords=ctx.token_coords, grid_thw=ctx.grid_thw,
            target_keep_ratio=ctx.target_keep_ratio,
            compression_stage="vision_encoder_after_projector_before",
            attention_source="feature_only", paper_fidelity="carve_v2_anisotropic",
            merge_tokens=False, extra={"carve_degenerate": "keep_all", "carve_fast_path": "keep_all"},
        )
        return SelectorOutput(selected_mask=mask, meta=meta, compressed_raw_features=x_raw.to(ctx.raw_features.dtype))

    T, H, W, grid = _build_grid_index(coords)
    coords_z = coords[:, 0].long()
    xn = l2_normalize(x_raw)
    xn_np = xn.detach().cpu().numpy()

    if config.use_attention and ctx.attention_summary is not None:
        col = ctx.attention_summary.get("column_score")
        a = normalize_scores(col.float().to(device)) if isinstance(col, torch.Tensor) and col.numel() == n else torch.zeros(n, device=device)
    else:
        a = torch.zeros(n, device=device)
    a_np = a.detach().cpu().numpy()

    # ---- Stage 1 ----
    g = _inter_slice_change(x_raw, coords, T)
    res = _local_residual(x_raw, grid, T, H, W)
    win_bounds = _adaptive_windows(g, T, config)
    windows = _tag_window_types(win_bounds, g, res, coords_z, config)

    # ---- Stage 2 ----
    k_detail = max(0, int(round(config.rho * k_total)))
    k_ctx = max(1, k_total - k_detail)
    budgets = _allocate_window_budget(windows, g, res, coords_z, k_ctx, config, None)

    # ---- Stage 3: context branch (vectorized-priority quadtree) ----
    slices_per_window = [0] * len(windows)
    anc_rep: list[int] = []
    anc_wid: list[int] = []
    block_memb: list[int] = []
    block_seg: list[int] = []
    for wid, ((zs, ze, wtype), k_s) in enumerate(zip(windows, budgets)):
        if k_s <= 0:
            continue
        rep_slices = _pick_representative_slices(x_raw, coords_z, zs, ze, k_s, wtype, config, g, res, None)
        if not rep_slices:
            continue
        slices_per_window[wid] = len(rep_slices)
        per = max(1, k_s // len(rep_slices))
        rem = k_s - per * len(rep_slices)
        for si, z in enumerate(rep_slices):
            slice_budget = per + (1 if si < rem else 0)
            if slice_budget <= 0:
                continue
            agrid = None
            if config.use_attention:
                sidx = grid[z].detach().cpu().numpy()
                agrid = np.where(sidx >= 0, a_np[np.where(sidx >= 0, sidx, 0)], -np.inf).astype(np.float32)
            blocks = _fast_quadtree(grid[z], xn_np, a_np, agrid, slice_budget, H, W, config)
            for blk in blocks:
                if blk.numel() == 0:
                    continue
                rep = _fast_block_representative(blk, xn_np, a_np, config)
                aid = len(anc_rep)
                anc_rep.append(rep)
                anc_wid.append(wid)
                toks = blk.detach().cpu().tolist()
                block_memb.extend(toks)
                block_seg.extend([aid] * len(toks))

    ctx_selected = set(anc_rep)

    # ---- Stage 4: detail branch (reused, already vectorized) ----
    detail_idx = _select_detail(
        res, g, coords, coords_z, windows, ctx_selected, k_detail, x_raw, config,
        a=a, q=ctx.text_condition_embedding,
    )
    detail_set = set(detail_idx)
    protected = ctx_selected | detail_set

    # ---- Stage 5: fold dropped tokens into nearest same-window anchor ----
    assign = None
    if anc_rep:
        win_of = torch.full((n,), -1, dtype=torch.long, device=device)
        for wid, (zs, ze, _t) in enumerate(windows):
            win_of[(coords_z >= zs) & (coords_z < ze)] = wid
        protected_mask = torch.zeros(n, dtype=torch.bool, device=device)
        if protected:
            protected_mask[torch.tensor(sorted(protected), dtype=torch.long, device=device)] = True
        anc_rep_t = torch.tensor(anc_rep, dtype=torch.long, device=device)
        anc_wid_t = torch.tensor(anc_wid, dtype=torch.long, device=device)
        anc_y = coords[anc_rep_t, 1]
        anc_x = coords[anc_rep_t, 2]
        ty, tx = coords[:, 1], coords[:, 2]
        assign = torch.full((n,), -1, dtype=torch.long, device=device)
        thr = 2 * int(config.kappa)
        for wid in range(len(windows)):
            tw = torch.where((win_of == wid) & (~protected_mask))[0]
            if tw.numel() == 0:
                continue
            al = torch.where(anc_wid_t == wid)[0]
            if al.numel() == 0:
                continue
            dist = (ty[tw].unsqueeze(1) - anc_y[al].unsqueeze(0)).abs() + (
                tx[tw].unsqueeze(1) - anc_x[al].unsqueeze(0)
            ).abs()
            best_d, best_local = dist.min(dim=1)
            ok = best_d <= thr
            assign[tw[ok]] = al[best_local[ok]]

    n_ctx = len(ctx_selected)
    n_detail = len(detail_set)

    # ---- diagnostics (mirror select_carve meta_extra) ----
    gmean = float(g.mean()) if g.numel() else 0.0
    gstd = float(g.std()) if g.numel() else 0.0
    gmax = float(g.max()) if g.numel() else 0.0
    g_threshold = gmean + float(config.tau) * gstd
    window_bounds = [[int(zs), int(ze)] for (zs, ze, _wt) in windows]
    window_slices = [int(ze - zs) for (zs, ze, _wt) in windows]
    window_tokens = [int(((coords_z >= zs) & (coords_z < ze)).sum().item()) for (zs, ze, _wt) in windows]
    ctx_per_window = [0] * len(windows)
    for w_ in anc_wid:
        if 0 <= w_ < len(ctx_per_window):
            ctx_per_window[w_] += 1
    detail_per_window = [0] * len(windows)
    for j in detail_set:
        zj = int(coords_z[j])
        for wid, (zs, ze, _wt) in enumerate(windows):
            if zs <= zj < ze:
                detail_per_window[wid] += 1
                break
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
        "carve_query_guided": False,
        "carve_qrel_mean": 0.0,
        "carve_qrel_max": 0.0,
        "carve_m_per_window": [int(x) for x in slices_per_window],
        "carve_slices_selected_per_window": [int(x) for x in slices_per_window],
        "carve_soft_alloc": False,
        "carve_drop_size_term": bool(config.drop_size_term),
        "carve_drop_transition_pin": bool(config.drop_transition_pin),
        "carve_force_uniform_windows": bool(config.force_uniform_windows),
        "carve_disable_merge": bool(config.disable_merge),
        "carve_merge_ignore_window": bool(config.merge_ignore_window),
        "carve_rho_profile": [],
        "carve_soft_m_per_window": [int(x) for x in slices_per_window],
        "carve_fast_path": "vectorized",
        "carve_selection_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return _assemble_vectorized(
        n, x_raw, anc_rep, block_memb, block_seg, assign, detail_idx, config, device, meta_extra, ctx
    )
