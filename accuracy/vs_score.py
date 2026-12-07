"""Shared vertical-slash scoring for the Llama and GLM accuracy variants."""
import torch

VS_SCORE_MODES = ("scheme_b", "fixed_init")
DEFAULT_VS_SCORE_MODE = "scheme_b"


def validate_vs_score_mode(mode: str) -> str:
    if mode not in VS_SCORE_MODES:
        raise ValueError(f"Unknown V/S scoring mode {mode!r}. Choose scheme_b or fixed_init.")
    return mode


def _build_vs_local_band_mask(seq_len: int, row_positions_abs: torch.Tensor, front_window: int, tail_window: int):
    device = row_positions_abs.device
    col_idx = torch.arange(seq_len, device=device)
    front_mask = col_idx.unsqueeze(0) < min(front_window, seq_len)
    tail_start = torch.clamp(row_positions_abs - (tail_window - 1), min=0)
    tail_mask = col_idx.unsqueeze(0) >= tail_start.unsqueeze(1)
    causal_mask = col_idx.unsqueeze(0) <= row_positions_abs.unsqueeze(1)
    return (front_mask | tail_mask) & causal_mask


def _update_vs_slash_acc(slash_acc: torch.Tensor, delta_rows: torch.Tensor, col_offset: int = 0):
    n_rows, sz, width = delta_rows.shape
    seq_len = slash_acc.shape[1]
    row_idx = torch.arange(sz, device=delta_rows.device).unsqueeze(1)
    col_idx = torch.arange(width, device=delta_rows.device).unsqueeze(0)
    diag_idx = col_offset + row_idx + col_idx
    valid = diag_idx < seq_len
    scatter_idx = diag_idx.masked_fill(~valid, 0).reshape(1, -1).expand(n_rows, -1)
    scatter_val = delta_rows.masked_fill(~valid.unsqueeze(0), 0.0).reshape(n_rows, -1)
    slash_acc.scatter_add_(1, scatter_idx, scatter_val)


def _update_vs_column_slot_summary(
    vertical_sum: torch.Tensor,
    vertical_top_val: torch.Tensor,
    vertical_top_row: torch.Tensor,
    slash_sum: torch.Tensor,
    slash_top_val: torch.Tensor,
    slash_top_row: torch.Tensor,
    weights: torch.Tensor,
    slot_id: int,
    post_comp_topk: int,
):
    _, sz, width = weights.shape
    topk = max(1, min(int(post_comp_topk), sz))
    vertical_sum[:, slot_id, :width] += weights.sum(dim=1)

    block_top_val, block_top_row = torch.topk(weights, k=topk, dim=1)
    current_vtop = vertical_top_val[:, slot_id, :width, :]
    current_vrow = vertical_top_row[:, slot_id, :width, :]
    candidate_vtop = torch.cat([current_vtop, block_top_val.permute(0, 2, 1)], dim=-1)
    candidate_vrow = torch.cat([current_vrow, block_top_row.to(current_vrow.dtype).permute(0, 2, 1)], dim=-1)
    new_vtop, new_vidx = torch.topk(candidate_vtop, k=topk, dim=-1)
    vertical_top_val[:, slot_id, :width, :] = new_vtop
    vertical_top_row[:, slot_id, :width, :] = torch.gather(candidate_vrow, dim=-1, index=new_vidx)

    n_rows = weights.shape[0]
    diag_width = slash_sum.shape[-1]
    row_idx = torch.arange(sz, device=weights.device).unsqueeze(1)
    col_idx = torch.arange(width, device=weights.device).unsqueeze(0)
    diag_idx = row_idx + col_idx
    slash_sum[:, slot_id, :].scatter_add_(
        1,
        diag_idx.reshape(1, -1).expand(n_rows, -1),
        weights.reshape(n_rows, -1),
    )

    slash_values = torch.zeros(n_rows, sz, diag_width, dtype=weights.dtype, device=weights.device)
    slash_values.scatter_(2, diag_idx.unsqueeze(0).expand(n_rows, -1, -1), weights)
    block_stop, block_srow = torch.topk(slash_values, k=topk, dim=1)
    block_stop = block_stop.permute(0, 2, 1)
    block_srow = block_srow.to(slash_top_row.dtype).permute(0, 2, 1)
    current_stop = slash_top_val[:, slot_id, :, :]
    current_srow = slash_top_row[:, slot_id, :, :]
    candidate_stop = torch.cat([current_stop, block_stop], dim=-1)
    candidate_srow = torch.cat([current_srow, block_srow], dim=-1)
    new_stop, new_sidx = torch.topk(candidate_stop, k=topk, dim=-1)
    slash_top_val[:, slot_id, :, :] = new_stop
    slash_top_row[:, slot_id, :, :] = torch.gather(candidate_srow, dim=-1, index=new_sidx)


def _vs_row_slot_contrib(slot_sum: torch.Tensor, slot_top_val: torch.Tensor,
                         slot_top_row: torch.Tensor, sz: int):
    n_rows, width = slot_sum.shape
    rest = (slot_sum - slot_top_val.sum(dim=-1)).clamp_min(0.0) / float(max(sz, 1))
    top_contrib = torch.zeros(n_rows, sz, width, dtype=slot_top_val.dtype, device=slot_top_val.device)
    has_top = torch.zeros(n_rows, sz, width, dtype=slot_top_val.dtype, device=slot_top_val.device)
    valid_top = slot_top_row >= 0
    scatter_row = slot_top_row.clamp_min(0).permute(0, 2, 1)
    scatter_val = slot_top_val.masked_fill(~valid_top, 0.0).permute(0, 2, 1)
    top_contrib.scatter_add_(1, scatter_row, scatter_val)
    has_top.scatter_add_(1, scatter_row, valid_top.to(slot_top_val.dtype).permute(0, 2, 1))
    return torch.where(has_top > 0, top_contrib, rest.unsqueeze(1))


def _apply_vs_column_slot_post_compensation(
    vertical_acc: torch.Tensor,
    slash_acc: torch.Tensor,
    vertical_sum: torch.Tensor,
    vertical_top_val: torch.Tensor,
    vertical_top_row: torch.Tensor,
    slash_sum: torch.Tensor,
    slash_top_val: torch.Tensor,
    slash_top_row: torch.Tensor,
    slot_gamma: torch.Tensor,
    block_size: int,
    sz: int,
    post_comp_topk: int,
):
    num_heads, num_slots, _ = vertical_sum.shape
    seq_len = vertical_acc.shape[1]
    diag_width = slash_sum.shape[-1]

    for slot_id in range(num_slots):
        block_id = slot_id // 2
        block_start = block_id * block_size
        if block_start >= seq_len:
            break
        block_end = min(seq_len, block_start + block_size)
        width = block_end - block_start
        if width <= 0:
            continue

        v_sum = vertical_sum[:, slot_id, :width]
        v_top = vertical_top_val[:, slot_id, :width, :]
        v_row = vertical_top_row[:, slot_id, :width, :]
        delta_ratio = slot_gamma[:, :, slot_id] - 1.0
        v_contrib = _vs_row_slot_contrib(v_sum, v_top, v_row, sz)
        vertical_acc[:, block_start:block_end] += (delta_ratio.unsqueeze(-1) * v_contrib).sum(dim=1)

        effective_diag = min(diag_width, seq_len - block_start)
        if effective_diag <= 0:
            continue
        s_sum = slash_sum[:, slot_id, :effective_diag]
        s_top = slash_top_val[:, slot_id, :effective_diag, :]
        s_row = slash_top_row[:, slot_id, :effective_diag, :]
        s_contrib = _vs_row_slot_contrib(s_sum, s_top, s_row, sz)
        row_idx = torch.arange(sz, device=slash_acc.device).unsqueeze(1)
        diag_idx = torch.arange(effective_diag, device=slash_acc.device).unsqueeze(0)
        valid = (diag_idx >= row_idx) & (diag_idx < (row_idx + width))
        s_delta = (delta_ratio.unsqueeze(-1) * s_contrib * valid.unsqueeze(0)).sum(dim=1)
        slash_acc[:, block_start:block_start + effective_diag] += s_delta



def _require_finite(value, label, qk_shape, block_size):
    finite = torch.isfinite(value)
    if not bool(finite.all()):
        index = (~finite).nonzero()[0].tolist()
        raise FloatingPointError(
            f"fixed-init scoring: non-finite {label} at index={index}; "
            f"qk_shape={qk_shape}, block_size={block_size}. "
            "Contribution values are not clipped and no scoring fallback is used."
        )


def _exp_half_shift(value):
    return torch.exp(value.to(torch.float16))


def score_vs(
    qk_vs: torch.Tensor,
    sz: int,
    adaptive_block_size: int,
    front_window: int,
    tail_window: int,
    post_comp_topk: int,
    *,
    vs_score_mode: str = DEFAULT_VS_SCORE_MODE,
    lowbit: bool = False,
):
    """Score a head group with Scheme B or fixed-initial-statistics normalization."""
    fixed_init = validate_vs_score_mode(vs_score_mode) == "fixed_init"
    use_half_shift = lowbit and not fixed_init
    exp_shift = _exp_half_shift if use_half_shift else torch.exp
    output_shape = None
    if qk_vs.dim() == 4:
        batch, heads, _, seq_len = qk_vs.shape
        output_shape = (batch, heads, seq_len)
        qk_vs = qk_vs.reshape(batch * heads, sz, seq_len)
    if not use_half_shift:
        qk_vs = qk_vs.float()

    device = qk_vs.device
    n_rows, _, seq_len = qk_vs.shape
    row_positions = torch.arange(seq_len - sz, seq_len, device=device, dtype=torch.int64)
    local_mask = _build_vs_local_band_mask(seq_len, row_positions, front_window, tail_window)
    base_qk = qk_vs.masked_fill(~local_mask.unsqueeze(0), float("-inf"))
    init_row_max = base_qk.amax(dim=-1)
    local_exp = exp_shift(base_qk - init_row_max.unsqueeze(-1))
    init_row_sumexp = local_exp.sum(dim=-1).clamp_min(1e-30)
    if fixed_init:
        qk_shape = tuple(qk_vs.shape)
        _require_finite(init_row_max, "initial maximum [flattened_head,query]", qk_shape, adaptive_block_size)
        _require_finite(init_row_sumexp, "initial denominator [flattened_head,query]", qk_shape, adaptive_block_size)
    row_max = init_row_max.clone()
    row_sumexp = init_row_sumexp.clone()

    local_weights = local_exp / init_row_sumexp.unsqueeze(-1)
    local_weights.masked_fill_(~local_mask.unsqueeze(0), 0.0)
    vertical_acc = local_weights.sum(dim=1)
    slash_acc = torch.zeros(n_rows, seq_len, dtype=local_weights.dtype, device=device)
    _update_vs_slash_acc(slash_acc, local_weights, col_offset=0)

    num_blocks = (seq_len + adaptive_block_size - 1) // adaptive_block_size
    num_slots = num_blocks * 2
    diag_width = adaptive_block_size + sz - 1
    topk = max(1, min(int(post_comp_topk), sz))
    dtype = local_weights.dtype
    vertical_sum = torch.zeros(n_rows, num_slots, adaptive_block_size, dtype=dtype, device=device)
    vertical_top_val = torch.zeros(n_rows, num_slots, adaptive_block_size, topk, dtype=dtype, device=device)
    vertical_top_row = torch.full((n_rows, num_slots, adaptive_block_size, topk), -1, dtype=torch.long, device=device)
    slash_sum = torch.zeros(n_rows, num_slots, diag_width, dtype=dtype, device=device)
    slash_top_val = torch.zeros(n_rows, num_slots, diag_width, topk, dtype=dtype, device=device)
    slash_top_row = torch.full((n_rows, num_slots, diag_width, topk), -1, dtype=torch.long, device=device)
    if not fixed_init:
        slot_stage_max = torch.empty(n_rows, sz, num_slots, dtype=dtype, device=device)
        slot_stage_sumexp = torch.empty_like(slot_stage_max)
        slot_stage_max.copy_(init_row_max.unsqueeze(-1).expand_as(slot_stage_max))
        slot_stage_sumexp.copy_(init_row_sumexp.unsqueeze(-1).expand_as(slot_stage_sumexp))

    summaries = dict(
        vertical_sum=vertical_sum,
        vertical_top_val=vertical_top_val,
        vertical_top_row=vertical_top_row,
        slash_sum=slash_sum,
        slash_top_val=slash_top_val,
        slash_top_row=slash_top_row,
        post_comp_topk=topk,
    )
    for block_id, block_start in enumerate(range(0, seq_len, adaptive_block_size)):
        block_end = min(seq_len, block_start + adaptive_block_size)
        _update_vs_column_slot_summary(
            weights=local_weights[:, :, block_start:block_end], slot_id=2 * block_id, **summaries,
        )

    candidate_mask = (~local_mask).unsqueeze(0).expand(n_rows, -1, -1)
    for block_id, block_start in enumerate(range(0, seq_len, adaptive_block_size)):
        block_end = min(seq_len, block_start + adaptive_block_size)
        block_mask = candidate_mask[:, :, block_start:block_end]
        if not block_mask.any():
            continue

        block_qk = qk_vs[:, :, block_start:block_end].masked_fill(~block_mask, float("-inf"))
        block_max = block_qk.amax(dim=-1)
        valid = torch.isfinite(block_max)
        new_row_max = torch.where(valid, torch.maximum(row_max, block_max), row_max)
        exp_old_scale = exp_shift(row_max - new_row_max) * row_sumexp
        exp_block_sum = exp_shift(block_qk - new_row_max.unsqueeze(-1)).sum(dim=-1)
        row_sumexp = torch.where(valid, exp_old_scale + exp_block_sum, row_sumexp)
        row_max = torch.where(valid, new_row_max, row_max)

        candidate_slot = block_id * 2 + 1
        if fixed_init:
            ref_max, ref_sumexp = init_row_max, init_row_sumexp
        else:
            slot_stage_max[:, :, candidate_slot] = row_max
            slot_stage_sumexp[:, :, candidate_slot] = row_sumexp
            ref_max, ref_sumexp = row_max, row_sumexp
        weights = exp_shift(block_qk - ref_max.unsqueeze(-1)) / ref_sumexp.unsqueeze(-1)
        weights.masked_fill_(~block_mask, 0.0)
        vertical_acc[:, block_start:block_end] += weights.sum(dim=1)
        _update_vs_slash_acc(slash_acc, weights, col_offset=block_start)
        _update_vs_column_slot_summary(weights=weights, slot_id=candidate_slot, **summaries)

    if fixed_init:
        _require_finite(row_max, "final maximum [flattened_head,query]", qk_shape, adaptive_block_size)
        _require_finite(row_sumexp, "final denominator [flattened_head,query]", qk_shape, adaptive_block_size)
        _require_finite(vertical_sum, "vertical summary [flattened_head,slot,column]; block=slot//2", qk_shape, adaptive_block_size)
        _require_finite(slash_sum, "slash summary [flattened_head,slot,diagonal]; block=slot//2", qk_shape, adaptive_block_size)
        row_gamma = torch.exp(init_row_max - row_max) * init_row_sumexp / row_sumexp.clamp_min(1e-30)
        _require_finite(row_gamma, "correction [flattened_head,query]", qk_shape, adaptive_block_size)
        slot_gamma = row_gamma.unsqueeze(-1).expand(-1, -1, num_slots)
    else:
        slot_gamma = (
            exp_shift(slot_stage_max - row_max.unsqueeze(-1))
            * slot_stage_sumexp / row_sumexp.unsqueeze(-1).clamp_min(1e-30)
        )
    _apply_vs_column_slot_post_compensation(
        vertical_acc=vertical_acc,
        slash_acc=slash_acc,
        slot_gamma=slot_gamma,
        block_size=adaptive_block_size,
        sz=sz,
        **summaries,
    )
    if fixed_init:
        _require_finite(vertical_acc, "corrected vertical [flattened_head,column]", qk_shape, adaptive_block_size)
        _require_finite(slash_acc, "corrected slash [flattened_head,diagonal]", qk_shape, adaptive_block_size)
    vertical_acc.clamp_min_(0.0)
    slash_acc.clamp_min_(0.0)
    if output_shape is not None:
        return vertical_acc.view(output_shape), slash_acc.view(output_shape)
    return vertical_acc, slash_acc
