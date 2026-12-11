from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol

import msgspec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


logger = logging.getLogger(__name__)

DSA_DENSE = "dense"
DSA_SPARSE = "sparse"


class AttentionGraphVariants(Protocol):
    # Capture order is significant when variants share a graph memory pool.
    capture_labels: ClassVar[tuple[str, ...]]

    def select(self, forward_batch: ForwardBatch) -> str:
        """Select one of capture_labels for the batch."""
        ...


@dataclass(frozen=True)
class DsaGraphVariants:
    index_topk: int
    # Dense comes first: the sparse capture peak subsumes its shared-pool storage.
    capture_labels: ClassVar[tuple[str, ...]] = (DSA_DENSE, DSA_SPARSE)

    def select(self, forward_batch: ForwardBatch) -> str:
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
            # Plain decode maintains this host mirror without a D2H sync.
            batch_max_kv_len = int(seq_lens_cpu.max().item())
        elif forward_batch.seq_lens is not None and forward_batch.seq_lens.numel() > 0:
            # Fallback: a single scalar reduction d2h (cheap, per-step).
            batch_max_kv_len = int(forward_batch.seq_lens.max().item())
        else:
            # No length info: be safe and use the correct-for-all sparse graph.
            return DSA_SPARSE
        return DSA_DENSE if batch_max_kv_len <= self.index_topk else DSA_SPARSE


class SeqLenBucketGraphVariants(msgspec.Struct, frozen=True):
    """Graphs keyed by the batch's longest request: the first bucket whose limit
    covers it, else the fallback, which must serve any length."""

    # (label, max_seq_len it serves), ascending.
    graph_limits: tuple[tuple[str, int], ...]
    fallback_label: str

    @property
    def capture_labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.graph_limits) + (self.fallback_label,)

    def select(self, forward_batch: ForwardBatch) -> str:
        # Only the host mirror is read: a device max would sync every replay.
        lengths = forward_batch.seq_lens_cpu
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel() > 0:
            max_seq_len = int(lengths.max())
            for label, limit in self.graph_limits:
                if max_seq_len <= limit:
                    return label
        return self.fallback_label


FP4MX_DEFAULT_GRAPH_LABEL = "fp4_mx_default"
FP4MX_LONG_PIPELINE_GRAPH_LABEL = "fp4_mx_n64_stage1"


def validate_fp4_mx_decode_seq_len_range(
    value: Optional[list[int] | tuple[int, ...]],
) -> Optional[tuple[int, int]]:
    """Validate an operator-supplied prefix-token interval; never invent bounds.

    ``seq_lens_cpu`` contains each request's *current* prefix/cache length for
    the replay (including tokens), not a character count or merely the
    original prompt length. Missing means disabled, not a default threshold.
    We deliberately reject bool even though Python considers it an int.
    """
    if value is None:
        return None
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(endpoint) is not int for endpoint in value)
    ):
        raise ValueError(
            "--triton-attention-fp4-mx-long-decode-seq-len-range requires "
            "exactly two integer endpoints LOW HIGH"
        )
    low, high = value
    if low <= 0 or high < low:
        raise ValueError(
            "--triton-attention-fp4-mx-long-decode-seq-len-range requires "
            "positive ordered endpoints: 0 < LOW <= HIGH"
        )
    return low, high


@dataclass(frozen=True)
class Fp4MxLongGraphVariants:
    """Narrow, explicit cohort eligible for the stage-1 FP4 graph variant.

    ``default_label`` is a separately captured graph with *original* stage
    behavior. It is distinct from ``None`` because every capture_label must be
    materialized; plain buckets outside the opt-in policy still use the old
    one-graph-None path. ``select`` (legacy protocol without bucket context)
    conservatively never picks the fast graph. Replay uses the bucket-aware
    method below when present to avoid confusing padding with real requests.
    """

    interval: tuple[int, int]
    default_label: str = FP4MX_DEFAULT_GRAPH_LABEL
    fast_label: str = FP4MX_LONG_PIPELINE_GRAPH_LABEL
    capture_batch_sizes: frozenset[int] = frozenset({8})
    require_capture_admission: bool = True

    def __post_init__(self) -> None:
        interval = validate_fp4_mx_decode_seq_len_range(self.interval)
        if interval is None:
            raise ValueError(
                "FP4-MX long graph variants require an explicit valid interval; "
                "no implicit default cutoff is defined"
            )
        object.__setattr__(self, "interval", interval)

    @property
    def capture_labels(self) -> tuple[str, str]:
        # The ordinary capture is always available as the fallback. The fast
        # label is initial bs-8 scope only and is never admitted speculatively.
        return (self.default_label, self.fast_label)

    def select(self, forward_batch) -> str:
        return self.default_label

    def select_with_bucket(self, forward_batch, capture_batch_size: int) -> str:
        if (
            type(capture_batch_size) is not int
            or capture_batch_size not in self.capture_batch_sizes
            or getattr(forward_batch, "batch_size", None) != capture_batch_size
        ):
            return self.default_label
        mode = getattr(forward_batch, "forward_mode", None)
        is_decode = getattr(mode, "is_decode", None)
        if not callable(is_decode) or not is_decode():
            return self.default_label
        if getattr(forward_batch, "spec_info", None) is not None:
            return self.default_label

        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        if (
            lengths is None
            or getattr(lengths, "device", None) is None
            or lengths.device.type != "cpu"
            or str(getattr(lengths, "dtype", None)) != "torch.int64"
            or lengths.dim() != 1
            or lengths.numel() != capture_batch_size
        ):
            return self.default_label
        # CPU-resident scalar metadata only. Values are read via CPU iteration,
        # never GPU .item(), .cpu(), .tolist(), .sum() or a global max_seq_len.
        try:
            prefixes = [int(value) for value in lengths]
        except (TypeError, ValueError, AttributeError):
            return self.default_label
        low, high = self.interval
        if not prefixes or any(prefix < low or prefix > high for prefix in prefixes):
            return self.default_label
        return self.fast_label


def create_attention_graph_variants(hf_config) -> Optional[AttentionGraphVariants]:
    from sglang.srt.configs.model_config import (
        get_dsa_index_kpool,
        get_dsa_index_topk,
        is_deepseek_dsa,
    )
    from sglang.srt.utils import is_hip

    if is_hip() and is_deepseek_dsa(hf_config):
        # KPool has no dense-skip path: both variants run the full indexer.
        # Capture it once, keeping the regular DSA dense/sparse split intact.
        if get_dsa_index_kpool(hf_config) > 1:
            return None

        index_topk = get_dsa_index_topk(hf_config)
        logger.info(
            "[dense-decode] DSA dual-graph enabled: capturing "
            "dense (k-only) + sparse (full indexer) decode graphs; "
            "dispatch on batch_max_kv_len vs index_topk=%d.",
            index_topk,
        )
        return DsaGraphVariants(index_topk)
    return None


DSV41_CANDIDATE_FILTERED = "candidate_filtered"
DSV41_CANDIDATE_UNFILTERED = "candidate_unfiltered"
# SGLANG_OPT_DSV41_TARGET_METADATA_EARLY serves these target verify variants.
DSV41_EARLY_VERIFY_VARIANTS = frozenset(
    {DSV41_CANDIDATE_UNFILTERED, DSV41_CANDIDATE_FILTERED}
)


@dataclass(frozen=True)
class Dsv41CandidateGraphVariants:
    """Candidate-indexer graphs keyed by the batch's longest request; a variant
    below its limit skips low-ratio scoring or candidate filtering."""

    # (label, max_seq_len it serves), ascending; the last label is the fallback.
    graph_limits: tuple[tuple[str, int], ...]
    capture_labels: tuple[str, ...]
    verify_extra_tokens: int = 0

    def select(self, forward_batch: ForwardBatch) -> str:
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        max_seq_len = None
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel() > 0:
            max_seq_len = int(lengths.max())
        if max_seq_len is None and self.verify_extra_tokens:
            # Includes acceptance still in flight, without a GPU-to-CPU copy.
            max_seq_len = getattr(
                getattr(forward_batch, "spec_info", None),
                "candidate_max_seq_len_upper_bound",
                None,
            )
        return self.select_for_max_seq_len(max_seq_len)

    def select_for_max_seq_len(self, max_seq_len: Optional[int]) -> str:
        """The variant for a batch whose longest request (before this step's verify
        tokens) is ``max_seq_len``; None, when unknown, takes the fallback."""
        if max_seq_len is not None:
            max_seq_len += self.verify_extra_tokens
            for variant, limit in self.graph_limits:
                if max_seq_len <= limit:
                    return variant
        return DSV41_CANDIDATE_FILTERED


def create_dsv41_candidate_graph_variants(
    model_runner, capture_forward_mode, captured_req_width: int = 0
) -> Optional[Dsv41CandidateGraphVariants]:
    import torch

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.utils import is_gfx95_supported, is_hip

    text_config = model_runner.model_config.hf_text_config
    dspark_target_verify = (
        capture_forward_mode == ForwardMode.TARGET_VERIFY
        and model_runner.spec_algorithm.is_dspark()
        and not model_runner.is_draft_worker
        and captured_req_width > 0
    )
    if not (
        (capture_forward_mode == ForwardMode.DECODE or dspark_target_verify)
        and model_runner.device == "cuda"
        and (
            is_gfx95_supported()
            if is_hip()
            else torch.cuda.get_device_capability(model_runner.gpu_id)[0] >= 10
        )
        and getattr(text_config, "model_type", None) == "deepseek_v41"
        and getattr(text_config, "candidate_source_layer_id", -1) >= 0
    ):
        return None
    span = text_config.candidate_topk_blocks * text_config.candidate_block_size
    if span <= 0:
        return None
    ratios = set(text_config.compress_ratios) & {1, 2}
    topk = text_config.index_topk
    variants = []
    # Verify needs per-query causal top-k, so it always keeps candidate filtering.
    if topk > 0 and ratios and not dspark_target_verify:
        variants.append(("candidate_all", topk * min(ratios)))
        if ratios == {1, 2}:
            variants.append(("candidate_c2_all", topk * 2))
    variants.append((DSV41_CANDIDATE_UNFILTERED, span))
    graph_limits = []
    for variant, limit in variants:
        graph_limits.append((variant, min(limit, span)))
        if limit >= span:
            break
    logger.info(
        "Candidate indexer graph limits: %s; use full filtering above %s.",
        graph_limits,
        span,
    )
    return Dsv41CandidateGraphVariants(
        graph_limits=tuple(graph_limits),
        capture_labels=tuple(v for v, _ in graph_limits) + (DSV41_CANDIDATE_FILTERED,),
        # The verify backend adds this width to committed CPU lengths.
        verify_extra_tokens=captured_req_width if dspark_target_verify else 0,
    )
