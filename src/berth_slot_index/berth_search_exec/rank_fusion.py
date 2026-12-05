"""M4 秩融合引擎：数值稳定 BM25+水深适配多特征打分、Softmax 校准与防溢出保护。"""

from __future__ import annotations

import math
from typing import Any, Sequence

from berth_slot_index.core.quay_wal_store import TerminalIndexConfig, parse_utc_timestamp
from berth_slot_index.draft_inverted_seg.contracts import InvertedSegmentSnapshot
from berth_slot_index.draft_inverted_seg.service import DraftInvertedSegService
from berth_slot_index.quay_epoch_catalog.contracts import EpochSnapshot
from berth_slot_index.vessel_delta_ingest.contracts import BerthSlotSpec
from .contracts import (
    BerthSearchHit,
    BerthSearchQuery,
    BerthSearchResponse,
    FeatureScoreBreakdown,
)


def stable_softmax_probabilities(
    raw_logits: Sequence[float],
    temperature: float = 1.0,
) -> list[float]:
    """数值稳定 max-shift Softmax 概率校准（TRAP-31 & TRAP-50）。

    在极端得分尺度（如 ±1e4）下先除以安全温度并减去最大值，
    同时拦截 NaN/Inf 与空序列，保证概率和为 1.0 且永不 OverflowError。
    """
    if not raw_logits:
        return []
    safe_temp = max(1e-6, temperature if math.isfinite(temperature) else 1.0)
    cleaned: list[float] = []
    for val in raw_logits:
        if not math.isfinite(val):
            cleaned.append(0.0)
        else:
            cleaned.append(val / safe_temp)

    max_logit = max(cleaned)
    exps: list[float] = []
    for val in cleaned:
        shifted = val - max_logit
        # 截断极小负值避免下溢产生 denormal 浮点噪声
        if shifted < -700.0:
            exps.append(0.0)
        else:
            exps.append(math.exp(shifted))

    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(cleaned)
        return [uniform for _ in cleaned]
    return [val / denom for val in exps]


def compute_bm25_score(
    slot_key: str,
    query_terms: Sequence[str],
    segment: InvertedSegmentSnapshot,
    k1: float,
    b: float,
) -> float:
    """针对倒排索引段计算单个泊位文档的 BM25 文本/特征相关性得分（TRAP-31 & TRAP-50）。"""
    if not query_terms or segment.doc_count <= 0 or segment.avg_doc_len <= 0.0:
        return 0.0
    doc_len = segment.doc_lengths.get(slot_key, 0)
    if doc_len <= 0:
        return 0.0

    total_docs = segment.doc_count
    avgdl = segment.avg_doc_len
    score = 0.0
    for term in query_terms:
        entries = segment.postings.get(term)
        if not entries:
            continue
        tf = 0
        for entry in entries:
            if entry.slot_key == slot_key:
                tf = entry.tf
                break
        if tf <= 0:
            continue
        df = segment.term_df.get(term, len(entries))
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
        if denom > 0.0:
            score += idf * (tf * (k1 + 1.0)) / denom
    return score


def compute_window_overlap_seconds(
    slot: BerthSlotSpec,
    window_start_utc: str,
    window_end_utc: str,
) -> tuple[float, float]:
    """返回目标靠泊窗与候选档期半开区间的 (有效重合秒数, 目标窗总秒数)。"""
    q_start = parse_utc_timestamp(window_start_utc)
    q_end = parse_utc_timestamp(window_end_utc)
    q_dur = (q_end - q_start).total_seconds()
    if q_dur <= 0.0:
        return 0.0, 0.0
    s_start = parse_utc_timestamp(slot.start_ts_utc)
    s_end = parse_utc_timestamp(slot.end_ts_utc)
    inter_start = max(q_start, s_start)
    inter_end = min(q_end, s_end)
    inter_sec = (inter_end - inter_start).total_seconds()
    if inter_sec <= 0.0:
        return 0.0, q_dur
    return inter_sec, q_dur


def compute_window_overlap_ratio(
    slot: BerthSlotSpec,
    window_start_utc: str | None,
    window_end_utc: str | None,
) -> float:
    """计算目标靠泊时间窗与候选泊位半开档期的重叠占比 ∈ [0, 1]。"""
    if not window_start_utc or not window_end_utc:
        return 1.0
    inter_sec, q_dur = compute_window_overlap_seconds(slot, window_start_utc, window_end_utc)
    if q_dur <= 0.0 or inter_sec <= 0.0:
        return 0.0
    return min(1.0, inter_sec / q_dur)


def _select_candidate_slots(
    snapshot: EpochSnapshot,
    query: BerthSearchQuery,
    config: TerminalIndexConfig,
    seg_service: DraftInvertedSegService,
) -> tuple[list[BerthSlotSpec], str | None]:
    """基于活跃世代倒排段召回并执行硬约束过滤（严格排除墓碑，TRAP-50 & TRAP-53）。"""
    live_slots = snapshot.live_slots()
    if not live_slots or snapshot.segment.doc_count == 0:
        return [], "EMPTY_ACTIVE_EPOCH"

    effective_draft = query.required_draft_m + (
        config.under_keel_safety_m if query.require_ukc_margin else 0.0
    )
    if not math.isfinite(effective_draft) or effective_draft > config.draft_max_m:
        return [], "REQUIRED_DRAFT_EXCEEDS_TERMINAL_LIMIT"

    # 先通过水深桶倒排链做 O(1) 粗召回，再做精确物理过滤
    draft_token = seg_service.required_draft_bucket_token(
        query.required_draft_m,
        include_ukc=query.require_ukc_margin,
    )
    posted_keys = set(seg_service.lookup_term_postings(snapshot.segment, draft_token))
    if not posted_keys:
        return [], "NO_BERTH_MEETS_DRAFT_BUCKET"

    if query.quay_filter:
        quay_keys = set(
            seg_service.lookup_term_postings(
                snapshot.segment,
                f"quay:{query.quay_filter.lower()}",
            )
        )
        posted_keys &= quay_keys
        if not posted_keys:
            return [], "NO_BERTH_IN_REQUESTED_QUAY"

    if query.window_start_utc and query.window_end_utc:
        hour_tokens = seg_service.query_hour_tokens(query.window_start_utc, query.window_end_utc)
        if not hour_tokens:
            return [], "INVALID_QUERY_TIME_WINDOW"
        hour_union: set[str] = set()
        for htok in hour_tokens:
            hour_union.update(seg_service.lookup_term_postings(snapshot.segment, htok))
        posted_keys &= hour_union
        if not posted_keys:
            return [], "NO_BERTH_IN_TIME_WINDOW"

    live_by_key = {slot.slot_key: slot for slot in live_slots}
    min_overlap_sec = float(config.min_duration_minutes) * 60.0
    candidates: list[BerthSlotSpec] = []
    for key in sorted(posted_keys):
        slot = live_by_key.get(key)
        if slot is None or slot.is_tombstone:
            continue
        if slot.draft_depth_m + 1e-9 < effective_draft:
            continue
        if slot.crane_count < query.min_cranes:
            continue
        if slot.reefer_plugs < query.min_reefer_plugs:
            continue
        if query.window_start_utc and query.window_end_utc:
            # 擦边一秒不算可泊：有效重合不足最低作业时长门槛的档期直接剔除
            inter_sec, _ = compute_window_overlap_seconds(
                slot, query.window_start_utc, query.window_end_utc
            )
            if inter_sec < min_overlap_sec:
                continue
        candidates.append(slot)

    if not candidates:
        return [], "NO_BERTH_MATCHES_CONSTRAINTS"
    return candidates, None


def _apply_quay_dispersion(
    ranked_rows: list[tuple[Any, ...]],
    top_k: int,
    max_same_quay_run: int,
) -> list[tuple[Any, ...]]:
    """在已按覆盖档位+融合得分排定的候选序列上做码头分散，保证前列不被同码头扎堆占满。

    规则：从头扫描完整有序候选，若当前码头已在结果尾部连续出现 `max_same_quay_run` 次，
    则跳过它、优先取其后首个不同码头的候选；只有在无其他码头候选可选时才允许继续同码头。
    被跳过的候选保留在原相对位次之后，不会凭空消失（top_k 足够时可继续被取用）。
    该变换仅重排已打分行的取样顺序，不改变任何行的 fused_score / calibrated_prob 计算，
    因而严格保持单条与批量拼批结果一致（TRAP-43）。
    """
    if top_k <= 0 or max_same_quay_run <= 0:
        return ranked_rows[: max(0, top_k)]
    remaining = list(ranked_rows)
    picked: list[tuple[Any, ...]] = []
    run_quay: str | None = None
    run_len = 0
    while remaining and len(picked) < top_k:
        chosen_idx = 0
        if run_quay is not None and run_len >= max_same_quay_run:
            for idx, row in enumerate(remaining):
                if row[0].quay_code != run_quay:
                    chosen_idx = idx
                    break
        chosen = remaining.pop(chosen_idx)
        quay = chosen[0].quay_code
        if quay == run_quay:
            run_len += 1
        else:
            run_quay = quay
            run_len = 1
        picked.append(chosen)
    return picked


def execute_single_query(
    snapshot: EpochSnapshot,
    query: BerthSearchQuery,
    config: TerminalIndexConfig,
    seg_service: DraftInvertedSegService,
) -> BerthSearchResponse:
    """独立执行单条可泊窗口检索，绝不引用外部批次统计（保证 TRAP-43 拼批不变性）。"""
    live_count = len(snapshot.live_slots())
    candidates, empty_reason = _select_candidate_slots(snapshot, query, config, seg_service)
    if empty_reason is not None or not candidates:
        return BerthSearchResponse(
            query_id=query.query_id,
            active_epoch_id=snapshot.metadata.epoch_id,
            segment_digest=snapshot.segment.segment_digest,
            total_live_docs=live_count,
            candidate_count=0,
            hits=(),
            empty_reason=empty_reason or "NO_HITS",
        )

    query_terms: list[str] = []
    for kw in query.cargo_keywords:
        query_terms.extend(seg_service.query_keywords(kw))
    if query.quay_filter:
        query_terms.append(f"quay:{query.quay_filter.lower()}")
    dedup_terms = tuple(dict.fromkeys(query_terms))

    effective_draft = query.required_draft_m + (
        config.under_keel_safety_m if query.require_ukc_margin else 0.0
    )
    safe_scale = query.score_scale if (math.isfinite(query.score_scale) and query.score_scale > 0.0) else 1.0

    scored_rows: list[tuple[BerthSlotSpec, float, float, float, float, float, float, float, float]] = []
    for slot in candidates:
        bm25_raw = compute_bm25_score(
            slot_key=slot.slot_key,
            query_terms=dedup_terms,
            segment=snapshot.segment,
            k1=config.bm25_k1,
            b=config.bm25_b,
        )
        # 饱和单调变换 bm25 / (1 + bm25)，完全独立于其他查询，避免批间归一化泄漏
        bm25_norm = bm25_raw / (1.0 + bm25_raw) if bm25_raw > 0.0 else 0.0

        draft_margin = max(0.0, slot.draft_depth_m - effective_draft)
        # 适度水深裕量最优（保留安全裕量同时不过度浪费深水大泊位）
        draft_utility = math.exp(-abs(draft_margin - 1.2) / 3.5)

        crane_fit = min(1.0, slot.crane_count / max(1.0, float(query.min_cranes + 2)))
        if query.min_reefer_plugs <= 0:
            reefer_headroom = min(1.0, slot.reefer_plugs / 600.0)
        else:
            reefer_headroom = min(1.0, slot.reefer_plugs / max(1.0, float(query.min_reefer_plugs * 1.5)))

        overlap_sec, q_dur = (0.0, 0.0)
        if query.window_start_utc and query.window_end_utc:
            overlap_sec, q_dur = compute_window_overlap_seconds(
                slot,
                query.window_start_utc,
                query.window_end_utc,
            )
            overlap_ratio = (
                min(1.0, overlap_sec / q_dur) if q_dur > 0.0 and overlap_sec > 0.0 else 0.0
            )
            coverage_tier = (
                "FULL"
                if overlap_ratio >= config.search_full_window_coverage_ratio
                else "SHORT"
            )
        else:
            overlap_ratio = compute_window_overlap_ratio(
                slot,
                query.window_start_utc,
                query.window_end_utc,
            )
            coverage_tier = "UNSPECIFIED"

        fused = (
            config.weight_bm25 * bm25_norm
            + config.weight_draft * draft_utility
            + config.weight_crane * crane_fit
            + config.weight_reefer * reefer_headroom
            + config.weight_window * overlap_ratio
        ) * safe_scale

        scored_rows.append(
            (
                slot,
                bm25_raw,
                bm25_norm,
                draft_margin,
                draft_utility,
                crane_fit,
                reefer_headroom,
                overlap_ratio,
                fused,
                overlap_sec,
                coverage_tier,
            )
        )

    # 确定性排序（TRAP-53）：先按时间窗覆盖档位分层（重合充分的整段永远先于末段短档），
    # 同层内再按融合得分降序、水深裕量降序、靠泊开始时间升序、slot_key 字典序决胜。
    scored_rows.sort(
        key=lambda row: (
            0 if row[10] == "FULL" else (1 if row[10] == "SHORT" else 0),
            -round(row[8], 9),
            -round(row[3], 6),
            row[0].start_ts_utc,
            row[0].slot_key,
        )
    )
    top_rows = _apply_quay_dispersion(scored_rows, query.top_k, config.search_quay_dispersion_max_run)
    probs = stable_softmax_probabilities(
        [row[8] for row in top_rows],
        temperature=config.softmax_temperature,
    )

    hits: list[BerthSearchHit] = []
    for idx, (row, prob) in enumerate(zip(top_rows, probs), start=1):
        slot = row[0]
        breakdown = FeatureScoreBreakdown(
            bm25_raw=row[1],
            bm25_norm=row[2],
            draft_margin_m=row[3],
            draft_utility=row[4],
            crane_fit=row[5],
            reefer_headroom=row[6],
            window_overlap_ratio=row[7],
            fused_score=row[8],
            calibrated_prob=prob,
            window_overlap_seconds=row[9],
            window_coverage_tier=row[10],
        )
        hits.append(
            BerthSearchHit(
                rank=idx,
                slot_key=slot.slot_key,
                quay_code=slot.quay_code,
                berth_no=slot.berth_no,
                vessel_imo=slot.vessel_imo,
                voyage_code=slot.voyage_code,
                start_ts_utc=slot.start_ts_utc,
                end_ts_utc=slot.end_ts_utc,
                draft_depth_m=slot.draft_depth_m,
                crane_count=slot.crane_count,
                reefer_plugs=slot.reefer_plugs,
                cargo_tags=slot.cargo_tags,
                scores=breakdown,
            )
        )

    return BerthSearchResponse(
        query_id=query.query_id,
        active_epoch_id=snapshot.metadata.epoch_id,
        segment_digest=snapshot.segment.segment_digest,
        total_live_docs=live_count,
        candidate_count=len(candidates),
        hits=tuple(hits),
        empty_reason=None,
    )
