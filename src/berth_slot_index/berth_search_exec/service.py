"""M4 服务门面：单条与批量拼批泊位检索执行（严格只读当前活跃世代）。"""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

from berth_slot_index.core.quay_wal_store import TerminalIndexConfig, load_terminal_config
from berth_slot_index.draft_inverted_seg.service import DraftInvertedSegService
from berth_slot_index.quay_epoch_catalog.contracts import EpochNotFoundError
from berth_slot_index.quay_epoch_catalog.service import QuayEpochCatalogService
from .contracts import (
    BatchSearchResponse,
    BerthSearchQuery,
    BerthSearchResponse,
)
from .rank_fusion import execute_single_query, stable_softmax_probabilities


class BerthSearchExecService:
    """只读取 SQLite WAL 当前活跃世代快照执行可泊窗口排序检索。

    检索结果按 `(active_epoch_id, lock_version, query)` 缓存：任何发布、定向撤船、
    封港回滚或墓碑合并都会原子推进活跃指针的 `lock_version`，因此旧世代命中在新
    世代下自然失配并作废；返回命中前再复核一次活跃指针，若期间发生了世代切换
    则丢弃本次缓存值，确保后续检索永远反映最新档期（不返回上游更新前的旧命中）。
    """

    def __init__(
        self,
        catalog: QuayEpochCatalogService,
        config: TerminalIndexConfig | None = None,
        cache_capacity: int = 512,
    ) -> None:
        self.catalog = catalog
        self.config = config or load_terminal_config()
        self.seg_service = DraftInvertedSegService(self.config)
        self._cache_capacity = max(0, int(cache_capacity))
        self._cache: "OrderedDict[tuple[int, int, tuple[object, ...]], BerthSearchResponse]" = OrderedDict()

    def invalidate_cache(self, epoch_id: int | None = None, lock_version: int | None = None) -> int:
        """显式作废缓存命中；可按世代号/锁版本精确清理，留空则清空全部。"""
        if epoch_id is None and lock_version is None:
            dropped = len(self._cache)
            self._cache.clear()
            return dropped
        stale = [
            key
            for key in self._cache
            if (epoch_id is not None and key[0] != epoch_id)
            or (lock_version is not None and key[1] != lock_version)
        ]
        for key in stale:
            self._cache.pop(key, None)
        return len(stale)

    def _cache_get(
        self,
        key: tuple[int, int, tuple[object, ...]],
    ) -> BerthSearchResponse | None:
        if self._cache_capacity == 0:
            return None
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
        return cached

    def _cache_put(
        self,
        key: tuple[int, int, tuple[object, ...]],
        response: BerthSearchResponse,
    ) -> None:
        if self._cache_capacity == 0:
            return
        self._cache[key] = response
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_capacity:
            self._cache.popitem(last=False)

    def _load_active(self) -> tuple[int, int, object] | None:
        """一次性读取活跃指针与对应世代快照；返回 (epoch_id, lock_version, snapshot)。"""
        pointer = self.catalog.get_active_pointer()
        if pointer is None:
            return None
        snapshot = self.catalog.load_epoch_snapshot(pointer.active_epoch_id)
        return pointer.active_epoch_id, pointer.lock_version, snapshot

    @staticmethod
    def _query_cache_key(
        epoch_id: int,
        lock_version: int,
        query: BerthSearchQuery,
    ) -> tuple[int, int, tuple[object, ...]]:
        """构造与查询语义等价且必定可哈希的缓存键（容忍非规范 list 型标签输入）。"""
        return (
            epoch_id,
            lock_version,
            (
                query.query_id,
                query.required_draft_m,
                query.min_cranes,
                query.min_reefer_plugs,
                query.window_start_utc,
                query.window_end_utc,
                query.quay_filter,
                tuple(str(tag) for tag in query.cargo_keywords),
                query.require_ukc_margin,
                query.top_k,
                query.score_scale,
            ),
        )

    def search_single(self, query: BerthSearchQuery) -> BerthSearchResponse:
        try:
            active = self._load_active()
        except EpochNotFoundError:
            active = None
        if active is None:
            return self._empty_epoch_response(query)
        epoch_id, lock_version, snapshot = active
        cache_key = self._query_cache_key(epoch_id, lock_version, query)
        cached = self._cache_get(cache_key)
        if cached is not None:
            # 命中后再核验一次活跃指针：若期间上游已发布/撤船/回滚，旧命中立即作废重算
            if self._pointer_still(epoch_id, lock_version):
                return cached
            self._cache.pop(cache_key, None)
            recheck = self._load_active()
            if recheck is None:
                return self._empty_epoch_response(query)
            epoch_id, lock_version, snapshot = recheck
            cache_key = self._query_cache_key(epoch_id, lock_version, query)
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached
        response = execute_single_query(
            snapshot=snapshot,
            query=query,
            config=self.config,
            seg_service=self.seg_service,
        )
        self._cache_put(cache_key, response)
        return response

    def _pointer_still(self, epoch_id: int, lock_version: int) -> bool:
        pointer = self.catalog.get_active_pointer()
        return (
            pointer is not None
            and pointer.active_epoch_id == epoch_id
            and pointer.lock_version == lock_version
        )

    @staticmethod
    def _empty_epoch_response(query: BerthSearchQuery) -> BerthSearchResponse:
        return BerthSearchResponse(
            query_id=query.query_id,
            active_epoch_id=0,
            segment_digest="",
            total_live_docs=0,
            candidate_count=0,
            hits=(),
            empty_reason="NO_ACTIVE_EPOCH_PUBLISHED",
        )

    def search_batch(self, queries: Sequence[BerthSearchQuery]) -> BatchSearchResponse:
        """批量检索：固定同一活跃世代快照并逐条独立评分，保证严格拼批不变性（TRAP-43）。"""
        if not queries:
            ptr = self.catalog.get_active_pointer()
            return BatchSearchResponse(
                active_epoch_id=ptr.active_epoch_id if ptr else 0,
                segment_digest="",
                responses=(),
            )
        try:
            active = self._load_active()
        except EpochNotFoundError:
            active = None
        if active is None:
            empty_resps = tuple(self._empty_epoch_response(q) for q in queries)
            return BatchSearchResponse(
                active_epoch_id=0,
                segment_digest="",
                responses=empty_resps,
            )

        epoch_id, lock_version, snapshot = active
        resolved: list[BerthSearchResponse] = []
        for q in queries:
            cache_key = self._query_cache_key(epoch_id, lock_version, q)
            cached = self._cache_get(cache_key)
            if cached is None:
                cached = execute_single_query(
                    snapshot=snapshot,
                    query=q,
                    config=self.config,
                    seg_service=self.seg_service,
                )
                self._cache_put(cache_key, cached)
            resolved.append(cached)
        return BatchSearchResponse(
            active_epoch_id=epoch_id,
            segment_digest=snapshot.segment.segment_digest,
            responses=tuple(resolved),
        )

    def calibrate_scores(self, logits: Sequence[float]) -> list[float]:
        return stable_softmax_probabilities(logits, temperature=self.config.softmax_temperature)
