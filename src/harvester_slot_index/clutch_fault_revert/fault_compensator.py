"""Mechanical fault triage and transactional revert compensation engine."""

from __future__ import annotations

import uuid
from typing import Any

from harvester_slot_index.core.harvest_wal_db import HarvestWalDB
from harvester_slot_index.county_grid_shard.service import CountyGridShardService
from harvester_slot_index.harvest_epoch_swap.service import HarvestEpochSwapService
from harvester_slot_index.harvest_sync_audit.service import HarvestSyncAuditService

from .contracts import (
    DEFAULT_FAULT_THRESHOLDS,
    FAULT_CODES,
    FaultReport,
    FaultSeverity,
    RevertOrder,
)


DEFAULT_SOFT_DOWNWEIGHT = 0.6
DEFAULT_SLIGHT_DRIFT_MARGIN = 0.10


def classify_fault_severity(
    report: FaultReport,
    thresholds: dict[str, Any] | None = None,
) -> tuple[FaultSeverity, bool, str]:
    """Evaluate fault code and sensor telemetry to determine severity and tombstone permanence.

    Only configured failure codes (or a *substantial* telemetry breach) earn a permanent ban.
    A marginal ("slight drift") breach of a non-failure code is isolated with a non-permanent
    marker that down-weights recall; it is never promoted into a forever-ban.
    """
    cfg = thresholds or DEFAULT_FAULT_THRESHOLDS
    code = report.fault_code.strip().upper()
    if code not in FAULT_CODES:
        raise ValueError(f"Unknown fault_code={report.fault_code!r}")
    if not report.machine_id.strip():
        raise ValueError("machine_id must be non-empty for fault revert")

    permanent_codes = {str(c).upper() for c in cfg.get("permanent_fault_codes", ())}
    margin = max(0.0, float(cfg.get("slight_drift_margin", DEFAULT_SLIGHT_DRIFT_MARGIN)))
    t = report.telemetry
    telemetry_notes: list[str] = []
    substantial_breach = False
    marginal_breach = False

    def _relate(value: float, limit: float, higher_is_worse: bool) -> None:
        nonlocal substantial_breach, marginal_breach
        if limit <= 0:
            return
        if higher_is_worse:
            if value < limit:
                return
            excess = (value - limit) / limit
        else:
            if value >= limit:
                return
            excess = (limit - value) / limit
        if excess >= margin:
            substantial_breach = True
        else:
            marginal_breach = True

    if t is not None:
        _relate(t.clutch_slip_ratio, float(cfg.get("clutch_slip_critical", 0.35)), higher_is_worse=True)
        if t.clutch_slip_ratio > 0:
            telemetry_notes.append(f"clutch_slip={t.clutch_slip_ratio:.2f}")
        _relate(t.hydraulic_pressure_mpa, float(cfg.get("hydraulic_pressure_min_mpa", 8.5)), higher_is_worse=False)
        if t.hydraulic_pressure_mpa < float(cfg.get("hydraulic_pressure_min_mpa", 8.5)):
            telemetry_notes.append(f"hydraulic_mpa={t.hydraulic_pressure_mpa:.2f}")
        _relate(
            t.gearbox_vibration_mm_s,
            float(cfg.get("gearbox_vibration_max_mm_s", 14.0)),
            higher_is_worse=True,
        )
        if t.gearbox_vibration_mm_s > 0:
            telemetry_notes.append(f"vibration_mm_s={t.gearbox_vibration_mm_s:.2f}")

    note = report.reason
    if telemetry_notes:
        note = f"{report.reason} ({', '.join(telemetry_notes)})"

    if code in permanent_codes or substantial_breach:
        return FaultSeverity.CRITICAL, True, note
    if marginal_breach:
        return FaultSeverity.DEGRADED, False, note
    if code == "ENGINE_OVERHEAT_MINOR":
        return FaultSeverity.DEGRADED, False, note
    return FaultSeverity.ADVISORY, False, note


def recommission_machine(
    machine_id: str,
    wal_db: HarvestWalDB,
    shard_service: CountyGridShardService,
    epoch_swap_service: HarvestEpochSwapService,
    audit_service: HarvestSyncAuditService,
) -> dict[str, Any]:
    """Re-admit a lightly-degraded machine after a trial repair and refresh the fingerprint.

    Refuses to clear a permanent tombstone: a hard mechanical failure must be re-published as a
    new epoch (history lineage is preserved) rather than resurrected in place.
    """
    mid = machine_id.strip()
    if not mid:
        raise ValueError("machine_id must be non-empty for recommission")

    record = wal_db.list_tombstones().get(mid)
    if record is not None and bool(record.get("permanent")):
        raise ValueError(
            f"Machine {mid} holds a permanent tombstone; recommission requires a new healthy epoch re-publish"
        )

    had_marker = wal_db.clear_tombstone(mid)
    shard_service.clear_marker(mid)
    refresh = epoch_swap_service.refresh_active_fingerprint(
        reason=f"RECOMMISSION: {mid}",
        machine_id=mid,
    )
    voucher = audit_service.record_voucher(
        event_type="FAULT_RECOMMISSION",
        epoch_id=refresh.active_epoch,
        previous_epoch=refresh.previous_epoch,
        config_hash=refresh.config_hash,
        machine_id=mid,
        detail={"had_marker": had_marker, "reason": "Trial repair recommission"},
    )
    return {
        "machine_id": mid,
        "had_marker": had_marker,
        "active_epoch": refresh.active_epoch,
        "config_hash": refresh.config_hash,
        "voucher_id": voucher.event_id,
        "voucher_digest": voucher.voucher_digest,
    }


def execute_fault_compensation(
    report: FaultReport,
    wal_db: HarvestWalDB,
    shard_service: CountyGridShardService,
    epoch_swap_service: HarvestEpochSwapService,
    audit_service: HarvestSyncAuditService,
    thresholds: dict[str, Any] | None = None,
) -> RevertOrder:
    """Triage a fault and apply the matching compensation path, returning an audit-backed order.

    * Permanent (hard mechanical failure): hard-ban tombstone, healthy-epoch rollback, and a
      second compaction of the restored epoch so the faulty machine never resurrects.
    * Non-permanent (advisory / degraded / hard-sensor-breach on a non-failure code): never a
      hard ban. The marker clamps recall with a soft down-weight and the active fingerprint is
      refreshed atomically so no module serves a stale config_hash.
    """
    severity, permanent, enriched_reason = classify_fault_severity(report, thresholds=thresholds)
    cfg = thresholds or DEFAULT_FAULT_THRESHOLDS
    state_before = wal_db.get_epoch_state()
    prev_epoch = str(state_before["active_epoch"])

    downweight = float(cfg.get("soft_downweight", DEFAULT_SOFT_DOWNWEIGHT))
    tombstone_row = wal_db.write_tombstone(
        machine_id=report.machine_id,
        fault_code=report.fault_code.strip().upper(),
        reason=enriched_reason,
        reverted_epoch=prev_epoch,
        permanent=permanent,
    )
    shard_service.set_soft_downweight(downweight)
    compaction_before = shard_service.add_tombstone(
        machine_id=report.machine_id,
        fault_code=tombstone_row["fault_code"],
        reason=enriched_reason,
        reverted_epoch=prev_epoch,
        permanent=permanent,
        created_at=tombstone_row["created_at"],
    )

    removed_total = compaction_before.postings_removed
    active_epoch = prev_epoch
    config_hash = str(state_before["config_hash"])
    circuit_open = bool(state_before["circuit_open"])

    if permanent:
        if report.trigger_epoch_rollback:
            swap_res = epoch_swap_service.rollback_to_healthy(
                reason=f"{tombstone_row['fault_code']}: {enriched_reason}",
                machine_id=report.machine_id,
            )
            active_epoch = swap_res.active_epoch
            config_hash = swap_res.config_hash
            circuit_open = swap_res.circuit_open
            # Compact restored epoch too so the faulty harvester never resurrects
            compaction_after = shard_service.compact_active_shards()
            removed_total += compaction_after.postings_removed
        else:
            # No rollback requested, but still refresh the fingerprint atomically.
            refresh_res = epoch_swap_service.refresh_active_fingerprint(
                reason=f"{tombstone_row['fault_code']}: {enriched_reason}",
                machine_id=report.machine_id,
            )
            config_hash = refresh_res.config_hash
            active_epoch = refresh_res.active_epoch
            circuit_open = refresh_res.circuit_open
    else:
        # Non-fatal: keep the generation, but invalidate every stale fingerprint atomically.
        refresh_res = epoch_swap_service.refresh_active_fingerprint(
            reason=f"{tombstone_row['fault_code']}: {enriched_reason}",
            machine_id=report.machine_id,
        )
        config_hash = refresh_res.config_hash
        active_epoch = refresh_res.active_epoch
        circuit_open = refresh_res.circuit_open

    order_id = f"rev-{uuid.uuid4().hex[:10]}"
    voucher = audit_service.record_voucher(
        event_type="FAULT_REVERT",
        epoch_id=active_epoch,
        previous_epoch=prev_epoch,
        config_hash=config_hash,
        machine_id=report.machine_id,
        detail={
            "order_id": order_id,
            "fault_code": tombstone_row["fault_code"],
            "severity": severity.value,
            "permanent_tombstone": permanent,
            "downweight": None if permanent else downweight,
            "postings_removed": removed_total,
            "circuit_open": circuit_open,
            "reason": enriched_reason,
        },
    )

    return RevertOrder(
        order_id=order_id,
        machine_id=report.machine_id,
        fault_code=tombstone_row["fault_code"],
        severity=severity,
        permanent_tombstone=permanent,
        reverted_from_epoch=prev_epoch,
        active_epoch=active_epoch,
        config_hash=config_hash,
        postings_removed=removed_total,
        circuit_open=circuit_open,
        voucher_id=voucher.event_id,
        voucher_digest=voucher.voucher_digest,
        reason=enriched_reason,
        downweight=None if permanent else downweight,
        isolation="HARD_BAN" if permanent else "SOFT_DOWNWEIGHT",
    )
