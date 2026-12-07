"""Service facade for threshing clutch / hydraulic fault withdrawal and rollback."""

from __future__ import annotations

from typing import Any

from harvester_slot_index.core.harvest_wal_db import HarvestWalDB
from harvester_slot_index.county_grid_shard.service import CountyGridShardService
from harvester_slot_index.harvest_epoch_swap.service import HarvestEpochSwapService
from harvester_slot_index.harvest_sync_audit.service import HarvestSyncAuditService

from .contracts import (
    DEFAULT_FAULT_THRESHOLDS,
    FaultReport,
    FaultSeverity,
    FaultTelemetry,
    RevertOrder,
)
from .fault_compensator import (
    classify_fault_severity,
    execute_fault_compensation,
    recommission_machine,
)


class ClutchFaultRevertService:
    """Executes bad-harvester withdrawal, tombstone persistence, and epoch rollback."""

    def __init__(
        self,
        wal_db: HarvestWalDB,
        shard_service: CountyGridShardService,
        epoch_swap_service: HarvestEpochSwapService,
        audit_service: HarvestSyncAuditService,
        policy_config: dict[str, Any] | None = None,
    ) -> None:
        self._wal_db = wal_db
        self._shard_service = shard_service
        self._epoch_swap_service = epoch_swap_service
        self._audit_service = audit_service
        self._thresholds = dict(
            (policy_config or {}).get("fault_thresholds") or DEFAULT_FAULT_THRESHOLDS
        )

    def triage_fault(self, report: FaultReport) -> tuple[FaultSeverity, bool, str]:
        return classify_fault_severity(report, thresholds=self._thresholds)

    def is_machine_tombstoned(self, machine_id: str) -> bool:
        """Check whether the machine is hard-banned (permanent tombstone) across shard and WAL."""
        if self._shard_service.is_tombstoned(machine_id):
            return True
        record = self._wal_db.list_tombstones().get(machine_id)
        return record is not None and bool(record.get("permanent"))

    def is_machine_soft_marked(self, machine_id: str) -> bool:
        """True when the machine carries only a revocable (non-permanent) fault marker."""
        if self._shard_service.is_soft_marked(machine_id):
            return True
        record = self._wal_db.list_tombstones().get(machine_id)
        return record is not None and not bool(record.get("permanent"))

    def list_active_tombstones(self) -> list[dict[str, Any]]:
        """Return persisted tombstones sorted deterministically by machine_id."""
        tombstones = self._wal_db.list_tombstones()
        return [tombstones[mid] for mid in sorted(tombstones)]

    def revert_machine(self, report: FaultReport) -> RevertOrder:
        return execute_fault_compensation(
            report=report,
            wal_db=self._wal_db,
            shard_service=self._shard_service,
            epoch_swap_service=self._epoch_swap_service,
            audit_service=self._audit_service,
            thresholds=self._thresholds,
        )

    def revert_batch(self, reports: list[FaultReport]) -> list[RevertOrder]:
        """Process multiple mechanical fault withdrawals in deterministic machine_id order."""
        ordered = sorted(reports, key=lambda r: (r.machine_id, r.fault_code))
        return [self.revert_machine(rep) for rep in ordered]

    def recommission_machine(self, machine_id: str) -> dict[str, Any]:
        """Clear a non-permanent fault marker and refresh the fingerprint atomically."""
        return recommission_machine(
            machine_id=machine_id,
            wal_db=self._wal_db,
            shard_service=self._shard_service,
            epoch_swap_service=self._epoch_swap_service,
            audit_service=self._audit_service,
        )

    @staticmethod
    def build_fault_report(payload: dict[str, Any]) -> FaultReport:
        """Construct a validated FaultReport from a raw telemetry/dispatch dict."""
        raw_tel = payload.get("telemetry")
        telemetry = None
        if isinstance(raw_tel, dict):
            telemetry = FaultTelemetry(
                clutch_slip_ratio=float(raw_tel.get("clutch_slip_ratio", 0.0)),
                hydraulic_pressure_mpa=float(raw_tel.get("hydraulic_pressure_mpa", 16.0)),
                gearbox_vibration_mm_s=float(raw_tel.get("gearbox_vibration_mm_s", 3.2)),
            )
        return FaultReport(
            machine_id=str(payload["machine_id"]),
            fault_code=str(payload["fault_code"]),
            reason=str(payload.get("reason", "Mechanical fault report")),
            telemetry=telemetry,
            trigger_epoch_rollback=bool(payload.get("trigger_epoch_rollback", True)),
        )
