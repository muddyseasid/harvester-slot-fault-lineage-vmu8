"""Regression tests for graded fault isolation, non-permanent markers, and lineage preservation.

Covers the bad-machine withdrawal ticket:
* slight sensor drift must not be promoted to a permanent ban;
* non-permanent markers stay recallable but down-weighted (visible in ranking);
* a critical fault on the already-healthy generation must not erase its lineage;
* other healthy machines keep full recall after a single-machine withdrawal;
* non-fatal fault handling refreshes the fingerprint atomically across M3/M6/M7.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harvester_slot_index.cli import HarvesterIndexRuntime, load_json_file
from harvester_slot_index.clutch_fault_revert import (
    ClutchFaultRevertService,
    FaultReport,
    FaultSeverity,
    FaultTelemetry,
)
from harvester_slot_index.combine_feed_parser.contracts import HarvestSlotDelta
from harvester_slot_index.core import HarvestWalDB
from harvester_slot_index.county_grid_shard import CountyGridShardService
from harvester_slot_index.fleet_avail_retriever import FleetAvailRetrieverService, FleetSearchRequest
from harvester_slot_index.harvest_epoch_swap import EpochDescriptor, HarvestEpochSwapService
from harvester_slot_index.harvest_sync_audit import HarvestSyncAuditService
from harvester_slot_index.header_width_index import HeaderWidthIndexService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs" / "harvester_policies.json"
DEFAULTS_PATH = PROJECT_ROOT / "configs" / "harvester_defaults.json"


def _delta(machine_id: str, reliability: float = 0.9, county: str = "411481", lat: float = 33.93, lon: float = 116.45):
    return HarvestSlotDelta(
        machine_id=machine_id,
        model="JohnDeere-S770",
        operator_team="Plain-Unit",
        drive_type="wheeled",
        header_width_m=5.2,
        feed_rate_kg_s=10.0,
        crops=("wheat",),
        county_code=county,
        lat=lat,
        lon=lon,
        reliability_score=reliability,
        seq_no=1,
        window_start="2026-06-05T05:00:00+00:00",
        window_end="2026-06-05T18:00:00+00:00",
    )


class _FaultHarness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fault-soft-test-")
        self.tmp = Path(self._tmp.name)
        self.policies = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        self.defaults = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
        self.wal_db = HarvestWalDB(self.tmp / "wal.db")
        self.width_svc = HeaderWidthIndexService(self.policies)
        self.shard_svc = CountyGridShardService()
        self.retriever_svc = FleetAvailRetrieverService(self.shard_svc, self.width_svc, self.defaults)
        self.audit_svc = HarvestSyncAuditService(self.wal_db)
        self.swap_svc = HarvestEpochSwapService(
            wal_db=self.wal_db,
            shard_service=self.shard_svc,
            retriever_service=self.retriever_svc,
            audit_service=self.audit_svc,
        )
        self.fault_svc = ClutchFaultRevertService(
            wal_db=self.wal_db,
            shard_service=self.shard_svc,
            epoch_swap_service=self.swap_svc,
            audit_service=self.audit_svc,
            policy_config=self.policies,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _publish(self, epoch_id: str, machine_ids, config_hash: str, mark_healthy: bool = True) -> None:
        seg = self.width_svc.build_segment(epoch_id, [_delta(mid) for mid in machine_ids])
        self.shard_svc.stage_segment(seg, config_hash)
        self.swap_svc.publish_epoch(
            EpochDescriptor(epoch_id, config_hash, len(machine_ids), 1),
            mark_healthy=mark_healthy,
        )

    def _search(self, query_id: str = "q"):
        return self.retriever_svc.search(
            FleetSearchRequest(
                query_id=query_id,
                crop="wheat",
                county_code="411481",
                lat=33.93,
                lon=116.45,
                window_start="2026-06-05T06:00:00+00:00",
                window_end="2026-06-05T10:00:00+00:00",
                top_k=10,
            )
        )


class TestSlightDriftDoesNotPermaBan(_FaultHarness):
    """A slight sensor drift on a non-failure code stays non-permanent."""

    def test_slight_drift_on_advisory_code_is_not_permanent(self) -> None:
        severity, permanent, note = self.fault_svc.triage_fault(
            FaultReport(
                machine_id="HV-ADV-1",
                fault_code="SENSOR_DRIFT_ADVISORY",
                reason="GPS drift",
                # 0.9 MPa below the 8.5 MPa floor => ~10.6% => marginal, not a hard failure
                telemetry=FaultTelemetry(hydraulic_pressure_mpa=8.4),
            )
        )
        self.assertFalse(permanent)
        self.assertNotEqual(severity, FaultSeverity.CRITICAL)
        self.assertIn("hydraulic_mpa=8.40", note)

    def test_slight_drift_on_minor_code_stays_non_permanent(self) -> None:
        _, permanent, _ = self.fault_svc.triage_fault(
            FaultReport(
                machine_id="HV-MIN-1",
                fault_code="ENGINE_OVERHEAT_MINOR",
                reason="Slight temp rise",
                telemetry=FaultTelemetry(gearbox_vibration_mm_s=14.5),
            )
        )
        self.assertFalse(permanent)

    def test_failure_code_and_substantial_breach_stay_permanent(self) -> None:
        _, permanent, _ = self.fault_svc.triage_fault(
            FaultReport("HV-CRIT-1", "CLUTCH_SLIP_CRITICAL", "burned clutch")
        )
        self.assertTrue(permanent)
        # 6.2 MPa is a 27% shortfall => substantial breach escalates a non-failure code
        severity, perm2, _ = self.fault_svc.triage_fault(
            FaultReport(
                "HV-HARD-1",
                "ENGINE_OVERHEAT_MINOR",
                "Pressure collapse",
                telemetry=FaultTelemetry(hydraulic_pressure_mpa=6.2),
            )
        )
        self.assertEqual(severity, FaultSeverity.CRITICAL)
        self.assertTrue(perm2)


class TestNonPermanentMarkerIsSoftIsolation(_FaultHarness):
    """Non-permanent markers down-weight but do not erase recall."""

    def test_advisory_marker_keeps_machine_recallable_and_downweighted(self) -> None:
        self._publish("ep-h1", ["HV-ADV", "HV-PEER"], "hash-h1")
        order = self.fault_svc.revert_machine(
            FaultReport("HV-ADV", "SENSOR_DRIFT_ADVISORY", "Minor drift")
        )
        self.assertFalse(order.permanent_tombstone)
        self.assertEqual(order.isolation, "SOFT_DOWNWEIGHT")
        self.assertGreater(order.downweight or 0.0, 0.0)
        self.assertEqual(order.active_epoch, "ep-h1")
        self.assertFalse(self.shard_svc.is_tombstoned("HV-ADV"))
        self.assertTrue(self.shard_svc.is_soft_marked("HV-ADV"))

        resp = self._search()
        ids = [c.machine_id for c in resp.candidates]
        self.assertIn("HV-ADV", ids, "soft-marked machine must remain visible for recall")
        scores = {c.machine_id: c.fused_score for c in resp.candidates}
        self.assertLess(scores["HV-ADV"], scores["HV-PEER"], "soft marker must rank below a healthy peer")

    def test_recommission_clears_soft_marker_and_restores_full_visibility(self) -> None:
        self._publish("ep-h1", ["HV-ADV", "HV-PEER"], "hash-h1")
        self.fault_svc.revert_machine(FaultReport("HV-ADV", "SENSOR_DRIFT_ADVISORY", "drift"))
        cleared = self.fault_svc.recommission_machine("HV-ADV")
        self.assertTrue(cleared["had_marker"])
        self.assertFalse(self.shard_svc.is_soft_marked("HV-ADV"))
        resp = self._search()
        scores = {c.machine_id: c.fused_score for c in resp.candidates}
        self.assertEqual(scores["HV-ADV"], scores["HV-PEER"], "recommissioned machine ranks like a healthy peer")

    def test_recommission_refuses_permanent_tombstone(self) -> None:
        self._publish("ep-h1", ["HV-DEAD"], "hash-h1")
        self.fault_svc.revert_machine(FaultReport("HV-DEAD", "HYDRAULIC_PUMP_FAIL", "pump rupture"))
        with self.assertRaises(ValueError):
            self.fault_svc.recommission_machine("HV-DEAD")

    def test_soft_marker_survives_relisting_as_non_permanent(self) -> None:
        """A later non-permanent report must not be escalated by the earlier permanent flag."""
        self._publish("ep-h1", ["HV-X"], "hash-h1")
        self.fault_svc.revert_machine(FaultReport("HV-X", "SENSOR_DRIFT_ADVISORY", "drift"))
        record = self.wal_db.list_tombstones()["HV-X"]
        self.assertFalse(record["permanent"])


class TestHealthyGenerationWithdrawalPreservesLineage(_FaultHarness):
    """A critical fault on the already-healthy generation must not rewrite its history."""

    def test_rollback_to_same_health_epoch_preserves_manifest(self) -> None:
        self._publish("ep-healthy", ["HV-OK", "HV-BAD"], "hash-healthy")
        original = self.wal_db.get_epoch_history("ep-healthy")
        assert original is not None
        original_manifest = dict(original["manifest"])

        order = self.fault_svc.revert_machine(
            FaultReport("HV-BAD", "CLUTCH_SLIP_CRITICAL", "clutch burned")
        )
        # still serving the same healthy generation, just with a fresh fingerprint
        self.assertEqual(order.active_epoch, "ep-healthy")
        after = self.wal_db.get_epoch_history("ep-healthy")
        assert after is not None
        self.assertEqual(after["manifest"], original_manifest, "healthy generation manifest must be preserved")
        self.assertEqual(after["status"], original["status"])
        self.assertNotEqual(after["config_hash"], original["config_hash"])

    def test_healthy_machines_keep_recall_after_single_withdrawal(self) -> None:
        self._publish("ep-healthy", ["HV-OK1", "HV-OK2", "HV-BAD"], "hash-healthy")
        self.fault_svc.revert_machine(FaultReport("HV-BAD", "HEADER_GEARBOX_JAM", "gearbox jam"))
        resp = self._search()
        ids = {c.machine_id for c in resp.candidates}
        self.assertEqual(ids, {"HV-OK1", "HV-OK2"})
        self.assertNotIn("HV-BAD", ids)

    def test_rollback_from_canary_preserves_canary_and_healthy_history(self) -> None:
        self._publish("ep-healthy", ["HV-OK", "HV-BAD"], "hash-healthy", mark_healthy=True)
        self._publish("ep-canary", ["HV-OK", "HV-BAD"], "hash-canary", mark_healthy=False)
        healthy_before = self.wal_db.get_epoch_history("ep-healthy")
        canary_before = self.wal_db.get_epoch_history("ep-canary")
        assert healthy_before is not None and canary_before is not None

        order = self.fault_svc.revert_machine(FaultReport("HV-BAD", "CLUTCH_SLIP_CRITICAL", "slip"))
        self.assertEqual(order.active_epoch, "ep-healthy")
        healthy_after = self.wal_db.get_epoch_history("ep-healthy")
        canary_after = self.wal_db.get_epoch_history("ep-canary")
        assert healthy_after is not None and canary_after is not None
        self.assertEqual(healthy_after["manifest"], healthy_before["manifest"])
        # the canary (faulted) generation record is untouched
        self.assertEqual(canary_after["manifest"], canary_before["manifest"])
        self.assertEqual(canary_after["status"], canary_before["status"])


class TestNonFatalFingerprintRefreshIsAtomic(_FaultHarness):
    """Non-fatal faults validate the fingerprint refresh path across M3/M6/M7."""

    def test_non_fatal_refresh_broadcasts_new_fingerprint(self) -> None:
        self._publish("ep-h1", ["HV-ADV", "HV-PEER"], "hash-h1")
        state_before = self.wal_db.get_epoch_state()
        order = self.fault_svc.revert_machine(FaultReport("HV-ADV", "SENSOR_DRIFT_ADVISORY", "drift"))
        self.assertNotEqual(order.config_hash, state_before["config_hash"])
        self.assertEqual(self.shard_svc.active_config_hash, order.config_hash)
        self.assertEqual(self.retriever_svc.active_config_hash, order.config_hash)
        self.assertEqual(self.audit_svc.active_config_hash, order.config_hash)
        state_after = self.wal_db.get_epoch_state()
        self.assertEqual(state_after["active_epoch"], "ep-h1")
        self.assertEqual(state_after["revision"], state_before["revision"] + 1)


class TestRuntimeEndToEndTicket(_FaultHarness):
    """Full runtime flow from the ticket: drift not banned, healthy recall preserved, lineage intact."""

    def test_runtime_advisory_drift_does_not_ban_machine(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e-soft-") as tmp:
            runtime = HarvesterIndexRuntime(Path(tmp) / "soft.db")
            pool = load_json_file(PROJECT_ROOT / "sample_data" / "harvester_fleet_pool.json")
            runtime.publish_feed_payload(pool, mark_healthy=True)

            def search():
                return runtime.search_fleet_payload(
                    {
                        "query_id": "ticket",
                        "crop": "rice",
                        "county_code": "320924",
                        "lat": 33.78,
                        "lon": 120.26,
                        "window_start": "2026-06-05T08:00:00+00:00",
                        "window_end": "2026-06-05T12:00:00+00:00",
                        "top_k": 5,
                    }
                )

            before = {c["machine_id"] for c in search()["candidates"]}
            self.assertIn("HV-3209-005", before)

            res = runtime.revert_fault_payload(
                {
                    "machine_id": "HV-3209-005",
                    "fault_code": "SENSOR_DRIFT_ADVISORY",
                    "reason": "Slight GPS drift",
                    "telemetry": {"gearbox_vibration_mm_s": 14.6},
                }
            )
            self.assertFalse(res["permanent_tombstone"])
            self.assertEqual(res["isolation"], "SOFT_DOWNWEIGHT")
            after = {c["machine_id"] for c in search()["candidates"]}
            self.assertIn("HV-3209-005", after, "lightly degraded machine stays recallable")
            self.assertIn("HV-3209-006", after, "peer healthy machines keep recall")
            self.assertEqual(runtime.grid_shard.active_config_hash, res["config_hash"])
            self.assertEqual(runtime.retriever.active_config_hash, res["config_hash"])
            self.assertEqual(runtime.audit.active_config_hash, res["config_hash"])

    def test_runtime_critical_fault_preserves_healthy_history_and_peers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="e2e-crit-") as tmp:
            runtime = HarvesterIndexRuntime(Path(tmp) / "crit.db")
            pool = load_json_file(PROJECT_ROOT / "sample_data" / "harvester_fleet_pool.json")
            pub = runtime.publish_feed_payload(pool, mark_healthy=True)
            healthy_epoch = pub["epoch_id"]
            history_before = runtime.wal_db.get_epoch_history(healthy_epoch)
            assert history_before is not None

            runtime.revert_fault_payload(
                {"machine_id": "HV-3209-005", "fault_code": "HYDRAULIC_PUMP_FAIL", "reason": "Pump failure"}
            )
            history_after = runtime.wal_db.get_epoch_history(healthy_epoch)
            assert history_after is not None
            self.assertEqual(history_after["manifest"], history_before["manifest"])

            ids = {
                c["machine_id"]
                for c in runtime.search_fleet_payload(
                    {
                        "query_id": "peers",
                        "crop": "rice",
                        "county_code": "320924",
                        "lat": 33.78,
                        "lon": 120.26,
                        "window_start": "2026-06-05T08:00:00+00:00",
                        "window_end": "2026-06-05T12:00:00+00:00",
                        "top_k": 5,
                    }
                )["candidates"]
            }
            self.assertNotIn("HV-3209-005", ids)
            self.assertIn("HV-3209-006", ids)


if __name__ == "__main__":
    unittest.main()
