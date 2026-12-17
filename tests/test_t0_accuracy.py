import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import launch_alert_push as alerts
import t0_accuracy as acc

NET = datetime(2026, 12, 20, 19, 48, tzinfo=timezone.utc)
SLIPPED = NET + timedelta(minutes=73)
LIFTOFF = SLIPPED + timedelta(seconds=42)
START = (NET - timedelta(hours=30)).timestamp()


def _iso(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _ours(net=NET, status="Go for Launch", status_id=1, bucket="upcoming", launch_id="nrol-132",
          mission="Falcon 9 Block 5 | NROL-132", precision="Minute"):
    row = {"id": launch_id, "mission": mission, "pad": "SLC-4E", "net": _iso(net),
           "net_precision": precision, "status": status, "status_id": status_id}
    return {"upcoming": [row] if bucket == "upcoming" else [],
            "previous": [row] if bucket == "previous" else []}


def _theirs(t0=NET, their_id=4321, name="NROL-132", provider="SpaceX", field="t0"):
    return {"id": their_id, "name": name, "provider": {"id": 1, "name": provider},
            field: _iso(t0), "pad": {"name": "SLC-4E", "location": {"name": "Vandenberg SFB"}}}


class T0AccuracyTests(unittest.TestCase):
    def setUp(self):
        acc.reset_for_tests()
        self.no_redis = patch.object(acc, "_redis", return_value=None)
        self.no_redis.start()
        self.addCleanup(self.no_redis.stop)

    def test_a_slip_the_second_schedule_showed_first_is_measured(self):
        acc.observe_ours(_ours(), START)
        acc.observe_second([_theirs()], _ours(), START)
        # The second schedule shows the slip, ours follows nine minutes later.
        acc.observe_second([_theirs(SLIPPED)], _ours(), START + 3600)
        acc.observe_ours(_ours(SLIPPED), START + 3600 + 540)

        row = acc.report(now=START + 7200)["launches"][0]
        self.assertEqual(row["second_source_id"], "4321")
        self.assertEqual([c["t0"] for c in row["changes"]], [_iso(NET), _iso(SLIPPED)])
        self.assertIsNone(row["changes"][0]["we_were_later_by_seconds"])
        self.assertEqual(row["changes"][1]["we_were_later_by_seconds"], 540)
        summary = acc.report(now=START + 7200)["summary"]
        self.assertEqual(summary["median_seconds_we_were_later"], 540)
        self.assertEqual(summary["changes_second_source_showed_first"], 1)

    def test_an_alert_is_scored_against_the_recorded_liftoff(self):
        acc.observe_ours(_ours(), START)
        acc.observe_second([_theirs(SLIPPED)], _ours(), START)
        # A T-1h alert sent against the old time, then one against the new time.
        acc.record_push("t1h", _ours()["upcoming"][0], {"net_unix": NET.timestamp()}, 3, 3,
                        NET.timestamp() - 3600 + 12)
        acc.observe_ours(_ours(SLIPPED), NET.timestamp() - 1800)
        acc.record_push("t5m", _ours(SLIPPED)["upcoming"][0], {"net_unix": SLIPPED.timestamp()}, 3, 2,
                        SLIPPED.timestamp() - 300 + 5)
        acc.observe_ours(_ours(LIFTOFF, "Launch Successful", 3, "previous"), LIFTOFF.timestamp() + 900)

        result = acc.report(now=LIFTOFF.timestamp() + 1000)
        row = result["launches"][0]
        early, late = row["pushes"]
        self.assertEqual(row["liftoff"], _iso(LIFTOFF))
        self.assertEqual(early["t0_error_seconds"], 73 * 60 + 42)
        self.assertFalse(early["attempt_flew"])
        self.assertEqual(early["sent_late_seconds"], 12)
        self.assertEqual(early["second_differs_by_seconds"], 73 * 60)
        self.assertEqual(early["second_t0_error_seconds"], 42)
        self.assertEqual(late["t0_error_seconds"], 42)
        self.assertTrue(late["attempt_flew"])
        self.assertEqual(late["delivered"], 2)
        self.assertEqual(result["summary"]["median_alert_t0_error_seconds"], 42)
        self.assertEqual(result["summary"]["alerts_for_an_attempt_that_did_not_fly"], 1)

    def test_pairing_needs_spacex_a_close_time_and_agreeing_numbers(self):
        ours = _ours(mission="Falcon 9 Block 5 | Starlink Group 12-5", launch_id="sl-12-5")
        acc.observe_ours(ours, START)
        acc.observe_second([
            _theirs(provider="Rocket Lab", their_id=1),
            _theirs(NET + timedelta(hours=9), their_id=2, name="Starlink (12-5)"),
            _theirs(NET + timedelta(minutes=30), their_id=3, name="Starlink (17-8)"),
            {"id": 4, "provider": {"name": "SpaceX"}, "name": "Starlink (12-5)"},
        ], ours, START)
        self.assertIsNone(acc.report(now=START + 60)["launches"][0]["second_source_id"])

        acc.observe_second([_theirs(NET, their_id=5, name="Starlink (12-5)", field="win_open")], ours, START + 60)
        row = acc.report(now=START + 120)["launches"][0]
        self.assertEqual(row["second_source_id"], "5")
        self.assertEqual(row["second_times"][0]["field"], "win_open")

    def test_the_feed_as_it_was_served_is_read(self):
        # Saved from the live feed on 2026-12-17 (fields this module does not read removed).
        path = os.path.join(os.path.dirname(__file__), "fixtures", "rocketlaunch_live_next5_2026-12-17.json")
        with open(path) as handle:
            rows = json.load(handle)["result"]
        parsed = [acc._parse_second_row(row) for row in rows]
        self.assertEqual([p and (p["id"], p["field"]) for p in parsed],
                         [None, None, ("6358", "t0"), ("6251", "win_open"), ("6233", "t0")])
        self.assertEqual(acc._iso(parsed[2]["t0"]), "2026-12-19T08:53:00Z")

        now = datetime(2026, 12, 17, 5, 40, tzinfo=timezone.utc).timestamp()
        ours = {"previous": [], "upcoming": [
            _ours(datetime(2026, 12, 17, 6, 19, 16, tzinfo=timezone.utc), launch_id="ussf",
                  mission="Falcon 9 Block 5 | USSF-491")["upcoming"][0],
            _ours(datetime(2026, 12, 19, 8, 53, tzinfo=timezone.utc), launch_id="leo",
                  mission="Falcon 9 Block 5 | Amazon Leo (LF-4)")["upcoming"][0],
            _ours(datetime(2026, 12, 19, 16, 35, tzinfo=timezone.utc), launch_id="starlink",
                  mission="Falcon 9 Block 5 | Starlink Group 15-21")["upcoming"][0],
            _ours(datetime(2026, 12, 20, 21, 0, tzinfo=timezone.utc), launch_id="ship",
                  mission="Starship | Flight 16")["upcoming"][0],
        ]}
        acc.tick(now=now, payload=ours, fetch_second=lambda: rows)
        paired = {row["launch_id"]: row["second_source_id"] for row in acc.report(now=now + 5)["launches"]}
        self.assertEqual(paired, {"ussf": None, "leo": "6358", "starlink": "6251", "ship": "6233"})

    def test_a_launch_in_flight_counts_as_lifted_off(self):
        acc.observe_ours(_ours(), START)
        acc.record_push("t5m", _ours()["upcoming"][0], {"net_unix": NET.timestamp()}, 1, 1,
                        NET.timestamp() - 300)
        acc.observe_ours(_ours(NET, "Launch in Flight", 6), NET.timestamp() + 60)
        row = acc.report(now=NET.timestamp() + 120)["launches"][0]
        self.assertEqual(row["liftoff"], _iso(NET))
        self.assertEqual(row["liftoff_status"], "Launch in Flight")
        self.assertEqual(row["pushes"][0]["t0_error_seconds"], 0)
        self.assertTrue(row["pushes"][0]["attempt_flew"])

    def test_far_and_undated_launches_are_not_followed(self):
        acc.observe_ours(_ours(NET + timedelta(days=20)), START)
        acc.observe_ours(_ours(launch_id="month-only", precision="Month"), START)
        self.assertEqual(acc.report(now=START + 60)["launches"], [])

    def test_tick_reads_the_second_feed_on_its_interval_and_survives_a_failure(self):
        calls = []

        def feed():
            calls.append(1)
            return None if len(calls) == 1 else [_theirs()]

        acc.tick(now=START, payload=_ours(), fetch_second=feed)
        acc.tick(now=START + 30, payload=_ours(), fetch_second=feed)
        acc.tick(now=START + acc.SECOND_INTERVAL_SEC + 1, payload=_ours(), fetch_second=feed)
        self.assertEqual(len(calls), 2)
        self.assertEqual(acc.report(now=START + 600)["launches"][0]["second_source_id"], "4321")

    def test_an_unreadable_feed_is_reported_not_raised(self):
        with patch("requests.get", side_effect=OSError("no route")):
            self.assertIsNone(acc.fetch_second_source())
        source = acc.report(now=START)["second_source"]
        self.assertFalse(source["last_fetch_ok"])
        self.assertIn("no route", source["last_fetch_detail"])

    def test_a_sent_alert_is_noted(self):
        alerts.reset_for_tests()
        moment = NET - timedelta(minutes=59)
        launch = _ours()["upcoming"][0]
        alerts.upsert_device("a" * 64, t24h=True, t1h=True, t5m=True)
        with patch.object(alerts, "apns_configured", return_value=True):
            alerts.tick(now=moment, launches=[launch], sender=lambda *args: {"sent": True})
        pushes = acc.report(now=moment.timestamp() + 5)["launches"][0]["pushes"]
        self.assertEqual([(p["event"], p["t0_used"], p["delivered"]) for p in pushes], [("t1h", _iso(NET), 1)])


if __name__ == "__main__":
    unittest.main()
