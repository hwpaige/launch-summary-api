import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import launch_alert_push as alerts
import launch_change_push as change
import t0_accuracy

NOW = datetime(2026, 12, 17, 5, 0, tzinfo=timezone.utc)
NET = NOW + timedelta(hours=3)
TOKEN_A = "a" * 64
TOKEN_B = "b" * 64
TOKEN_C = "c" * 64


def _launch(net=NET, status="Go for Launch", status_id=1, launch_id="ussf-491", precision="Minute"):
    return {
        "id": launch_id,
        "mission": "Falcon 9 Block 5 | USSF-491",
        "net": net.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "net_precision": precision,
        "status": status,
        "status_id": status_id,
    }


class LaunchChangePushTests(unittest.TestCase):
    def setUp(self):
        alerts.reset_for_tests()
        change.reset_for_tests()
        t0_accuracy.reset_for_tests()
        self.sent = []
        for target in (
            patch.object(alerts, "apns_configured", return_value=True),
            patch.object(alerts, "_redis_client", return_value=None),
            patch.object(alerts, "_store", return_value=None),
            patch.object(t0_accuracy, "_redis", return_value=None),
        ):
            target.start()
            self.addCleanup(target.stop)
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True, changes=True, tz="America/Chicago")
        alerts.upsert_device(TOKEN_B, t24h=True, t1h=True, t5m=True, changes=True)
        alerts.upsert_device(TOKEN_C, t24h=True, t1h=True, t5m=True)

    def _sender(self, token, payload, collapse_id, expires_unix):
        self.sent.append((token, payload, collapse_id))
        return {"sent": True}

    def _tick(self, launches, after=0):
        return change.tick(now=NOW + timedelta(seconds=after), launches=launches, sender=self._sender)

    def test_first_sight_and_an_unchanged_list_send_nothing(self):
        self.assertEqual(self._tick([_launch()]), {"silent": 0, "visible": 0})
        self.assertEqual(self._tick([_launch()], 15), {"silent": 0, "visible": 0})
        self.assertEqual(self.sent, [])

    def test_a_slip_wakes_every_device_and_alerts_those_that_asked(self):
        self._tick([_launch()])
        result = self._tick([_launch(NET + timedelta(minutes=73))], 15)

        self.assertEqual(result, {"silent": 3, "visible": 2})
        silent = [item for item in self.sent if item[2] == "launches_changed"]
        self.assertEqual({token for token, _p, _c in silent}, {TOKEN_A, TOKEN_B, TOKEN_C})
        self.assertEqual(silent[0][1], {"aps": {"content-available": 1}, "event": "launches_changed"})
        visible = {token: payload for token, payload, cid in self.sent if cid == "change_ussf-491"}
        self.assertEqual(set(visible), {TOKEN_A, TOKEN_B})
        self.assertEqual(visible[TOKEN_A]["aps"]["alert"], {
            "title": "USSF-491 delayed 1 h 13 min",
            "body": "New liftoff time: Thu 3:13 AM CST.",
        })
        self.assertEqual(visible[TOKEN_B]["aps"]["alert"]["body"], "Open Launch Buddy for the new liftoff time.")
        self.assertEqual(visible[TOKEN_A]["net"], "2026-12-17T09:13:00Z")
        self.assertEqual(visible[TOKEN_A]["deeplink"], "launchbuddy://launch/ussf-491")

    def test_a_move_earlier_is_worded_as_one(self):
        self._tick([_launch()])
        self._tick([_launch(NET - timedelta(minutes=20))], 15)
        titles = [p["aps"]["alert"]["title"] for _t, p, cid in self.sent if cid.startswith("change_")]
        self.assertEqual(set(titles), {"USSF-491 moved up 20 min"})

    def test_small_moves_are_silent_until_they_add_up(self):
        self._tick([_launch()])
        first = self._tick([_launch(NET + timedelta(seconds=70))], 15)
        self.assertEqual(first, {"silent": 3, "visible": 0})
        # A second small move inside the silent gap waits for it, and now totals 140 s.
        second = self._tick([_launch(NET + timedelta(seconds=140))], 30)
        self.assertEqual(second, {"silent": 0, "visible": 2})
        third = self._tick([_launch(NET + timedelta(seconds=140))], 15 + change.SILENT_MIN_GAP_SEC)
        self.assertEqual(third, {"silent": 3, "visible": 0})

    def test_a_second_move_inside_the_cooldown_is_announced_after_it(self):
        self._tick([_launch()])
        self._tick([_launch(NET + timedelta(minutes=30))], 15)
        again = self._tick([_launch(NET + timedelta(minutes=60))], 60)
        self.assertEqual(again["visible"], 0)
        later = self._tick([_launch(NET + timedelta(minutes=60))], 30 + change.VISIBLE_COOLDOWN_SEC)
        self.assertEqual(later["visible"], 2)
        titles = [p["aps"]["alert"]["title"] for _t, p, cid in self.sent if cid.startswith("change_")]
        self.assertEqual(titles[-1], "USSF-491 delayed 30 min")

    def test_far_launches_holds_and_status_changes_get_no_visible_alert(self):
        far = NOW + timedelta(days=5)
        self._tick([_launch(), _launch(far, launch_id="far")])
        result = self._tick([
            _launch(NET + timedelta(minutes=40), status="On Hold", status_id=5),
            _launch(far + timedelta(hours=6), launch_id="far"),
        ], 15)
        self.assertEqual(result, {"silent": 3, "visible": 0})

    def test_a_launch_leaving_the_list_is_a_silent_change(self):
        self._tick([_launch(), _launch(NET + timedelta(days=1), launch_id="next")])
        result = self._tick([_launch(NET + timedelta(days=1), launch_id="next")], 15)
        self.assertEqual(result, {"silent": 3, "visible": 0})

    def test_a_dead_token_is_removed_and_the_alert_is_noted(self):
        self._tick([_launch()])

        def sender(token, payload, collapse_id, expires_unix):
            return {"sent": False, "unregistered": True} if token == TOKEN_B else {"sent": True}

        change.tick(now=NOW + timedelta(seconds=15), launches=[_launch(NET + timedelta(minutes=10))], sender=sender)
        self.assertNotIn(TOKEN_B, alerts._load())
        pushes = t0_accuracy.report(now=NOW.timestamp() + 30)["launches"][0]["pushes"]
        self.assertEqual([(p["event"], p["t0_used"], p["delivered"]) for p in pushes],
                         [("change", "2026-12-17T08:10:00Z", 1)])

    def test_registration_keeps_old_builds_out_of_visible_alerts(self):
        body = alerts.AlertDeviceIn(token=TOKEN_C)
        self.assertIsNone(body.changes)
        alerts.upsert_device(TOKEN_C, t24h=False, t1h=False, t5m=False, changes=True, tz=" Europe/Paris ")
        self.assertEqual(alerts._load()[TOKEN_C]["tz"], "Europe/Paris")
        self.assertFalse(alerts.upsert_device(TOKEN_C, t24h=False, t1h=False, t5m=False))

    def test_time_text(self):
        self.assertEqual(change._span(59), "1 min")
        self.assertEqual(change._span(26 * 3600 + 120), "1 d 2 h")
        self.assertIsNone(change._local_time(NET.timestamp(), "Not/AZone"))
        self.assertEqual(change._local_time(NET.timestamp(), "Europe/Paris"), "Thu 9:00 AM CET")


if __name__ == "__main__":
    unittest.main()
