import os
import unittest
import unittest.mock
from datetime import datetime, timedelta, timezone

import launch_alert_push as alerts
import live_activity_push as push


NET = datetime(2026, 12, 5, 19, 48, tzinfo=timezone.utc)
SLIPPED = datetime(2026, 12, 5, 21, 1, tzinfo=timezone.utc)
TOKEN_A = "a" * 64
TOKEN_B = "b" * 64


def _iso(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _launch(net=NET, status="Go for Launch", status_id=1, precision="Minute"):
    return {
        "id": "nrol-132",
        "mission": "Falcon 9 Block 5 | NROL-132",
        "net": _iso(net),
        "net_precision": precision,
        "status": status,
        "status_id": status_id,
        "notify_copy": {"t1h": {"title": "T-1h: NROL-132", "body": "NROL-132 T-1 hour from SLC-4E."}},
    }


def _raw(net=NET, status="Go for Launch", status_id=1, precision="Minute"):
    return {
        "id": "nrol-132",
        "net": _iso(net),
        "net_precision": {"id": 1, "name": precision},
        "status": {"id": status_id, "name": status},
    }


class LaunchAlertPushTests(unittest.TestCase):
    ENV = ("APNS_AUTH_KEY", "APNS_KEY_ID", "APNS_TEAM_ID", "APNS_LIVE_ACTIVITY_TOPIC", "APNS_ALERT_TOPIC")

    def setUp(self):
        alerts.reset_for_tests()
        push.reset_for_tests()
        self._env = {name: os.environ.pop(name, None) for name in self.ENV}
        os.environ["APNS_AUTH_KEY"] = "key"
        os.environ["APNS_KEY_ID"] = "kid"
        os.environ["APNS_TEAM_ID"] = "team"
        os.environ["APNS_LIVE_ACTIVITY_TOPIC"] = "hp.launchBuddy.push-type.liveactivity"
        self.sent = []

    def tearDown(self):
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        alerts.reset_for_tests()
        push.reset_for_tests()

    def _sender(self, result=None):
        def send(token, payload, collapse_id, expires_unix):
            self.sent.append((token, payload, collapse_id, expires_unix))
            return result or {"sent": True}
        return send

    def _tick(self, now, launch, raw=None, sender=None):
        refresh = None if raw is None else (lambda launch_id: (launch, raw))
        return alerts.tick(now=now, launches=[launch], refresh=refresh, sender=sender or self._sender())

    def test_topic_is_the_bundle_id(self):
        self.assertEqual(alerts.alert_topic(), "hp.launchBuddy")
        os.environ["APNS_ALERT_TOPIC"] = "other.bundle"
        self.assertEqual(alerts.alert_topic(), "other.bundle")

    def test_due_only_inside_the_grace_period(self):
        launch = _launch()
        fire = NET - timedelta(hours=1)
        self.assertIsNone(alerts.due_event("t1h", launch, None, fire - timedelta(seconds=1)))
        self.assertIsNotNone(alerts.due_event("t1h", launch, None, fire))
        self.assertIsNotNone(alerts.due_event("t1h", launch, None, fire + timedelta(minutes=9)))
        self.assertIsNone(alerts.due_event("t1h", launch, None, fire + timedelta(minutes=10)))

    def test_no_alert_without_an_announced_time_or_while_stopped(self):
        fire = NET - timedelta(hours=1)
        self.assertIsNone(alerts.due_event("t1h", _launch(precision="Day"), None, fire))
        self.assertIsNone(alerts.due_event("t1h", _launch(status="On Hold", status_id=5), None, fire))
        self.assertIsNone(alerts.due_event("t1h", _launch(status="Launch Successful", status_id=3), None, fire))
        self.assertIsNone(alerts.due_event("t1h", _launch(status="To Be Determined", status_id=2, precision=None), None, fire))
        self.assertIsNotNone(alerts.due_event("t1h", _launch(precision=None), None, fire))

    def test_sends_once_to_devices_with_the_toggle_on(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        alerts.upsert_device(TOKEN_B, t24h=True, t1h=False, t5m=True)
        now = NET - timedelta(hours=1) + timedelta(seconds=10)
        result = self._tick(now, _launch(), _raw())
        self.assertEqual(result["sent"], 1)
        token, payload, collapse_id, expires = self.sent[0]
        self.assertEqual(token, TOKEN_A)
        self.assertEqual(payload["aps"]["alert"]["title"], "T-1h: NROL-132")
        self.assertEqual(payload["launch_id"], "nrol-132")
        self.assertEqual(payload["event"], "t1h")
        self.assertEqual(payload["deeplink"], "launchbuddy://launch/nrol-132")
        self.assertEqual(collapse_id, "t1h_nrol-132")
        self.assertEqual(expires, (NET - timedelta(minutes=50)).timestamp())
        self._tick(now + timedelta(seconds=15), _launch(), _raw())
        self.assertEqual(len(self.sent), 1)

    def test_slip_seen_only_by_the_re_read_holds_the_alert(self):
        """2026-12-05: the list still showed 19:48 when the NET had moved to 21:01."""
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        old_fire = NET - timedelta(hours=1)
        result = self._tick(old_fire + timedelta(seconds=5), _launch(NET), _raw(SLIPPED))
        self.assertEqual(result["sent"], 0)
        self.assertEqual(self.sent, [])
        # It rings an hour before the new time instead.
        new_fire = SLIPPED - timedelta(hours=1)
        result = self._tick(new_fire + timedelta(seconds=5), _launch(SLIPPED), _raw(SLIPPED))
        self.assertEqual(result["sent"], 1)

    def test_rings_again_for_a_later_net_after_it_already_rang(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        self._tick(NET - timedelta(hours=1), _launch(NET), _raw(NET))
        self._tick(SLIPPED - timedelta(hours=1), _launch(SLIPPED), _raw(SLIPPED))
        self.assertEqual(len(self.sent), 2)

    def test_net_moved_a_minute_does_not_ring_twice(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        moved = NET + timedelta(minutes=1)
        self._tick(NET - timedelta(hours=1), _launch(NET), _raw(NET))
        self._tick(moved - timedelta(hours=1), _launch(moved), _raw(moved))
        self.assertEqual(len(self.sent), 1)

    def test_fallback_copy_when_the_list_has_none(self):
        launch = _launch()
        launch.pop("notify_copy")
        self.assertEqual(alerts.alert_copy("t5m", launch), {
            "title": "T-5m: NROL-132",
            "body": "NROL-132 lifts off in 5 minutes.",
        })

    def test_push_copy_is_the_template_even_when_the_list_has_other_text(self):
        launch = _launch()
        launch["notify_copy"] = {"t1h": {"title": "T-1h: RICH COPY", "body": "Last coffee before liftoff."}}
        copy = alerts.alert_copy("t1h", launch)
        self.assertEqual(copy["title"], "T-1h: NROL-132")
        self.assertNotIn("RICH", copy["title"])
        self.assertIn("T-1 hour", copy["body"])

    def test_dead_token_is_removed(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        sender = self._sender({"sent": False, "unregistered": True})
        self._tick(NET - timedelta(hours=1), _launch(), _raw(), sender=sender)
        self.assertEqual(alerts._load(), {})

    def test_all_toggles_off_removes_the_device(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        self.assertFalse(alerts.upsert_device(TOKEN_A, t24h=False, t1h=False, t5m=False))
        self.assertEqual(alerts._load(), {})

    def test_nothing_sent_without_apns_config(self):
        os.environ.pop("APNS_AUTH_KEY")
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        result = self._tick(NET - timedelta(hours=1), _launch(), _raw())
        self.assertEqual(result, {"push": "disabled", "sent": 0})
        self.assertEqual(self.sent, [])

    def test_routes_store_and_remove(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        api = FastAPI()
        alerts.install(api)
        client = TestClient(api)
        stored = client.post("/alerts/device", json={"token": TOKEN_A, "t24h": False, "t1h": True, "t5m": True})
        self.assertEqual(stored.json(), {"stored": True, "push": "enabled"})
        self.assertFalse(alerts._load()[TOKEN_A]["t24h"])
        self.assertEqual(client.post("/alerts/device", json={"token": "z" * 64}).status_code, 400)
        self.assertEqual(client.delete(f"/alerts/device/{TOKEN_A}").json(), {"removed": True})


    def test_one_claim_outlasts_the_time_an_alert_stays_due(self):
        for event, (_lead, grace) in alerts.EVENTS.items():
            self.assertGreater(alerts.claim_seconds(event), grace, event)

    def test_t5m_is_sent_once_across_its_whole_window(self):
        alerts.upsert_device(TOKEN_A, t24h=True, t1h=True, t5m=True)
        sent = []
        start = NET - timedelta(minutes=5)
        with unittest.mock.patch.object(alerts, "apns_configured", return_value=True):
            for offset in range(0, 181, 15):
                alerts.tick(
                    now=start + timedelta(seconds=offset),
                    launches=[_launch()],
                    sender=lambda *args: sent.append(args[2]) or {"sent": True},
                )
        self.assertEqual(sent, ["t5m_nrol-132"])


if __name__ == "__main__":
    unittest.main()
