"""Narrative generation fills launches missed during an xAI outage."""
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import app


def _ll_launch(net, name):
    return {
        "net": net,
        "name": name,
        "pad": {"name": "SLC-40"},
        "rocket": {"configuration": {"name": "Falcon 9"}},
        "mission": {"orbit": {"name": "LEO"}},
        "status": {"name": "Launch Successful"},
    }


def _narrative_for(net, text):
    stamp = datetime.fromisoformat(net.replace("Z", "+00:00")).strftime("%m/%d %H%M")
    return f"{stamp}: {text}"


# Newest first, matching Launch Library `ordering=-net`.
MISSED_LAUNCHES = [
    ("2026-12-26T22:28:02Z", "Starlink Group 15-21"),
    ("2026-12-21T21:13:57Z", "Starship Flight 16"),
    ("2026-12-19T11:18:00Z", "Amazon Leo LF-04"),
    ("2026-12-17T06:19:16Z", "USSF-491"),
    ("2026-12-14T02:10:58Z", "USSF-321"),
    ("2026-12-11T14:00:00Z", "NROL-53"),
    ("2026-12-07T15:50:00Z", "OneWeb 21"),
    ("2026-12-05T21:00:00Z", "NROL-132"),
    ("2026-12-04T12:55:00Z", "CHORUS"),
    ("2026-11-30T04:22:05Z", "USSF-380"),
    ("2026-11-29T15:47:23Z", "Cygnus CRS-2 NG-25"),
    ("2026-11-24T16:08:59Z", "USSF-266"),
    ("2026-11-22T12:23:56Z", "NROL-136"),
    ("2026-11-21T04:20:35Z", "USSF-317"),
]


class NarrativeBackfillTests(unittest.TestCase):
    def setUp(self):
        app._reset_cache_coordination_for_tests()

    def _fetch_response(self, launches):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"results": [_ll_launch(net, name) for net, name in launches]}
        return response

    def test_fetch_window_is_bounded_and_larger_than_five(self):
        existing = ["11/13 2247: Starship Flight 15"]
        fake_launches = self._fetch_response([
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
        ])
        with patch.object(app.requests, "get", return_value=fake_launches) as get_mock, \
             patch.object(app, "call_grok", side_effect=AssertionError("called Grok")):
            result = app.generate_narratives(existing_narratives=existing)

        url = get_mock.call_args[0][0]
        self.assertIn(f"limit={app.NARRATIVE_FETCH_LIMIT}", url)
        self.assertNotIn("limit=5", url)
        self.assertIn("ordering=-net", url)
        self.assertGreaterEqual(app.NARRATIVE_FETCH_LIMIT, 14)
        self.assertLessEqual(app.NARRATIVE_FETCH_LIMIT, 40)
        self.assertEqual(app.NARRATIVE_LOOKBACK_DAYS, 90)
        self.assertEqual(result, existing)

    def test_fills_every_launch_since_the_newest_narrative(self):
        existing = [
            "11/13 2247: Starship Flight 15",
            "11/12 0436: USSF-627",
            "11/07 0048: USSF-432",
        ]
        fetched = MISSED_LAUNCHES + [
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
            ("2026-11-12T04:36:30Z", "USSF-627"),
            ("2026-11-07T00:48:42Z", "USSF-432"),
            ("2026-08-01T00:00:00Z", "Ancient Mission"),
        ]
        grok_lines = [
            _narrative_for(net, f"Generated {name}")
            for net, name in MISSED_LAUNCHES
        ]
        prompts = []

        def fake_grok(prompt, temperature=0.7, max_tokens=4000, timeout=None):
            prompts.append(prompt)
            return "launch_descriptions = [" + ", ".join(f'"{line}"' for line in grok_lines) + "]"

        with patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", side_effect=fake_grok):
            result = app.generate_narratives(existing_narratives=existing)

        self.assertEqual(len(prompts), 1)
        for net, name in MISSED_LAUNCHES:
            self.assertIn(name, prompts[0])
        self.assertNotIn("USSF-432", prompts[0])
        self.assertNotIn("Starship Flight 15", prompts[0])
        self.assertNotIn("Ancient Mission", prompts[0])
        self.assertEqual(result[:14], grok_lines)
        self.assertEqual(result[14:], existing)
        self.assertEqual(len(result), 17)

    def test_does_not_regenerate_existing_narratives(self):
        existing = [
            "12/26 2228: Already written Starlink",
            "11/13 2247: Starship Flight 15",
        ]
        fetched = [
            ("2026-12-26T22:28:02Z", "Starlink Group 15-21"),
            ("2026-12-21T21:13:57Z", "Starship Flight 16"),
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
        ]
        new_line = _narrative_for("2026-12-21T21:13:57Z", "Generated Flight 16")

        with patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", return_value=f'launch_descriptions = ["{new_line}"]') as grok:
            result = app.generate_narratives(existing_narratives=existing)

        prompt = grok.call_args[0][0]
        self.assertIn("Starship Flight 16", prompt)
        self.assertNotIn("Starlink Group 15-21", prompt)
        self.assertEqual(result[0], existing[0])
        self.assertEqual(result[1], new_line)
        self.assertEqual(result[2], existing[1])

    def test_second_refresh_does_not_call_grok_again(self):
        existing = ["11/13 2247: Starship Flight 15"]
        fetched = [
            ("2026-11-21T04:20:35Z", "USSF-317"),
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
        ]
        new_line = _narrative_for("2026-11-21T04:20:35Z", "Generated USSF-317")

        with patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", return_value=f'launch_descriptions = ["{new_line}"]') as grok:
            first = app.generate_narratives(existing_narratives=existing)
            second = app.generate_narratives(existing_narratives=first)

        self.assertEqual(grok.call_count, 1)
        self.assertEqual(second, first)

    def test_grok_failure_backs_off_instead_of_retrying_immediately(self):
        existing = ["11/13 2247: Starship Flight 15"]
        fetched = [
            ("2026-11-21T04:20:35Z", "USSF-317"),
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
        ]
        with patch.object(app, "r", None), \
             patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", side_effect=ValueError("403 no credits")) as grok:
            with self.assertRaises(ValueError):
                app.generate_narratives(existing_narratives=existing)
            with self.assertRaises(ValueError) as raised:
                app.generate_narratives(existing_narratives=existing)

        self.assertEqual(grok.call_count, 1)
        self.assertIn("backing off", str(raised.exception))
        self.assertGreater(app._narrative_grok_backoff["until"], 0)
        self.assertEqual(app._narrative_grok_backoff["failures"], 1)

    def test_backoff_expires_and_then_retries_once(self):
        existing = ["11/13 2247: Starship Flight 15"]
        fetched = [
            ("2026-11-21T04:20:35Z", "USSF-317"),
            ("2026-11-13T22:47:36Z", "Starship Flight 15"),
        ]
        new_line = _narrative_for("2026-11-21T04:20:35Z", "Generated USSF-317")
        with patch.object(app, "r", None), \
             patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", side_effect=ValueError("403 no credits")):
            with self.assertRaises(ValueError):
                app.generate_narratives(existing_narratives=existing)

        app._narrative_grok_backoff["until"] = 0.0
        with patch.object(app, "r", None), \
             patch.object(app.requests, "get", return_value=self._fetch_response(fetched)), \
             patch.object(app, "call_grok", return_value=f'launch_descriptions = ["{new_line}"]') as grok:
            result = app.generate_narratives(existing_narratives=existing)

        self.assertEqual(grok.call_count, 1)
        self.assertEqual(result[0], new_line)
        self.assertEqual(result[1], existing[0])

    def test_refresh_during_backoff_keeps_cached_narratives(self):
        cached = ["11/13 2247: Starship Flight 15"]
        app._narrative_grok_backoff.update({"until": 10**12, "failures": 2})
        with patch.object(app, "get_cached_data", side_effect=lambda key, strict=False: cached if key == app.CACHE_KEY else None), \
             patch.object(app, "set_cached_data", return_value=True), \
             patch.object(app, "call_grok", side_effect=AssertionError("called Grok")), \
             patch.object(app.requests, "get", side_effect=AssertionError("fetched launches")):
            result = app.refresh_narratives_internal()
        self.assertEqual(result, cached)

    def test_per_refresh_cap_keeps_newest_first_across_cycles(self):
        existing = ["11/13 2247: Starship Flight 15"]
        extra = [
            (f"2026-12-{day:02d}T12:00:00Z", f"Mission {day}")
            for day in range(26, 4, -1)
        ]
        self.assertGreater(len(extra), app.NARRATIVE_MAX_PER_REFRESH)
        first_batch = extra[: app.NARRATIVE_MAX_PER_REFRESH]
        first_lines = [_narrative_for(net, f"Generated {name}") for net, name in first_batch]

        def grok_for(lines):
            return "launch_descriptions = [" + ", ".join(f'"{line}"' for line in lines) + "]"

        with patch.object(app.requests, "get", return_value=self._fetch_response(extra + [("2026-11-13T22:47:36Z", "Starship Flight 15")])), \
             patch.object(app, "call_grok", return_value=grok_for(first_lines)) as grok:
            first = app.generate_narratives(existing_narratives=existing)

        self.assertEqual(grok.call_count, 1)
        self.assertEqual(len(first), 1 + app.NARRATIVE_MAX_PER_REFRESH)
        self.assertEqual(first[0], first_lines[0])
        self.assertEqual(first[-1], existing[0])

        remaining = extra[app.NARRATIVE_MAX_PER_REFRESH :]
        remaining_lines = [_narrative_for(net, f"Generated {name}") for net, name in remaining]
        with patch.object(app.requests, "get", return_value=self._fetch_response(extra + [("2026-11-13T22:47:36Z", "Starship Flight 15")])), \
             patch.object(app, "call_grok", return_value=grok_for(remaining_lines)):
            second = app.generate_narratives(existing_narratives=first)

        self.assertEqual(second[: len(extra)], first_lines + remaining_lines)
        self.assertEqual(second[-1], existing[0])

    def test_endpoint_shape_is_unchanged(self):
        from fastapi.testclient import TestClient

        payload = {
            "descriptions": ["11/13 2247: Starship Flight 15"],
            "last_updated": "2026-11-21T23:54:53Z",
        }

        def stored(key, strict=False):
            if key == app.CACHE_KEY:
                return payload["descriptions"]
            if key == app.CACHE_TIME_KEY:
                return payload["last_updated"]
            return None

        with patch.object(app, "get_cached_data", side_effect=stored):
            response = TestClient(app.app).get("/recent_launches_narratives")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"descriptions", "last_updated"})
        self.assertEqual(response.json()["descriptions"], payload["descriptions"])


if __name__ == "__main__":
    unittest.main()
