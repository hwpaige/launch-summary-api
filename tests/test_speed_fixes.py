"""Upstream waits run side by side, and unchanged documents are not sent again."""
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app


class _NoRedis(unittest.TestCase):
    def setUp(self):
        app._reset_cache_coordination_for_tests()
        self._redis = app.r
        app.r = None
        self.client = TestClient(app.app)

    def tearDown(self):
        app.r = self._redis
        app._reset_cache_coordination_for_tests()


class ParallelWeatherTests(_NoRedis):
    def test_all_sites_are_fetched_at_the_same_time(self):
        calls = len(app.WEATHER_LOCATIONS) * 2
        together = threading.Barrier(calls, timeout=5)

        def observation(location=None, **_kwargs):
            together.wait()  # raises unless every call is in flight at once
            return {"temperature_c": 20, "site": location}

        def forecast(location=None, **_kwargs):
            together.wait()
            return {"hourly": {"site": location}}

        with patch.object(app, "fetch_weather", side_effect=observation), \
                patch.object(app, "fetch_forecast", side_effect=forecast):
            result = app._fetch_all_weather()

        self.assertEqual(list(result["weather"]), app.WEATHER_LOCATIONS)
        for name, data in result["weather"].items():
            self.assertEqual(data["site"], name)
            self.assertEqual(data["forecast"]["hourly"]["site"], name)
            self.assertTrue(data["last_updated"])

    def test_nearby_weather_fetches_observation_and_forecast_together(self):
        together = threading.Barrier(2, timeout=5)
        seen = {}

        def observation(**kwargs):
            together.wait()
            seen["observation"] = kwargs
            return {"temperature_c": 20}

        def forecast(**kwargs):
            together.wait()
            seen["forecast"] = kwargs
            return {"hourly": {}}

        with patch.object(app, "fetch_weather", side_effect=observation), \
                patch.object(app, "fetch_forecast", side_effect=forecast):
            data = app._fetch_user_weather(30.27, -97.74, "KAUS")

        self.assertEqual(seen["observation"], {"station_id": "KAUS", "lat": 30.27, "lon": -97.74})
        self.assertEqual(seen["forecast"], {"lat": 30.27, "lon": -97.74})
        self.assertEqual(data["forecast"], {"hourly": {}})
        self.assertTrue(data["last_updated"])

    def test_a_failed_site_fetch_still_raises(self):
        with patch.object(app, "fetch_weather", side_effect=RuntimeError("boom")), \
                patch.object(app, "fetch_forecast", return_value=None):
            with self.assertRaises(RuntimeError):
                app._fetch_all_weather()


class WeatherLocationNameTests(_NoRedis):
    def test_an_unknown_name_does_not_refresh_every_site(self):
        with patch.object(app, "refresh_weather_internal") as refresh:
            response = self.client.get("/weather/nowhere")
        refresh.assert_not_called()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"error": "Weather unavailable for nowhere"})

    def test_a_site_name_matches_in_any_letter_case(self):
        site = app.WEATHER_LOCATIONS[0]
        app._set_weather_loc(site, {"temperature_c": 21, "forecast": {"hourly": {}}, "last_updated": "2026-11-29T22:00:00Z"})
        with patch.object(app, "refresh_weather_internal") as refresh:
            exact = self.client.get(f"/weather/{site}")
            lower = self.client.get(f"/weather/{site.lower()}")
        refresh.assert_not_called()
        self.assertEqual(exact.json()["temperature_c"], 21)
        self.assertEqual(lower.json(), exact.json())


class MetricsHistoryReadTests(unittest.TestCase):
    def test_a_short_range_reads_only_its_share_of_the_history(self):
        self.assertEqual(app._metrics_history_read_limit("1h"), 152)
        self.assertLess(app._metrics_history_read_limit("24h"), app.HISTORY_LIMIT // 10)
        self.assertLess(app._metrics_history_read_limit("7d"), app.HISTORY_LIMIT)
        self.assertEqual(app._metrics_history_read_limit("30d"), app.HISTORY_LIMIT)
        self.assertEqual(app._metrics_history_read_limit("anything else"), app.HISTORY_LIMIT)

    def test_the_read_limit_reaches_redis(self):
        class FakeRedis:
            def __init__(self):
                self.ranges = []

            def hgetall(self, _key):
                return {}

            def hincrby(self, *_args):
                return 1

            def lrange(self, _key, start, stop):
                self.ranges.append((start, stop))
                return []

        fake = FakeRedis()
        with patch.object(app, "r", fake):
            app.get_metrics(range_type="1h")
            app.get_metrics(range_type="30d")
        self.assertEqual(fake.ranges, [(0, 151), (0, app.HISTORY_LIMIT - 1)])


class EtagTests(_NoRedis):
    def _launches(self, stamp):
        launch = {"id": "u1", "name": "Next", "mission": "Next", "net": "2026-12-01T00:00:00Z",
                  "status": "Go", "rocket": "Falcon 9", "orbit": "LEO", "pad": "SLC-40"}
        return {"upcoming": [launch], "previous": [], "last_updated": stamp}

    def _serving(self, data):
        return patch.object(app, "get_cached_data", return_value=data), \
            patch.object(app, "set_cached_data", return_value=True), \
            patch.object(app, "save_cache_to_file")

    def test_an_unchanged_launch_list_answers_304_with_no_body(self):
        a, b, c = self._serving(self._launches("2026-11-18T02:46:35Z"))
        with a, b, c:
            first = self.client.get("/launches_slim")
            etag = first.headers["etag"]
            again = self.client.get("/launches_slim", headers={"If-None-Match": etag})
            other = self.client.get("/launches_slim", headers={"If-None-Match": 'W/"something-else"'})
        self.assertEqual(first.status_code, 200)
        self.assertTrue(etag.startswith('W/"'))
        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.content, b"")
        self.assertEqual(again.headers["etag"], etag)
        self.assertEqual(other.status_code, 200)
        self.assertEqual(other.json(), first.json())

    def test_a_changed_launch_list_is_sent_in_full(self):
        a, b, c = self._serving(self._launches("2026-11-18T02:46:35Z"))
        with a, b, c:
            etag = self.client.get("/launches_slim").headers["etag"]
        app._reset_cache_coordination_for_tests()
        a, b, c = self._serving(self._launches("2026-11-18T03:00:00Z"))
        with a, b, c:
            changed = self.client.get("/launches_slim", headers={"If-None-Match": etag})
        self.assertEqual(changed.status_code, 200)
        self.assertNotEqual(changed.headers["etag"], etag)
        self.assertEqual(changed.json()["last_updated"], "2026-11-18T03:00:00Z")

    def test_the_same_tag_covers_gzip_and_plain(self):
        a, b, c = self._serving(self._launches("2026-11-18T02:46:35Z"))
        with a, b, c:
            plain = self.client.get("/launches_slim", headers={"Accept-Encoding": "identity"})
            zipped = self.client.get("/launches_slim", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(plain.headers["etag"], zipped.headers["etag"])

    def test_a_satellite_catalog_answers_304_until_it_is_fetched_again(self):
        def payload(fetched_at):
            return {"group": "starlink", "fetched_at": fetched_at, "count": 1,
                    "satellites": [{"name": "STARLINK-1"}], "source": "celestrak"}

        scope = {"type": "http", "headers": []}
        doc = app._render_satellite_http(payload("2026-11-29T22:00:00Z"))
        first = app._encoded_satellite_response(doc, app.Request(scope), stale=False, cache_state="hit")
        etag = first.headers["etag"]
        asking = app.Request({"type": "http", "headers": [(b"if-none-match", etag.encode())]})

        same = app._encoded_satellite_response(doc, asking, stale=False, cache_state="hit")
        self.assertEqual(same.status_code, 304)
        self.assertEqual(same.body, b"")
        self.assertEqual(same.headers["x-satellite-cache"], "hit")

        stale = app._encoded_satellite_response(doc, asking, stale=True, cache_state="stale")
        self.assertEqual(stale.status_code, 200)

        newer = app._render_satellite_http(payload("2026-11-29T23:00:00Z"))
        refetched = app._encoded_satellite_response(newer, asking, stale=False, cache_state="hit")
        self.assertEqual(refetched.status_code, 200)
        self.assertNotEqual(refetched.headers["etag"], etag)


if __name__ == "__main__":
    unittest.main()
