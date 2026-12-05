"""Launch azimuth, ascent and booster model."""
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import app
import closure_areas
import launch_hazards
import trajectory_model as tm

CAPE = {"lat": 28.56194122, "lon": -80.57735736, "name": "Cape Canaveral, FL"}
VAFB = {"lat": 34.632, "lon": -120.611, "name": "Vandenberg, CA"}

# Shape of a real NAVAREA IV launch warning: south-east from the Cape.
CAPE_SOUTHEAST_NOTICE = (
    "NAVAREA IV 1322/26(11,26).\n"
    "WESTERN NORTH ATLANTIC.\n"
    "FLORIDA.\n"
    "1. HAZARDOUS OPERATIONS, ROCKET LAUNCHING\n"
    "   081215Z TO 081648Z DEC, ALTERNATE\n"
    "   091149Z TO 091622Z, 101123Z TO 101556Z DEC\n"
    "   IN AREAS BOUND BY:\n"
    "   A. 28-35.00N 080-35.00W, 28-39.00N 080-27.00W,\n"
    "      28-10.00N 079-52.00W, 28-02.00N 080-02.00W.\n"
    "   B. 25-48.00N 076-02.00W, 26-10.00N 075-40.00W,\n"
    "      24-52.00N 074-05.00W, 24-30.00N 074-27.00W.\n"
    "2. CANCEL THIS MSG 101656Z DEC 26.\n"
)


def _generate(launch):
    with patch.object(app, "save_cache_to_file"), patch.object(app, "r", None):
        return app.get_launch_trajectory_data(launch)


def _starlink(group, pad, site, net="2026-12-08T13:00:00Z"):
    return {
        "mission": f"Falcon 9 Block 5 | Starlink Group {group}",
        "rocket": "Falcon 9 Block 5",
        "pad": pad,
        "pad_latitude": site["lat"],
        "pad_longitude": site["lon"],
        "orbit": "Low Earth Orbit",
        "net": net,
        "landing_type": "Autonomous Spaceport Drone Ship",
        "landing_location": "A Shortfall of Gravitas",
        "landing_downrange_km": 600.0,
    }


class MissionInclinationTests(unittest.TestCase):
    def setUp(self):
        launch_hazards.set_notices([])

    def test_starlink_group_15_from_vandenberg_flies_the_70_degree_shell(self):
        traj = _generate(_starlink("15-21", "Space Launch Complex 4E", VAFB))
        self.assertAlmostEqual(traj["inclination_deg"], 70.0, delta=0.1)
        self.assertEqual(traj["inclination_source"], "programme")
        # South-south-east out of Vandenberg, not the polar corridor.
        self.assertGreater(traj["launch_azimuth_deg"], 150.0)
        self.assertLess(traj["launch_azimuth_deg"], 168.0)
        self.assertLess(traj["trajectory"][-1]["lat"], 25.0)
        self.assertGreater(traj["trajectory"][-1]["lon"], VAFB["lon"])

    def test_cape_shells_split_north_east_and_south_east(self):
        north = _generate(_starlink("10-40", "Space Launch Complex 40", CAPE))
        south = _generate(_starlink("6-90", "Space Launch Complex 40", CAPE))
        self.assertAlmostEqual(north["inclination_deg"], 53.16, delta=0.1)
        self.assertLess(north["launch_azimuth_deg"], 50.0)
        self.assertGreater(north["trajectory"][-1]["lat"], 35.0)
        self.assertAlmostEqual(south["inclination_deg"], 43.0, delta=0.1)
        self.assertGreater(south["launch_azimuth_deg"], 120.0)
        self.assertLess(south["trajectory"][-1]["lat"], 22.0)

    def test_unknown_starlink_group_uses_the_orbit_family(self):
        traj = _generate(_starlink("31-3", "Space Launch Complex 40", CAPE))
        self.assertEqual(traj["inclination_source"], "orbit_family")

    def test_vandenberg_series_priors_are_labelled_as_priors(self):
        launch = _starlink("0-0", "Space Launch Complex 4E", VAFB)
        launch["mission"] = "Falcon 9 Block 5 | NROL-132"
        traj = _generate(launch)
        self.assertEqual(traj["inclination_source"], "programme_prior")
        self.assertAlmostEqual(traj["inclination_deg"], 70.0, delta=0.1)
        self.assertIsNone(tm.mission_inclination("Falcon 9 | NROL-69", "", CAPE, "Low Earth Orbit"))

    def test_named_orbit_beats_a_programme_guess(self):
        self.assertIsNone(
            tm.mission_inclination("Falcon 9 | NROL-200", "", VAFB, "Sun-Synchronous Orbit")
        )
        known = tm.mission_inclination("Falcon 9 | OneWeb 21", "", VAFB, "Polar Orbit")
        self.assertEqual(known[:2], (87.9, "programme"))

    def test_polar_from_florida_goes_south(self):
        launch = _starlink("0-0", "Space Launch Complex 40", CAPE)
        launch["mission"] = "Falcon 9 Block 5 | Transporter 20"
        launch["orbit"] = "Sun-Synchronous Orbit"
        traj = _generate(launch)
        self.assertGreater(traj["launch_azimuth_deg"], 180.0)
        self.assertLess(traj["launch_azimuth_deg"], 200.0)
        self.assertLess(traj["trajectory"][-1]["lat"], 20.0)

    def test_gto_reports_the_inclination_due_east_reaches(self):
        launch = _starlink("0-0", "Space Launch Complex 40", CAPE)
        launch["mission"] = "Falcon 9 Block 5 | SES-30"
        launch["orbit"] = "Geostationary Transfer Orbit"
        traj = _generate(launch)
        self.assertAlmostEqual(traj["launch_azimuth_deg"], 90.0, delta=6.0)
        self.assertAlmostEqual(traj["inclination_deg"], CAPE["lat"], delta=0.6)


class HazardAzimuthTests(unittest.TestCase):
    def tearDown(self):
        launch_hazards.set_notices([])

    def _notices(self, text=CAPE_SOUTHEAST_NOTICE):
        return launch_hazards.notices_from_texts([text])

    def test_windows_read_shared_month_and_month_rollover(self):
        ref = datetime(2026, 12, 8, 13, 0, tzinfo=timezone.utc)
        windows = tm.hazard_windows(CAPE_SOUTHEAST_NOTICE, ref)
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0][0], datetime(2026, 12, 8, 12, 15, tzinfo=timezone.utc))
        self.assertEqual(windows[1][1], datetime(2026, 12, 9, 16, 22, tzinfo=timezone.utc))
        rollover = tm.hazard_windows("302300Z TO 010400Z DEC", datetime(2026, 12, 1, tzinfo=timezone.utc))
        self.assertEqual(rollover[0][0], datetime(2026, 11, 30, 23, 0, tzinfo=timezone.utc))
        new_year = tm.hazard_windows("020100Z TO 020500Z JAN", datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc))
        self.assertEqual(new_year[0][0].year, 2027)

    def test_notice_parses_to_two_areas(self):
        notices = self._notices()
        self.assertEqual(len(notices), 1)
        self.assertEqual(len(notices[0]["rings"]), 2)
        self.assertEqual(closure_areas.rings_from_notice(CAPE_SOUTHEAST_NOTICE), notices[0]["rings"])

    def test_published_areas_replace_the_table_azimuth(self):
        launch_hazards.set_notices(self._notices())
        # Group 10 is a north-east shell by the table. The range has closed
        # a south-east corridor for this launch, so the corridor wins.
        traj = _generate(_starlink("10-41", "Space Launch Complex 40", CAPE))
        self.assertEqual(traj["inclination_source"], "hazard_areas")
        self.assertGreater(traj["launch_azimuth_deg"], 115.0)
        self.assertLess(traj["launch_azimuth_deg"], 130.0)
        centre = {"lat": 25.33, "lon": -75.07}
        nearest = min(tm.distance_km(centre, p) for p in traj["trajectory"])
        self.assertLess(nearest, 30.0)

    def test_notice_for_another_day_is_ignored(self):
        launch_hazards.set_notices(self._notices())
        traj = _generate(
            _starlink("10-42", "Space Launch Complex 40", CAPE, net="2026-12-20T13:00:00Z")
        )
        self.assertEqual(traj["inclination_source"], "programme")
        self.assertLess(traj["launch_azimuth_deg"], 50.0)

    def test_notice_for_another_pad_is_ignored(self):
        launch_hazards.set_notices(self._notices())
        traj = _generate(_starlink("15-30", "Space Launch Complex 4E", VAFB))
        self.assertEqual(traj["inclination_source"], "programme")

    def test_scattered_areas_are_not_fitted(self):
        net = datetime(2026, 12, 8, 13, 0, tzinfo=timezone.utc)
        notices = self._notices()
        notices[0]["rings"].append([
            {"lat": 33.0, "lon": -74.0}, {"lat": 33.5, "lon": -73.5}, {"lat": 32.8, "lon": -73.2},
        ])
        self.assertIsNone(tm.hazard_azimuth(CAPE, notices, net))

    def test_fetch_failure_keeps_the_last_notices(self):
        launch_hazards.set_notices(self._notices())

        def boom(*args, **kwargs):
            raise RuntimeError("503 under maintenance")

        self.assertFalse(launch_hazards.refresh(get=boom))
        self.assertEqual(len(launch_hazards.notices(background=False)), 1)


class FlightShapeTests(unittest.TestCase):
    def setUp(self):
        launch_hazards.set_notices([])

    def test_ascent_climbs_steadily_and_meets_the_orbit(self):
        traj = _generate(_starlink("10-43", "Space Launch Complex 40", CAPE))
        radii = [p["r"] for p in traj["trajectory"]]
        self.assertEqual(radii[0], 1.0)
        self.assertTrue(all(b >= a for a, b in zip(radii, radii[1:])))
        self.assertAlmostEqual(radii[-1], traj["orbit_path"][0]["r"], places=6)
        end = traj["trajectory"][-1]
        start = traj["orbit_path"][0]
        self.assertLess(tm.distance_km(end, start), 1.0)
        ascent_km = app._polyline_length_km(traj["trajectory"])
        self.assertGreater(ascent_km, 1300.0)
        self.assertLess(ascent_km, 1900.0)

    def test_orbit_path_is_one_revolution_with_the_earth_turning(self):
        traj = _generate(_starlink("10-44", "Space Launch Complex 40", CAPE))
        path = traj["orbit_path"]
        drift = (path[-1]["lon"] - path[0]["lon"] + 180.0) % 360.0 - 180.0
        self.assertAlmostEqual(drift, -23.2, delta=1.0)
        self.assertAlmostEqual(path[-1]["lat"], path[0]["lat"], delta=0.2)
        self.assertAlmostEqual(max(p["lat"] for p in path), 53.16, delta=0.3)

    def test_droneship_leg_is_a_ballistic_arc_to_the_published_range(self):
        traj = _generate(_starlink("15-31", "Space Launch Complex 4E", VAFB))
        leg = traj["booster_trajectory"]
        heights = [(p["r"] - 1.0) * tm.EARTH_RADIUS_KM for p in leg]
        self.assertAlmostEqual(tm.distance_km(VAFB, leg[-1]), 600.0, delta=10.0)
        self.assertEqual(heights[-1], 0.0)
        self.assertAlmostEqual(max(heights), 125.0, delta=5.0)
        self.assertGreater(max(heights), heights[0] + 30.0)

    def test_return_leg_overshoots_then_comes_home(self):
        launch = _starlink("10-45", "Space Launch Complex 40", CAPE)
        launch.update({
            "landing_type": "Return to Launch Site",
            "landing_location": "Landing Zone 40",
            "landing_latitude": 28.5634384,
            "landing_longitude": -80.5752619,
            "landing_downrange_km": 0.3,
        })
        traj = _generate(launch)
        leg = traj["booster_trajectory"]
        ranges = [tm.distance_km(CAPE, p) for p in leg]
        self.assertGreater(max(ranges), ranges[0] + 30.0)
        self.assertLess(ranges[-1], 1.0)
        self.assertEqual(traj["booster_ground_track"], "along_track_return")


if __name__ == "__main__":
    unittest.main()
