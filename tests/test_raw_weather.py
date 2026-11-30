"""Raw weather grids: GRIB2 reading, cropping, and the routes, with no network."""
import gzip
import io
import struct
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import raw_weather as rw


def _u16s(value):
    return struct.pack(">H", (0x8000 | -value) if value < 0 else value)


def _u32s(value):
    return struct.pack(">I", (0x80000000 | -value) if value < 0 else value)


def _section(number, body):
    return struct.pack(">IB", len(body) + 5, number) + body


def _message(sec3_body, sec5_body, data):
    body = (
        _section(1, b"\0" * 16)
        + _section(3, sec3_body)
        + _section(4, b"\0" * 29)
        + _section(5, sec5_body)
        + _section(6, b"\xff")
        + _section(7, data)
        + b"7777"
    )
    return b"GRIB\0\0\0\x02" + struct.pack(">Q", 16 + len(body)) + body


def _sec5(points, template, reference, binary, decimal, bits):
    return (
        struct.pack(">IH", points, template)
        + struct.pack(">f", reference)
        + _u16s(binary)
        + _u16s(decimal)
        + bytes([bits, 0])
    )


def latlon_message(packed, north=40.0, west=-100.0, step=0.01, reference=-999.0, decimal=1, bits=16):
    """An MRMS style message: 16-bit PNG packing on a lat/lon grid."""
    ny, nx = packed.shape
    sec3 = bytearray(67)
    sec3[7:9] = struct.pack(">H", 0)
    sec3[25:33] = struct.pack(">II", nx, ny)
    sec3[41:45] = _u32s(int(round((north - step / 2) * 1e6)))
    sec3[45:49] = _u32s(int(round((west + step / 2 + 360) * 1e6)))
    sec3[58:62] = struct.pack(">I", int(round(step * 1e6)))
    sec3[62:66] = struct.pack(">I", int(round(step * 1e6)))
    sec3[66] = 0
    png = io.BytesIO()
    Image.fromarray(packed.astype(np.uint16 if bits == 16 else np.uint8)).save(png, "PNG")
    scaled_reference = reference * 10**decimal
    return _message(bytes(sec3), _sec5(nx * ny, 41, scaled_reference, 0, decimal, bits), png.getvalue())


HRRR_GRID = dict(lat1=21.138123, lon1=237.280472, lad=38.5, lov=262.5, dx=3000.0, latin=38.5)


def lambert_message(values, bits=10, reference=0.0, decimal=1, nx=None, ny=None, grid=HRRR_GRID):
    """A simple-packed message on a Lambert grid; `values` are the packed integers."""
    ny, nx = (ny, nx) if nx else values.shape
    sec3 = bytearray(68)
    sec3[7:9] = struct.pack(">H", 30)
    sec3[25:33] = struct.pack(">II", nx, ny)
    sec3[33:37] = _u32s(int(round(grid["lat1"] * 1e6)))
    sec3[37:41] = struct.pack(">I", int(round(grid["lon1"] * 1e6)))
    sec3[42:46] = _u32s(int(round(grid["lad"] * 1e6)))
    sec3[46:50] = struct.pack(">I", int(round(grid["lov"] * 1e6)))
    sec3[50:54] = struct.pack(">I", int(round(grid["dx"] * 1e3)))
    sec3[54:58] = struct.pack(">I", int(round(grid["dx"] * 1e3)))
    sec3[59] = 64
    sec3[60:64] = _u32s(int(round(grid["latin"] * 1e6)))
    sec3[64:68] = _u32s(int(round(grid["latin"] * 1e6)))
    flat = np.asarray(values, dtype=np.int64).ravel()
    bit_rows = ((flat[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    data = np.packbits(bit_rows.ravel()).tobytes()
    return _message(bytes(sec3), _sec5(flat.size, 0, reference * 10**decimal, 0, decimal, bits), data)


def radar_data(packed=None, key="CONUS/x/MRMS_x_20261129-230800.grib2.gz", valid=None):
    if packed is None:
        packed = np.full((400, 600), 9890, dtype=np.uint16)  # -10 dBZ: no echo
        packed[0:100, 0:100] = 0  # -999: no coverage
        packed[150:250, 250:350] = 9990 + 350  # 35 dBZ
    decoded = rw.decode_radar(latlon_message(packed))
    decoded.update(
        {"key": key, "valid": valid or datetime.now(timezone.utc), "version": key.rsplit("_", 1)[-1].split(".")[0]}
    )
    return decoded


class FakeRedis:
    """The few commands raw_weather uses, with no expiry."""

    def __init__(self):
        self.store = {}
        self.broken = False

    def get(self, key):
        if self.broken:
            raise ConnectionError("redis down")
        return self.store.get(key)

    def set(self, key, value, ex=None, nx=False):
        if self.broken:
            raise ConnectionError("redis down")
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True


class GribReadingTests(unittest.TestCase):
    def test_radar_bytes_mean_what_the_header_says(self):
        packed = np.array([[0, 9000, 9989, 9990, 9995, 10340, 65535]], dtype=np.uint16)
        values = rw.decode_radar(latlon_message(packed))["values"][0]
        # -999 none, -99 and -0.1 no echo, 0 dBZ, 0.5 dBZ, 35 dBZ, off the top of the scale
        self.assertEqual(values.tolist(), [0, 1, 1, 2, 3, 72, 255])
        self.assertEqual((72 - 2) / 2, 35.0)

    def test_other_mrms_products_keep_their_own_scales(self):
        # Rain rate: -3 no coverage, 0 none, 0.2 mm/h is the least drawn and must not round to none.
        packed = np.array([[0, 30, 32, 35, 280, 3000]], dtype=np.uint16)  # -3, 0, 0.2, 0.5, 25, 297 mm/h
        message = latlon_message(packed, reference=-3.0, decimal=1)
        values = rw.decode_radar(message, rw.MRMS_PRODUCTS["rain"])["values"][0]
        self.assertEqual(values.tolist(), [0, 1, 3, 3, 52, 255])
        self.assertEqual((52 - 2) / 2, 25.0)
        # Echo tops in km: -3 no coverage, -1 none, 0.5 km, 12 km.
        packed = np.array([[0, 2000, 3500, 15000]], dtype=np.uint16)
        message = latlon_message(packed, reference=-3.0, decimal=3)
        values = rw.decode_radar(message, rw.MRMS_PRODUCTS["echotop18"])["values"][0]
        self.assertEqual(values.tolist(), [0, 1, 8, 146])
        self.assertEqual((146 - 2) / 12, 12.0)
        # Liquid: below 0.5 kg/m2 is none.
        packed = np.array([[0, 20, 33, 35, 130]], dtype=np.uint16)  # -3, -1, 0.3, 0.5, 10
        message = latlon_message(packed, reference=-3.0, decimal=1)
        values = rw.decode_radar(message, rw.MRMS_PRODUCTS["vil"])["values"][0]
        self.assertEqual(values.tolist(), [0, 1, 1, 4, 32])

    def test_eight_bit_mrms_packing_is_read(self):
        packed = np.array([[0, 20, 35, 130]], dtype=np.uint8)
        message = latlon_message(packed, reference=-3.0, decimal=1, bits=8)
        values = rw.decode_radar(message, rw.MRMS_PRODUCTS["vil"])["values"][0]
        self.assertEqual(values.tolist(), [0, 1, 4, 32])

    def test_radar_grid_is_read_from_the_file(self):
        grid = rw.decode_radar(latlon_message(np.zeros((30, 50), dtype=np.uint16)))["grid"]
        self.assertEqual((grid["nx"], grid["ny"]), (50, 30))
        self.assertAlmostEqual(grid["lat1"], 39.995)
        self.assertAlmostEqual(grid["lon1"], -99.995)
        self.assertAlmostEqual(grid["dx"], 0.01)

    def test_radar_refuses_other_packing(self):
        message = lambert_message(np.zeros((2, 2), dtype=np.int64))
        with self.assertRaises(rw.RawWeatherError):
            rw.decode_radar(message)

    def test_simple_packing_round_trip_at_odd_bit_widths(self):
        rng = np.random.default_rng(7)
        for bits in (1, 7, 10, 11, 14, 16):
            # More points than one unpacking piece, so the piece boundary is crossed.
            packed = rng.integers(0, 2**bits, size=8 * 32768 + 1234)
            sec = rw.sections(lambert_message(packed, bits=bits, reference=-5.0, decimal=1, nx=packed.size, ny=1))
            got = rw.unpack_simple(sec[5], sec[7])
            np.testing.assert_allclose(got, -5.0 + packed / 10.0, atol=1e-3, err_msg=f"{bits} bits")

    def test_two_wind_parts_become_a_speed_in_knots(self):
        u = np.full((4, 5), 30 + 500, dtype=np.int64)  # 3 m/s with a -50 reference
        v = np.full((4, 5), 40 + 500, dtype=np.int64)  # 4 m/s
        out = rw.decode_field(
            [lambert_message(u, bits=11, reference=-50.0), lambert_message(v, bits=11, reference=-50.0)],
            rw.MS_TO_KT,
        )
        self.assertEqual(out["values"].shape, (4, 5))
        self.assertTrue((out["values"] == 10).all())  # 5 m/s is 9.7 kt

    def test_values_are_clamped_to_a_byte(self):
        out = rw.decode_field([lambert_message(np.array([[0, 1000, 4000]]), bits=12, decimal=0)], 1.0)
        self.assertEqual(out["values"].tolist(), [[0, 255, 255]])

    def test_truncated_message_is_an_error(self):
        message = lambert_message(np.zeros((2, 2), dtype=np.int64))
        with self.assertRaises(rw.RawWeatherError):
            rw.split_messages(message[:-10])

    def test_index_ranges(self):
        index = (
            "1:0:d=2026112922:REFC:entire atmosphere:1 hour fcst:\n"
            "2:100:d=2026112922:VUCSH:0-1000 m above ground:1 hour fcst:\n"
            "3:200:d=2026112922:VUCSH:0-6000 m above ground:1 hour fcst:\n"
            "4:300:d=2026112922:VVCSH:0-6000 m above ground:1 hour fcst:\n"
        )
        got = rw.index_ranges(index, [("VUCSH", "0-6000 m"), ("VVCSH", "0-6000 m")])
        self.assertEqual(got, ["bytes=200-299", "bytes=300-"])
        with self.assertRaises(rw.RawWeatherError):
            rw.index_ranges(index, [("GUST", "surface")])


class PlacementTests(unittest.TestCase):
    def test_lambert_cell_matches_hrrr_corners(self):
        grid = rw.lambert_grid(rw.sections(lambert_message(np.zeros((1, 1), dtype=np.int64)))[3])
        grid.update({"nx": 1799, "ny": 1059})
        column, row = rw.lambert_cell(grid, 21.138123, 237.280472 - 360)
        self.assertAlmostEqual(column, 0, places=3)
        self.assertAlmostEqual(row, 0, places=3)
        # HRRR's published north-east corner.
        column, row = rw.lambert_cell(grid, 47.8422, -60.9172)
        self.assertAlmostEqual(column, 1798, delta=0.5)
        self.assertAlmostEqual(row, 1058, delta=0.5)

    def test_field_window_snaps_and_clamps(self):
        grid = rw.lambert_grid(rw.sections(lambert_message(np.zeros((1, 1), dtype=np.int64)))[3])
        grid.update({"nx": 1799, "ny": 1059})
        i0, i1, j0, j1 = rw.field_window(grid, 34.74, -120.57, 10)
        self.assertEqual((i0 % 20, j0 % 20, j1 % 20), (0, 0, 0))
        self.assertEqual(i0, 0)  # the box runs off the grid's western edge
        column, row = rw.lambert_cell(grid, 34.74, -120.57)
        self.assertTrue(i0 <= column < i1 and j0 <= row < j1)
        # Two viewers a few kilometres apart get the same piece.
        self.assertEqual(rw.field_window(grid, 34.74, -120.57, 10), rw.field_window(grid, 34.76, -120.55, 10))
        self.assertIsNone(rw.field_window(grid, 21.0, -157.0, 10))

    def test_radar_window(self):
        grid = {"nx": 7000, "ny": 3500, "lat1": 54.995, "lon1": -129.995, "dx": 0.01, "dy": 0.01}
        self.assertEqual(rw.radar_window(grid, 34.74, -120.57, 10), (1500, 2500, 400, 1400, 40, -126))
        # Clamped at the mosaic's southern and eastern edges.
        row0, row1, col0, col1, north, west = rw.radar_window(grid, 21.0, -61.0, 10)
        self.assertEqual((row1, col1), (3500, 7000))
        self.assertIsNone(rw.radar_window(grid, 21.0, -157.0, 10))
        self.assertIsNone(rw.radar_window(grid, 64.8, -147.7, 10))


def hold(layer, data):
    layer.data = data
    layer.known = rw._meta_of(data)
    layer.checked_at = time.time()


class RouteTests(unittest.TestCase):
    def setUp(self):
        rw.reset_state()
        app = FastAPI()
        rw.install(app)
        self.client = TestClient(app)

    def tearDown(self):
        rw.reset_state()

    def _hold(self, layer, data):
        hold(layer, data)

    def test_radar_crop_is_a_png_of_values(self):
        self._hold(rw.radar_layer, radar_data())
        response = self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0, "span": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual(response.headers["x-wx-north"], "39")
        self.assertEqual(response.headers["x-wx-west"], "-98")
        self.assertEqual(response.headers["x-wx-dlat"], "0.01")
        self.assertIn("dBZ=(v-2)/2", response.headers["x-wx-encoding"])
        image = np.asarray(Image.open(io.BytesIO(response.content)))
        self.assertEqual(image.shape, (200, 200))
        # Source rows 150-250 and columns 250-350 hold 35 dBZ; the crop starts at row 100, column 200.
        self.assertEqual(int(image[60, 60]), 72)
        self.assertEqual(int(image[10, 10]), 1)

    def test_radar_step_thins_the_grid(self):
        self._hold(rw.radar_layer, radar_data())
        response = self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0, "span": 2, "step": 2})
        self.assertEqual(np.asarray(Image.open(io.BytesIO(response.content))).shape, (100, 100))
        self.assertEqual(response.headers["x-wx-dlat"], "0.02")

    def test_radar_outside_coverage_is_404(self):
        self._hold(rw.radar_layer, radar_data())
        self.assertEqual(self.client.get("/wx/radar", params={"lat": 21.0, "lon": -157.0}).status_code, 404)

    def test_radar_etag_gives_304_until_a_new_frame(self):
        self._hold(rw.radar_layer, radar_data())
        params = {"lat": 38.0, "lon": -97.0, "span": 2}
        first = self.client.get("/wx/radar", params=params)
        again = self.client.get("/wx/radar", params=params, headers={"If-None-Match": first.headers["etag"]})
        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.content, b"")
        self._hold(rw.radar_layer, radar_data(key="CONUS/x/MRMS_x_20261129-231000.grib2.gz"))
        newer = self.client.get("/wx/radar", params=params, headers={"If-None-Match": first.headers["etag"]})
        self.assertEqual(newer.status_code, 200)

    def test_stale_radar_is_503_so_the_app_reads_noaa(self):
        old = datetime.now(timezone.utc) - timedelta(seconds=rw.RADAR_MAX_AGE_SEC + 60)
        self._hold(rw.radar_layer, radar_data(valid=old))
        self.assertEqual(self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0}).status_code, 503)

    def test_noaa_failure_is_503(self):
        with mock.patch.object(rw.radar_layer, "fetch", side_effect=rw.RawWeatherError("down")):
            self.assertEqual(self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0}).status_code, 503)

    def test_first_request_fetches_once_and_later_ones_reuse_it(self):
        data = radar_data()
        with mock.patch.object(rw.radar_layer, "fetch", return_value=data) as fetch:
            for _ in range(3):
                self.assertEqual(self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0}).status_code, 200)
        self.assertEqual(fetch.call_count, 1)

    def test_a_due_check_that_is_quick_serves_the_new_frame_at_once(self):
        self._hold(rw.radar_layer, radar_data())
        rw.radar_layer.checked_at = time.time() - rw.RADAR_CHECK_SEC - 1
        newer = radar_data(key="CONUS/x/MRMS_x_20261129-231000.grib2.gz")
        with mock.patch.object(rw.radar_layer, "fetch", return_value=newer):
            response = self.client.get("/wx/radar", params={"lat": 38.0, "lon": -97.0, "span": 2})
        self.assertIn("20261129-231000", response.headers["etag"])
        self.assertNotIn("x-wx-refreshing", response.headers)

    def test_a_due_check_that_is_slow_serves_the_old_frame_and_says_so(self):
        self._hold(rw.radar_layer, radar_data())
        rw.radar_layer.checked_at = time.time() - rw.RADAR_CHECK_SEC - 1
        newer = radar_data(key="CONUS/x/MRMS_x_20261129-231000.grib2.gz")
        release = threading.Event()

        def slow(previous):
            release.wait(5)
            return newer

        params = {"lat": 38.0, "lon": -97.0, "span": 2}
        with mock.patch.object(rw, "REFRESH_WAIT_SEC", 0.05), mock.patch.object(rw.radar_layer, "fetch", side_effect=slow):
            response = self.client.get("/wx/radar", params=params)
            self.assertIn("20261129-230800", response.headers["etag"])
            self.assertEqual(response.headers["x-wx-refreshing"], "1")
            release.set()
            deadline = time.time() + 5
            while rw.radar_layer.refresh_lock.locked() and time.time() < deadline:
                time.sleep(0.01)
            again = self.client.get("/wx/radar", params=params, headers={"If-None-Match": response.headers["etag"]})
        self.assertEqual(again.status_code, 200)
        self.assertIn("20261129-231000", again.headers["etag"])

    def test_other_products_have_their_own_route_and_encoding(self):
        packed = np.full((400, 600), 30, dtype=np.uint16)
        packed[150:250, 250:350] = 30 + 100  # 10 kg/m2
        decoded = rw.decode_radar(latlon_message(packed, reference=-3.0, decimal=1), rw.MRMS_PRODUCTS["vil"])
        decoded.update({"key": "k", "valid": datetime.now(timezone.utc), "version": "20261129-230800"})
        self._hold(rw.MRMS_LAYERS["vil"], decoded)
        response = self.client.get("/wx/mrms/vil", params={"lat": 38.0, "lon": -97.0, "span": 2})
        self.assertEqual(response.status_code, 200)
        self.assertIn("kg/m2=(v-2)/3", response.headers["x-wx-encoding"])
        self.assertIn("VIL_00.50", response.headers["x-wx-source"])
        image = np.asarray(Image.open(io.BytesIO(response.content)))
        self.assertEqual(int(image[60, 60]), 32)
        self.assertEqual(self.client.get("/wx/mrms/nope", params={"lat": 38.0, "lon": -97.0}).status_code, 404)

    def test_mrms_radar_is_the_same_as_the_radar_route(self):
        self._hold(rw.radar_layer, radar_data())
        params = {"lat": 38.0, "lon": -97.0, "span": 2}
        self.assertEqual(self.client.get("/wx/mrms/radar", params=params).content, self.client.get("/wx/radar", params=params).content)

    def test_a_process_holds_only_a_few_mosaics(self):
        params = {"lat": 38.0, "lon": -97.0, "span": 2}
        for name in ("radar", "rain", "vil"):
            self._hold(rw.MRMS_LAYERS[name], radar_data())
            self.assertEqual(self.client.get(f"/wx/mrms/{name}", params=params).status_code, 200)
        held = [name for name, layer in rw.MRMS_LAYERS.items() if layer.data is not None]
        self.assertEqual(held, ["rain", "vil"])
        # The piece already cut for radar is still served, with no download.
        with mock.patch.object(rw.radar_layer, "fetch", side_effect=AssertionError("no download for a cut piece")):
            self.assertEqual(self.client.get("/wx/mrms/radar", params=params).status_code, 200)

    def test_checking_on_a_let_go_frame_does_not_download_it_again(self):
        data = radar_data()
        self._hold(rw.radar_layer, data)
        rw.radar_layer.data = None
        rw.radar_layer.checked_at = time.time() - rw.RADAR_CHECK_SEC - 1
        seen = []

        def fetch(previous):
            seen.append(previous)
            return previous  # NOAA's newest is still the frame already known

        with mock.patch.object(rw.radar_layer, "fetch", side_effect=fetch):
            self.assertEqual(rw.radar_layer.meta()["version"], data["version"])
            deadline = time.time() + 2
            while rw.radar_layer.refresh_lock.locked() and time.time() < deadline:
                time.sleep(0.01)
        self.assertEqual(seen[0]["key"], data["key"])
        self.assertIsNone(rw.radar_layer.data)
        self.assertLess(time.time() - rw.radar_layer.checked_at, 5)

    def test_radar_download_path(self):
        packed = np.full((40, 60), 9990 + 200, dtype=np.uint16)
        body = gzip.compress(latlon_message(packed))
        key = f"CONUS/{rw.MRMS_RADAR_PRODUCT}/20261129/MRMS_{rw.MRMS_RADAR_PRODUCT}_20261129-230800.grib2.gz"

        def fake_get(url, headers=None):
            return f"<Key>{key}</Key>".encode() if "list-type" in url else body

        with mock.patch.object(rw, "_get", side_effect=fake_get):
            got = rw.fetch_radar()
            self.assertEqual(got["version"], "20261129-230800")
            self.assertEqual(got["valid"], datetime(2026, 11, 29, 23, 8, 0, tzinfo=timezone.utc))
            self.assertTrue((got["values"] == 42).all())
            # The same newest key means nothing is downloaded or decoded again.
            self.assertIs(rw.fetch_radar(got), got)

    def test_field_whole_grid_and_crop(self):
        values = np.arange(300 * 320, dtype=np.int64).reshape(300, 320) % 100
        decoded = rw.decode_field([lambert_message(values, bits=10, decimal=0)], 1.0)
        decoded.update({"key": "k", "valid": datetime.now(timezone.utc), "version": "202611292245"})
        self._hold(rw.FIELDS["cloud"]["layer"], decoded)
        whole = self.client.get("/wx/field/cloud")
        self.assertEqual(whole.status_code, 200)
        self.assertEqual(whole.headers["x-wx-kind"], "analysis")
        self.assertEqual((whole.headers["x-wx-nx"], whole.headers["x-wx-ny"]), ("320", "300"))
        self.assertEqual((whole.headers["x-wx-i0"], whole.headers["x-wx-j0"]), ("0", "0"))
        self.assertEqual(whole.headers["x-wx-lov"], "262.5")
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(whole.content))), values)
        # A place a little north-east of the grid's first point.
        piece = self.client.get("/wx/field/cloud", params={"lat": 22.0, "lon": -121.9, "span": 2})
        self.assertEqual(piece.status_code, 200)
        i0, j0 = int(piece.headers["x-wx-i0"]), int(piece.headers["x-wx-j0"])
        image = np.asarray(Image.open(io.BytesIO(piece.content)))
        np.testing.assert_array_equal(image, values[j0 : j0 + image.shape[0], i0 : i0 + image.shape[1]])
        self.assertLess(image.size, values.size)

    def test_field_errors(self):
        self.assertEqual(self.client.get("/wx/field/nope").status_code, 404)
        self.assertEqual(self.client.get("/wx/field/cloud", params={"lat": 30}).status_code, 422)

    def test_hrrr_falls_back_to_the_previous_cycle(self):
        u = lambert_message(np.full((3, 3), 500, dtype=np.int64), bits=11, reference=-50.0)
        now = datetime(2026, 11, 29, 23, 5, tzinfo=timezone.utc)
        index = (
            f"1:0:d=x:VUCSH:0-6000 m above ground:1 hour fcst:\n"
            f"2:{len(u)}:d=x:VVCSH:0-6000 m above ground:1 hour fcst:\n"
            f"3:{2 * len(u)}:d=x:HGT:0C isotherm:1 hour fcst:\n"
        )

        def fake_get(url, headers=None):
            if "t23z" in url:
                raise rw.RawWeatherError("NOAA answered 404")
            return index.encode() if url.endswith(".idx") else u

        with mock.patch.object(rw, "_get", side_effect=fake_get):
            got = rw.FIELDS["shear"]["layer"].fetch(None, now)
        self.assertEqual(got["version"], "2026112922")
        self.assertEqual(got["valid"], datetime(2026, 11, 29, 23, 0, tzinfo=timezone.utc))


class SharedCacheTests(unittest.TestCase):
    """Two layers on one fake Redis stand in for two server processes."""

    PARAMS = {"lat": 38.0, "lon": -97.0, "span": 2}

    def setUp(self):
        rw.reset_state()
        self.redis = FakeRedis()
        app = FastAPI()
        rw.install(app, redis_client=self.redis, has_room=lambda nbytes: True)
        self.client = TestClient(app)
        self.other = rw._Layer("radar", None, rw.RADAR_CHECK_SEC, rw.RADAR_MAX_AGE_SEC, rw.RADAR_PIECE_TTL)

    def tearDown(self):
        rw.reset_state()
        rw._redis, rw._redis_has_room = None, None

    def _window(self, meta):
        row0, row1, col0, col1, _, _ = rw.radar_window(meta["grid"], 38.0, -97.0, 2)
        return (row0, row1, col0, col1, 1), (lambda values: values[row0:row1, col0:col1])

    def test_a_second_process_serves_a_piece_without_downloading(self):
        data = radar_data()
        with mock.patch.object(rw.radar_layer, "fetch", return_value=data) as fetch:
            first = self.client.get("/wx/radar", params=self.PARAMS)
        self.assertEqual((first.status_code, fetch.call_count), (200, 1))
        self.other.fetch = mock.Mock(side_effect=AssertionError("the second process must not ask NOAA"))
        meta = self.other.meta()
        self.assertEqual(meta["version"], data["version"])
        self.assertEqual(meta["valid"], data["valid"].replace(microsecond=0))
        window, cut = self._window(meta)
        self.assertEqual(self.other.piece(meta, window, cut), first.content)
        self.assertIsNone(self.other.data)

    def test_a_piece_nobody_cut_makes_the_second_process_download(self):
        data = radar_data()
        with mock.patch.object(rw.radar_layer, "fetch", return_value=data):
            self.client.get("/wx/radar", params=self.PARAMS)
        self.other.fetch = mock.Mock(return_value=data)
        meta = self.other.meta()
        body = self.other.piece(meta, (0, 50, 0, 50, 1), lambda values: values[0:50, 0:50])
        self.assertEqual(np.asarray(Image.open(io.BytesIO(body))).shape, (50, 50))
        self.assertEqual(self.other.fetch.call_count, 1)

    def test_only_the_lock_holder_checks_noaa(self):
        data = radar_data()
        with mock.patch.object(rw.radar_layer, "fetch", return_value=data):
            self.client.get("/wx/radar", params=self.PARAMS)
        # Both processes now find the layer due for a check; the lock is already held.
        stale = time.time() - rw.RADAR_CHECK_SEC - 1
        doc = __import__("json").loads(self.redis.store["rawwx_v1_meta_radar"])
        doc["checked"] = stale
        self.redis.store["rawwx_v1_meta_radar"] = __import__("json").dumps(doc)
        self.other.fetch = mock.Mock(side_effect=AssertionError("not the lock holder"))
        self.assertEqual(self.other.meta()["version"], data["version"])
        self.other.fetch.assert_not_called()

    def test_no_room_keeps_pieces_out_of_redis(self):
        rw._redis_has_room = lambda nbytes: False
        with mock.patch.object(rw.radar_layer, "fetch", return_value=radar_data()):
            self.assertEqual(self.client.get("/wx/radar", params=self.PARAMS).status_code, 200)
        self.assertFalse([key for key in self.redis.store if "_png_" in key])

    def test_redis_down_falls_back_to_this_process(self):
        self.redis.broken = True
        with mock.patch.object(rw.radar_layer, "fetch", return_value=radar_data()) as fetch:
            for _ in range(2):
                self.assertEqual(self.client.get("/wx/radar", params=self.PARAMS).status_code, 200)
        self.assertEqual(fetch.call_count, 1)

    def test_a_newer_frame_than_described_is_served_as_itself(self):
        old = radar_data()
        new = radar_data(key="CONUS/x/MRMS_x_20261129-231000.grib2.gz")
        with mock.patch.object(rw.radar_layer, "fetch", return_value=old):
            self.client.get("/wx/radar", params=self.PARAMS)
        # Another process asked for an uncut piece of the old frame, and NOAA has moved on.
        rw.radar_layer.data = None
        rw.radar_layer.png_cache = {}
        with mock.patch.object(rw.radar_layer, "fetch", return_value=new):
            response = self.client.get("/wx/radar", params={"lat": 37.0, "lon": -96.0, "span": 2})
        self.assertEqual(response.status_code, 200)
        self.assertIn("20261129-231000", response.headers["etag"])


if __name__ == "__main__":
    unittest.main()
