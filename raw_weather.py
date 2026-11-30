"""Compact numerical weather grids for the app's raw overlays.

NOAA publishes each field for the whole country: the MRMS radar mosaic is about
2 MB per frame, the two HRRR shear components about 5 MB together, and an RTMA
analysis field about 6 MB. The app can
read those directly, and still does when this API is unreachable, but a phone only
ever looks at one region. These routes fetch the NOAA file once per server process,
keep it as one byte per grid point, and hand out a cropped or repacked 8-bit PNG.

The payload is still numbers, not a picture: each grey level is a physical value
(the ``X-Wx-Encoding`` header says how to read it), so the app keeps doing its own
colouring. Frames are fetched on demand, so an idle dyno fetches nothing from NOAA.
A frame's values stay in the memory of the process that downloaded it; the encoded
pieces are shared through Redis, so most processes never download a frame at all.
"""

import base64
import gzip
import io
import json
import math
import re
import struct
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from PIL import Image

MRMS_BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com"
MRMS_RADAR_PRODUCT = "MergedBaseReflectivityQC_00.50"
HRRR_BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
RTMA_BUCKET = "https://noaa-rtma-pds.s3.amazonaws.com"

# How often one process asks NOAA whether a newer file exists.
RADAR_CHECK_SEC = 45
HRRR_CHECK_SEC = 300
RTMA_CHECK_SEC = 120
# A grid older than this is not served; the app then reads NOAA itself.
RADAR_MAX_AGE_SEC = 20 * 60
HRRR_MAX_AGE_SEC = 4 * 3600
RTMA_MAX_AGE_SEC = 90 * 60
# How long an encoded piece stays in Redis: a little past the life of its frame.
RADAR_PIECE_TTL = 4 * 60
FIELD_PIECE_TTL = 20 * 60
FETCH_TIMEOUT = (5, 30)

RADAR_ENCODING = "u8; 0=no coverage; 1=no echo (below 0 dBZ); dBZ=(v-2)/2"

# The MRMS products served, all on the radar's grid. A byte is 0 where NOAA has no
# coverage, 1 where there is nothing to draw, and from 2 up a value in steps of
# 1/`per_unit`. `nothing_below` is the smallest value worth drawing, and a value
# at or above it is never rounded down to "nothing".
MRMS_PRODUCTS = {
    "radar": {
        "product": MRMS_RADAR_PRODUCT,
        "per_unit": 2,
        "nothing_below": 0.0,
        "missing_at_or_below": -500.0,
        "encoding": RADAR_ENCODING,
    },
    "rain": {
        "product": "PrecipRate_00.00",
        "per_unit": 2,
        "nothing_below": 0.2,
        "missing_at_or_below": -2.0,
        "encoding": "u8; 0=no coverage; 1=none (below 0.2 mm/h); mm/h=(v-2)/2",
    },
    "echotop18": {
        "product": "EchoTop_18_00.50",
        "per_unit": 12,
        "nothing_below": 0.01,
        "missing_at_or_below": -2.0,
        "encoding": "u8; 0=no coverage; 1=none; km=(v-2)/12",
    },
    "echotop50": {
        "product": "EchoTop_50_00.50",
        "per_unit": 12,
        "nothing_below": 0.01,
        "missing_at_or_below": -2.0,
        "encoding": "u8; 0=no coverage; 1=none; km=(v-2)/12",
    },
    "vil": {
        "product": "VIL_00.50",
        "per_unit": 3,
        "nothing_below": 0.5,
        "missing_at_or_below": -2.0,
        "encoding": "u8; 0=no coverage; 1=none (below 0.5 kg/m2); kg/m2=(v-2)/3",
    },
}
# Each held mosaic is 24.5 MB, so a process keeps the values of only this many
# products at once. Pieces already cut stay cached either way.
MRMS_HELD_MAX = 2
RADAR_MIN_SPAN = 2
RADAR_MAX_SPAN = 20
MS_TO_KT = 1.943844

_session = requests.Session()


class RawWeatherError(Exception):
    """A NOAA file was missing or not in the form this module reads."""


# --------------------------------------------------------------------- GRIB2


def _signed16(raw: bytes) -> int:
    value = struct.unpack(">H", raw)[0]
    return -(value & 0x7FFF) if value & 0x8000 else value


def _signed32(raw: bytes) -> int:
    value = struct.unpack(">I", raw)[0]
    return -(value & 0x7FFFFFFF) if value & 0x80000000 else value


def split_messages(raw: bytes):
    """The GRIB2 messages in a buffer, in order."""
    pos = 0
    out = []
    while pos + 16 <= len(raw):
        if raw[pos : pos + 4] != b"GRIB":
            raise RawWeatherError("not a GRIB message")
        if raw[pos + 7] != 2:
            raise RawWeatherError("not GRIB edition 2")
        length = struct.unpack(">Q", raw[pos + 8 : pos + 16])[0]
        if length < 20 or pos + length > len(raw):
            raise RawWeatherError("truncated GRIB message")
        out.append(raw[pos : pos + length])
        pos += length
    if not out:
        raise RawWeatherError("no GRIB message")
    return out


def sections(message: bytes) -> dict:
    """Section number to bytes for a message that holds one field."""
    pos = 16
    out = {}
    while message[pos : pos + 4] != b"7777":
        if pos + 5 > len(message):
            raise RawWeatherError("GRIB message has no end marker")
        length, number = struct.unpack(">IB", message[pos : pos + 5])
        if length < 5:
            raise RawWeatherError("bad GRIB section length")
        out[number] = message[pos : pos + length]
        pos += length
    for needed in (3, 5, 7):
        if needed not in out:
            raise RawWeatherError(f"GRIB message has no section {needed}")
    return out


def packing(sec5: bytes) -> dict:
    """Reference value and scale factors, shared by templates 5.0 and 5.41."""
    return {
        "points": struct.unpack(">I", sec5[5:9])[0],
        "template": struct.unpack(">H", sec5[9:11])[0],
        "reference": struct.unpack(">f", sec5[11:15])[0],
        "binary_scale": _signed16(sec5[15:17]),
        "decimal_scale": _signed16(sec5[17:19]),
        "bits": sec5[19],
    }


def latlon_grid(sec3: bytes) -> dict:
    """Template 3.0, a regular latitude and longitude grid."""
    template = struct.unpack(">H", sec3[12:14])[0]
    if template != 0:
        raise RawWeatherError(f"grid template {template} is not lat/lon")
    nx, ny = struct.unpack(">II", sec3[30:38])
    lat1 = _signed32(sec3[46:50]) / 1e6
    lon1 = _signed32(sec3[50:54]) / 1e6
    dx = struct.unpack(">I", sec3[63:67])[0] / 1e6
    dy = struct.unpack(">I", sec3[67:71])[0] / 1e6
    scan = sec3[71]
    if scan & 0xC0:
        # MRMS scans west to east and north to south. Anything else would be drawn
        # mirrored, so refuse it instead.
        raise RawWeatherError(f"unsupported scanning mode {scan}")
    if lon1 > 180:
        lon1 -= 360
    return {"nx": nx, "ny": ny, "lat1": lat1, "lon1": lon1, "dx": dx, "dy": dy}


def lambert_grid(sec3: bytes) -> dict:
    """Template 3.30, Lambert conformal, as HRRR uses."""
    template = struct.unpack(">H", sec3[12:14])[0]
    if template != 30:
        raise RawWeatherError(f"grid template {template} is not Lambert conformal")
    nx, ny = struct.unpack(">II", sec3[30:38])
    return {
        "nx": nx,
        "ny": ny,
        "lat1": _signed32(sec3[38:42]) / 1e6,
        "lon1": struct.unpack(">I", sec3[42:46])[0] / 1e6,
        "lad": _signed32(sec3[47:51]) / 1e6,
        "lov": struct.unpack(">I", sec3[51:55])[0] / 1e6,
        "dx": struct.unpack(">I", sec3[55:59])[0] / 1e3,
        "dy": struct.unpack(">I", sec3[59:63])[0] / 1e3,
        "scan": sec3[64],
        "latin1": _signed32(sec3[65:69]) / 1e6,
        "latin2": _signed32(sec3[69:73]) / 1e6,
    }


def unpack_simple(sec5: bytes, sec7: bytes) -> np.ndarray:
    """Template 5.0: fixed-width big-endian integers, no compression."""
    pack = packing(sec5)
    if pack["template"] != 0:
        raise RawWeatherError(f"packing template {pack['template']} is not simple packing")
    points, bits = pack["points"], pack["bits"]
    scale = 2.0 ** pack["binary_scale"] / 10.0 ** pack["decimal_scale"]
    offset = pack["reference"] / 10.0 ** pack["decimal_scale"]
    if bits == 0:
        return np.full(points, offset, dtype=np.float32)
    if bits > 32:
        raise RawWeatherError(f"{bits}-bit simple packing is not supported")
    data = np.frombuffer(sec7, dtype=np.uint8, offset=5)
    if data.size * 8 < points * bits:
        raise RawWeatherError("simple packing data is short")
    weights = 1 << np.arange(bits - 1, -1, -1, dtype=np.int64)
    out = np.empty(points, dtype=np.float32)
    # In pieces, so a 3.7 million point field never needs a 60 MB bit array. Each
    # piece starts on a byte boundary: `chunk` points are a whole number of bytes.
    chunk = 8 * 32768
    for start in range(0, points, chunk):
        count = min(chunk, points - start)
        piece = np.unpackbits(data[start * bits // 8 :], count=count * bits).reshape(count, bits)
        out[start : start + count] = offset + piece.dot(weights) * scale
    return out


def mrms_lookup(pack: dict, spec: dict) -> np.ndarray:
    """Packed value to the byte the app receives, for one MRMS product.

    Going through a 65,536 entry table keeps the 24.5 million point mosaic in
    integers, so no float copy of the grid is ever made.
    """
    packed = np.arange(65536, dtype=np.float64)
    value = (pack["reference"] + packed * 2.0 ** pack["binary_scale"]) / 10.0 ** pack["decimal_scale"]
    steps = np.round(value * spec["per_unit"])
    if spec["nothing_below"] > 0:
        steps = np.maximum(steps, 1)
    out = np.clip(steps + 2, 2, 255)
    out[value < spec["nothing_below"]] = 1
    out[value <= spec["missing_at_or_below"]] = 0
    return out.astype(np.uint8)


def radar_lookup(pack: dict) -> np.ndarray:
    return mrms_lookup(pack, MRMS_PRODUCTS["radar"])


def decode_radar(raw: bytes, spec: dict = None) -> dict:
    """An MRMS message (PNG packing, 8 or 16 bits) as a one byte per point grid."""
    spec = spec or MRMS_PRODUCTS["radar"]
    sec = sections(split_messages(raw)[0])
    pack = packing(sec[5])
    if pack["template"] != 41:
        raise RawWeatherError(f"packing template {pack['template']} is not PNG packing")
    if pack["bits"] not in (8, 16):
        raise RawWeatherError(f"{pack['bits']}-bit MRMS packing is not supported")
    grid = latlon_grid(sec[3])
    try:
        image = Image.open(io.BytesIO(sec[7][5:]))
        image.load()
    except Exception as e:
        raise RawWeatherError(f"radar PNG did not decode: {e}") from e
    if image.size != (grid["nx"], grid["ny"]):
        raise RawWeatherError("radar PNG size does not match its grid")
    if image.mode not in ("L", "I;16", "I;16B", "I"):
        raise RawWeatherError(f"unexpected MRMS PNG mode {image.mode}")
    lookup = mrms_lookup(pack, spec)
    values = np.empty((grid["ny"], grid["nx"]), dtype=np.uint8)
    # In bands of rows, so the 16-bit mosaic is never copied whole.
    band = 250
    for top in range(0, grid["ny"], band):
        bottom = min(top + band, grid["ny"])
        rows = np.asarray(image.crop((0, top, grid["nx"], bottom)), dtype=np.uint16)
        values[top:bottom] = lookup[rows]
    image.close()
    return {"grid": grid, "values": values}


def decode_field(messages, scale: float = 1.0) -> dict:
    """One or two simple-packed messages on a Lambert grid as whole numbers, 0 to 255.

    Two messages are the east and north parts of a wind, and become its speed.
    """
    if len(messages) not in (1, 2):
        raise RawWeatherError(f"expected 1 or 2 messages, got {len(messages)}")
    grid = None
    parts = []
    for raw in messages:
        sec = sections(split_messages(raw)[0])
        this_grid = lambert_grid(sec[3])
        if grid is not None and this_grid != grid:
            raise RawWeatherError("wind components are on different grids")
        grid = this_grid
        if grid["scan"] != 64:
            raise RawWeatherError(f"unsupported scanning mode {grid['scan']}")
        field = unpack_simple(sec[5], sec[7])
        if field.size != grid["nx"] * grid["ny"]:
            raise RawWeatherError("field size does not match its grid")
        parts.append(field)
    field = parts[0] if len(parts) == 1 else np.hypot(parts[0], parts[1])
    values = np.clip(np.round(field * scale), 0, 255).astype(np.uint8).reshape(grid["ny"], grid["nx"])
    return {"grid": grid, "values": values}


EARTH_RADIUS_M = 6371229.0


def lambert_xy(grid: dict, lat: float, lon: float):
    """Metres east and north of the projection origin, on NOAA's spherical earth."""
    phi1, phi2 = math.radians(grid["latin1"]), math.radians(grid["latin2"])
    if abs(phi1 - phi2) < 1e-9:
        n = math.sin(phi1)
    else:
        n = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(math.pi / 4 + phi2 / 2) / math.tan(math.pi / 4 + phi1 / 2)
        )
    f = math.cos(phi1) * math.tan(math.pi / 4 + phi1 / 2) ** n / n
    rho = EARTH_RADIUS_M * f / math.tan(math.pi / 4 + math.radians(lat) / 2) ** n
    turn = (lon - grid["lov"] + 180) % 360 - 180
    theta = n * math.radians(turn)
    return rho * math.sin(theta), -rho * math.cos(theta)


def lambert_cell(grid: dict, lat: float, lon: float):
    """Fractional column and row of a place. Row 0 is the grid's southern edge."""
    x0, y0 = lambert_xy(grid, grid["lat1"], grid["lon1"])
    x, y = lambert_xy(grid, lat, lon)
    return (x - x0) / grid["dx"], (y - y0) / grid["dy"]


def png_bytes(values: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(values, mode="L").save(out, "PNG", optimize=True)
    return out.getvalue()


# --------------------------------------------------------------- NOAA access


def _get(url: str, headers=None) -> bytes:
    response = _session.get(url, headers=headers, timeout=FETCH_TIMEOUT)
    if response.status_code not in (200, 206):
        raise RawWeatherError(f"NOAA answered {response.status_code} for {url}")
    return response.content


_RADAR_KEY_TIME = re.compile(r"_(\d{8})-(\d{6})\.grib2\.gz$")


def radar_key_time(key: str) -> datetime:
    match = _RADAR_KEY_TIME.search(key)
    if not match:
        raise RawWeatherError(f"unexpected radar key {key}")
    return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def latest_mrms_key(product: str, now: datetime = None, after: str = None) -> str:
    """The newest file's key. Listing from the last known key keeps it to one small page."""
    now = now or datetime.now(timezone.utc)
    for day in (now, now - timedelta(days=1)):
        prefix = f"CONUS/{product}/{day:%Y%m%d}/"
        start = after if after and after.startswith(prefix) else (
            f"{prefix}MRMS_{product}_{day:%Y%m%d}-{max(day.hour - 1, 0):02d}" if day is now else prefix
        )
        listing = _get(
            f"{MRMS_BUCKET}/?list-type=2&prefix={prefix}&start-after={start}"
        ).decode("utf-8", "replace")
        keys = re.findall(r"<Key>([^<]+\.grib2\.gz)</Key>", listing)
        if keys:
            return keys[-1]
        if after and after.startswith(prefix):
            return after
    raise RawWeatherError(f"no {product} file listed")


def latest_radar_key(now: datetime = None, after: str = None) -> str:
    return latest_mrms_key(MRMS_RADAR_PRODUCT, now, after)


def mrms_fetcher(spec: dict):
    def fetch(previous: dict = None) -> dict:
        key = latest_mrms_key(spec["product"], after=(previous or {}).get("key"))
        if previous and previous.get("key") == key:
            return previous
        decoded = decode_radar(gzip.decompress(_get(f"{MRMS_BUCKET}/{key}")), spec)
        decoded.update({"key": key, "valid": radar_key_time(key), "version": key.rsplit("_", 1)[-1].split(".")[0]})
        return decoded

    return fetch


def fetch_radar(previous: dict = None) -> dict:
    return mrms_fetcher(MRMS_PRODUCTS["radar"])(previous)


def index_ranges(index_text: str, wanted) -> list:
    """Byte ranges of the fields named by (variable, start of level) pairs, in order.

    The index lists where each field starts; a field ends where the next begins,
    and the last one runs to the end of the file (an open range).
    """
    lines = [line.split(":") for line in index_text.splitlines() if line.strip()]
    out = []
    for variable, level in wanted:
        for i, parts in enumerate(lines):
            if len(parts) > 4 and parts[3] == variable and parts[4].startswith(level):
                end = str(int(lines[i + 1][1]) - 1) if i + 1 < len(lines) else ""
                out.append(f"bytes={int(parts[1])}-{end}")
                break
        else:
            raise RawWeatherError(f"{variable} {level} is not in the index")
    return out


def _fetch_fields(url: str, wanted, scale: float) -> dict:
    ranges = index_ranges(_get(f"{url}.idx").decode("utf-8", "replace"), wanted)
    return decode_field([_get(url, {"Range": byte_range}) for byte_range in ranges], scale)


def hrrr_fetcher(wanted, scale: float):
    """The newest HRRR cycle whose 1 hour forecast is up, read by byte range."""

    def fetch(previous: dict = None, now: datetime = None) -> dict:
        now = now or datetime.now(timezone.utc)
        last_error = None
        for back in range(0, 4):
            cycle = (now - timedelta(hours=back)).replace(minute=0, second=0, microsecond=0)
            key = f"hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf01.grib2"
            if previous and previous.get("key") == key:
                return previous
            try:
                decoded = _fetch_fields(f"{HRRR_BUCKET}/{key}", wanted, scale)
            except RawWeatherError as e:
                # The newest cycle is often not uploaded yet, or only partly.
                last_error = e
                continue
            decoded.update({"key": key, "valid": cycle + timedelta(hours=1), "version": f"{cycle:%Y%m%d%H}"})
            return decoded
        raise RawWeatherError(f"no usable HRRR cycle: {last_error}")

    return fetch


_RTMA_KEY_TIME = re.compile(r"rtma2p5_ru\.(\d{8})/rtma2p5_ru\.t(\d{4})z\.")


def latest_rtma_key(now: datetime = None) -> str:
    """The newest Rapid Update analysis whose index is up."""
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(minutes=75)
    for day in (now, now - timedelta(days=1)):
        prefix = f"rtma2p5_ru.{day:%Y%m%d}/"
        start = f"{prefix}rtma2p5_ru.t{since:%H%M}" if since.date() == day.date() else prefix
        if day is not now:
            start = f"{prefix}rtma2p5_ru.t22"
        listing = _get(f"{RTMA_BUCKET}/?list-type=2&prefix={prefix}&start-after={start}").decode("utf-8", "replace")
        keys = re.findall(r"<Key>([^<]+2dvaranl_ndfd\.grb2)\.idx</Key>", listing)
        if keys:
            return keys[-1]
    raise RawWeatherError("no RTMA analysis listed")


def rtma_fetcher(wanted, scale: float):
    def fetch(previous: dict = None, now: datetime = None) -> dict:
        key = latest_rtma_key(now)
        if previous and previous.get("key") == key:
            return previous
        match = _RTMA_KEY_TIME.search(key)
        if not match:
            raise RawWeatherError(f"unexpected RTMA key {key}")
        valid = datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        decoded = _fetch_fields(f"{RTMA_BUCKET}/{key}", wanted, scale)
        decoded.update({"key": key, "valid": valid, "version": f"{valid:%Y%m%d%H%M}"})
        return decoded

    return fetch


# ------------------------------------------------------------------- caching


# Set by install(): the API's Redis client and its "is there room" check. Both are
# optional; without them each process keeps to its own memory.
_redis = None
_redis_has_room = None
REDIS_PREFIX = "rawwx_v1"
# Only one process at a time asks NOAA about a layer; the lock frees itself.
REDIS_LOCK_SEC = 45
# A piece larger than this stays out of Redis.
REDIS_PIECE_MAX_BYTES = 600_000
FIRST_LOAD_WAIT_SEC = 8
# How long a request waits for a refresh it started before answering with the old frame.
REFRESH_WAIT_SEC = 1.5


def _redis_get(key):
    if _redis is None:
        return None
    try:
        return _redis.get(key)
    except Exception:
        return None


def _redis_set(key, value, ttl, only_if_absent=False) -> bool:
    if _redis is None:
        return False
    try:
        return bool(_redis.set(key, value, ex=int(ttl), nx=only_if_absent))
    except Exception:
        return False


def _take_lock(key) -> bool:
    """True when this process should do the check: it got the lock, or Redis can't say."""
    if _redis is None:
        return True
    try:
        return bool(_redis.set(key, "1", ex=REDIS_LOCK_SEC, nx=True))
    except Exception:
        return True


def _meta_of(data: dict) -> dict:
    return {k: data[k] for k in ("key", "version", "valid", "grid")}


class _Layer:
    """One dataset: what the newest frame is, its values, and the pieces cut from it.

    Nothing runs on a timer. A request that finds the layer due for a check starts
    one, waits a moment for it, and is otherwise answered from what is already held.

    With Redis, processes share two things: the description of the newest frame,
    and the encoded pieces. So one process asks NOAA per check, and a process can
    serve a piece another one cut without downloading the frame itself. A process
    downloads a frame only when asked for a piece nobody has cut yet.
    """

    def __init__(self, name, fetch, check_sec, max_age_sec, piece_ttl):
        self.name = name
        self.fetch = fetch
        self.check_sec = check_sec
        self.max_age_sec = max_age_sec
        self.piece_ttl = piece_ttl
        self.lock = threading.Lock()
        self.refresh_lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.data = None  # the frame this process holds, values included
            self.known = None  # the newest frame's description, from here or Redis
            self.checked_at = 0.0  # time.time() of the check that produced `known`
            self.png_cache = {}

    # ---- the newest frame's description

    def _meta_key(self):
        return f"{REDIS_PREFIX}_meta_{self.name}"

    def _read_shared(self):
        raw = _redis_get(self._meta_key())
        if not raw:
            return
        try:
            doc = json.loads(raw)
            meta = {
                "key": doc["key"],
                "version": doc["version"],
                "valid": datetime.strptime(doc["valid"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
                "grid": doc["grid"],
            }
            checked = float(doc["checked"])
        except Exception:
            return
        with self.lock:
            if checked > self.checked_at:
                self.known, self.checked_at = meta, checked

    def _write_shared(self, meta, checked):
        doc = {"key": meta["key"], "version": meta["version"], "valid": _iso(meta["valid"]), "grid": meta["grid"], "checked": checked}
        _redis_set(self._meta_key(), json.dumps(doc), self.max_age_sec)

    def _refresh(self, need_values: bool = False) -> bool:
        """Ask NOAA for the newest frame and hold it. False when that failed.

        With `need_values` the frame is downloaded even if it is the one already
        known, because a piece has to be cut from it.
        """
        with self.refresh_lock:
            # A process that let a frame's values go still knows which frame it was,
            # so an unchanged frame is not downloaded again just to check on it.
            previous = self.data
            if previous is None and self.known is not None and not need_values:
                previous = dict(self.known, values=None)
            try:
                fresh = self.fetch(previous)
            except Exception as e:
                print(f"raw weather: {self.name} refresh failed: {e}")
                with self.lock:
                    # A short pause before this process asks again.
                    self.checked_at = max(self.checked_at, time.time() - self.check_sec + min(self.check_sec, 15))
                return False
            now = time.time()
            if fresh.get("values") is None:
                with self.lock:
                    self.checked_at = now
                self._write_shared(_meta_of(fresh), now)
                return True
            with self.lock:
                if self.known is None or fresh["version"] != self.known["version"]:
                    self.png_cache = {}
                self.data = fresh
                self.known, self.checked_at = _meta_of(fresh), now
            self._write_shared(_meta_of(fresh), now)
            return True

    def _due(self) -> bool:
        return time.time() - self.checked_at >= self.check_sec

    def meta(self) -> dict:
        if self._due():
            self._read_shared()
        if self._due():
            lock_key = f"{REDIS_PREFIX}_lock_{self.name}"
            mine = _take_lock(lock_key)
            if mine and self.known is not None:
                if not self.refresh_lock.locked():
                    worker = threading.Thread(target=self._refresh, daemon=True, name=f"rawwx-{self.name}")
                    worker.start()
                    # A short wait, so a lone viewer who asks once per refresh gets the
                    # new frame and not the one before it. Past this the old frame is
                    # sent with X-Wx-Refreshing, and the app asks again shortly.
                    worker.join(REFRESH_WAIT_SEC)
            elif mine:
                self._refresh()
            elif self.known is None:
                # Another process is loading the first frame; wait for its word.
                deadline = time.time() + FIRST_LOAD_WAIT_SEC
                while self.known is None and time.time() < deadline:
                    time.sleep(0.2)
                    self._read_shared()
                if self.known is None:
                    self._refresh()
        meta = self.known
        if meta is None:
            raise HTTPException(status_code=503, detail=f"{self.name} is unavailable from NOAA")
        if (datetime.now(timezone.utc) - meta["valid"]).total_seconds() > self.max_age_sec:
            raise HTTPException(status_code=503, detail=f"{self.name} is stale")
        return meta

    # ---- pieces

    def piece(self, meta: dict, window, cut):
        """The PNG for one window of the frame `meta` describes.

        `cut` takes the frame's values and returns the array to encode. None when
        this process could only get a different frame; the caller then asks again
        with `held()`.
        """
        cache_key = (meta["version"], window)
        with self.lock:
            body = self.png_cache.get(cache_key)
        if body is not None:
            return body
        redis_key = f"{REDIS_PREFIX}_png_{self.name}_{meta['version']}_" + "_".join(str(part) for part in window)
        shared = _redis_get(redis_key)
        if shared:
            try:
                body = base64.b64decode(shared)
            except Exception:
                body = None
        if body is None:
            data = self.data
            if data is None or data["version"] != meta["version"]:
                self._refresh(need_values=True)
                data = self.data
            if data is None or data["version"] != meta["version"]:
                return None
            body = png_bytes(np.ascontiguousarray(cut(data["values"])))
            if len(body) <= REDIS_PIECE_MAX_BYTES and (_redis_has_room is None or _redis_has_room(len(body) * 4 // 3)):
                _redis_set(redis_key, base64.b64encode(body).decode("ascii"), self.piece_ttl)
        with self.lock:
            if len(self.png_cache) >= 64:
                self.png_cache.pop(next(iter(self.png_cache)))
            self.png_cache[cache_key] = body
        return body

    def held(self):
        data = self.data
        return _meta_of(data) if data is not None else None


MRMS_LAYERS = {
    name: _Layer(name, fetch_radar if name == "radar" else mrms_fetcher(spec), RADAR_CHECK_SEC, RADAR_MAX_AGE_SEC, RADAR_PIECE_TTL)
    for name, spec in MRMS_PRODUCTS.items()
}
radar_layer = MRMS_LAYERS["radar"]
_mrms_used = []  # names of the layers holding values, least recently used first
_mrms_used_lock = threading.Lock()


def _note_mrms_use(name: str):
    """Keep the values of the few products asked for most recently."""
    with _mrms_used_lock:
        if name in _mrms_used:
            _mrms_used.remove(name)
        _mrms_used.append(name)
        held = [n for n in _mrms_used if MRMS_LAYERS[n].data is not None]
        for old in held[: max(len(held) - MRMS_HELD_MAX, 0)]:
            MRMS_LAYERS[old].data = None
            _mrms_used.remove(old)

# The fields served on their model's own Lambert grid. Each is one byte per point.
FIELDS = {
    "shear": {
        "layer": _Layer(
            "shear",
            hrrr_fetcher([("VUCSH", "0-6000 m"), ("VVCSH", "0-6000 m")], MS_TO_KT),
            HRRR_CHECK_SEC,
            HRRR_MAX_AGE_SEC,
            FIELD_PIECE_TTL,
        ),
        "source": "NOAA HRRR 1 h forecast, 0-6 km wind shear",
        "kind": "forecast",
        "encoding": "u8; kt=v",
    },
    "gust": {
        "layer": _Layer("gust", rtma_fetcher([("GUST", "10 m above ground")], MS_TO_KT), RTMA_CHECK_SEC, RTMA_MAX_AGE_SEC, FIELD_PIECE_TTL),
        "source": "NOAA RTMA Rapid Update analysis, 10 m wind gust",
        "kind": "analysis",
        "encoding": "u8; kt=v",
    },
    "cloud": {
        "layer": _Layer("cloud", rtma_fetcher([("TCDC", "entire atmosphere")], 1.0), RTMA_CHECK_SEC, RTMA_MAX_AGE_SEC, FIELD_PIECE_TTL),
        "source": "NOAA RTMA Rapid Update analysis, total cloud cover",
        "kind": "analysis",
        "encoding": "u8; percent=v",
    },
}
FIELD_MIN_SPAN = 2
FIELD_MAX_SPAN = 30
# Crops start on a multiple of this many cells, so nearby viewers share one PNG.
FIELD_SNAP_CELLS = 20
METRES_PER_DEGREE = 111195.0


def reset_state():
    for layer in MRMS_LAYERS.values():
        layer.reset()
    del _mrms_used[:]
    for field in FIELDS.values():
        field["layer"].reset()


# -------------------------------------------------------------------- routes


def radar_window(grid: dict, lat: float, lon: float, span: int):
    """A whole-degree box around a point, as (row0, row1, col0, col1, north, west).

    Snapping to whole degrees means nearby viewers ask for the same box, so one
    encoded PNG serves all of them. Returns None when the box misses the mosaic.
    """
    north_edge = grid["lat1"] + grid["dy"] / 2
    west_edge = grid["lon1"] - grid["dx"] / 2
    south_edge = north_edge - grid["ny"] * grid["dy"]
    east_edge = west_edge + grid["nx"] * grid["dx"]
    north = min(math.floor(lat + span / 2 + 0.5), round(north_edge))
    west = max(math.floor(lon - span / 2 + 0.5), round(west_edge))
    south = max(north - span, round(south_edge))
    east = min(west + span, round(east_edge))
    if lat + span / 2 < south_edge or lat - span / 2 > north_edge:
        return None
    if lon + span / 2 < west_edge or lon - span / 2 > east_edge:
        return None
    if south >= north or west >= east:
        return None
    row0 = int(round((north_edge - north) / grid["dy"]))
    row1 = int(round((north_edge - south) / grid["dy"]))
    col0 = int(round((west - west_edge) / grid["dx"]))
    col1 = int(round((east - west_edge) / grid["dx"]))
    return row0, row1, col0, col1, north, west


def field_window(grid: dict, lat: float, lon: float, span: int):
    """Columns and rows (i0, i1, j0, j1) within about span degrees of a place.

    None when the place's box misses the grid.
    """
    column, row = lambert_cell(grid, lat, lon)
    half_i = span / 2 * METRES_PER_DEGREE / grid["dx"]
    half_j = span / 2 * METRES_PER_DEGREE / grid["dy"]
    snap = FIELD_SNAP_CELLS
    i0 = max(int(math.floor((column - half_i) / snap)) * snap, 0)
    i1 = min(int(math.ceil((column + half_i) / snap)) * snap, grid["nx"])
    j0 = max(int(math.floor((row - half_j) / snap)) * snap, 0)
    j1 = min(int(math.ceil((row + half_j) / snap)) * snap, grid["ny"])
    if i0 >= i1 or j0 >= j1:
        return None
    return i0, i1, j0, j1


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _etag(*parts) -> str:
    return 'W/"' + "-".join(str(p) for p in parts).replace('"', "") + '"'


def _not_modified(request: Request, etag: str) -> bool:
    sent = request.headers.get("if-none-match") or ""
    return any(candidate.strip() == etag for candidate in sent.split(","))


def _respond(layer: _Layer, request: Request, plan):
    """Answer from a layer. `plan(meta)` gives (window, etag, headers, cut) or raises."""
    meta = layer.meta()
    for _ in range(2):
        window, etag, headers, cut = plan(meta)
        headers = {"ETag": etag, "X-Wx-Valid": _iso(meta["valid"]), **headers}
        if layer.refresh_lock.locked():
            # A newer frame may be seconds away: worth one more ask with If-None-Match.
            headers["X-Wx-Refreshing"] = "1"
        if _not_modified(request, etag):
            return Response(status_code=304, headers=headers)
        body = layer.piece(meta, window, cut)
        if body is not None:
            return Response(content=body, media_type="image/png", headers=headers)
        # This process could only load a different frame than the one described.
        meta = layer.held()
        if meta is None:
            break
    raise HTTPException(status_code=503, detail=f"{layer.name} is unavailable from NOAA")


def install(fastapi_app: FastAPI, redis_client=None, has_room=None) -> None:
    """Add the routes. With a Redis client, processes share frames' pieces."""
    global _redis, _redis_has_room
    _redis, _redis_has_room = redis_client, has_room

    def mrms_piece(name: str, request: Request, lat: float, lon: float, span: int, step: int):
        spec = MRMS_PRODUCTS.get(name)
        if spec is None:
            raise HTTPException(status_code=404, detail="unknown product")

        def plan(meta):
            grid = meta["grid"]
            window = radar_window(grid, lat, lon, span)
            if window is None:
                raise HTTPException(status_code=404, detail="outside radar coverage")
            row0, row1, col0, col1, north, west = window
            headers = {
                "Cache-Control": "public, max-age=30",
                "X-Wx-Source": f"NOAA MRMS {spec['product']}",
                "X-Wx-North": f"{north:g}",
                "X-Wx-West": f"{west:g}",
                "X-Wx-Dlat": f"{grid['dy'] * step:g}",
                "X-Wx-Dlon": f"{grid['dx'] * step:g}",
                "X-Wx-Encoding": spec["encoding"],
            }
            pieces = (row0, row1, col0, col1, step)
            return pieces, _etag(name, meta["version"], *pieces), headers, (
                lambda values: values[row0:row1:step, col0:col1:step]
            )

        try:
            return _respond(MRMS_LAYERS[name], request, plan)
        finally:
            _note_mrms_use(name)

    @fastapi_app.get("/wx/radar", tags=["Raw weather"])
    def raw_radar(
        request: Request,
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
        span: int = Query(10, ge=RADAR_MIN_SPAN, le=RADAR_MAX_SPAN),
        step: int = Query(1, ge=1, le=4),
    ):
        """Radar reflectivity around a point as an 8-bit PNG of values.

        `span` is the box size in degrees and `step` keeps every nth grid point.
        A point outside the mosaic gets 404, and the app reads NOAA's own tiles.
        """
        return mrms_piece("radar", request, lat, lon, span, step)

    @fastapi_app.get("/wx/mrms/{name}", tags=["Raw weather"])
    def raw_mrms(
        name: str,
        request: Request,
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
        span: int = Query(10, ge=RADAR_MIN_SPAN, le=RADAR_MAX_SPAN),
        step: int = Query(1, ge=1, le=4),
    ):
        """An MRMS product (radar, rain, echotop18, echotop50, vil), as /wx/radar sends radar.

        `X-Wx-Encoding` says how each product's bytes read.
        """
        return mrms_piece(name, request, lat, lon, span, step)

    @fastapi_app.get("/wx/field/{name}", tags=["Raw weather"])
    def raw_field(
        name: str,
        request: Request,
        lat: float = Query(None, ge=-90, le=90),
        lon: float = Query(None, ge=-180, le=180),
        span: int = Query(10, ge=FIELD_MIN_SPAN, le=FIELD_MAX_SPAN),
    ):
        """A model or analysis field (shear, gust, cloud) as an 8-bit PNG of values.

        The values stay on NOAA's Lambert grid, which the headers describe, and the
        first image row is the southern edge, as in the source file. With `lat` and
        `lon` only the cells within about `span` degrees are sent, and `X-Wx-I0`
        and `X-Wx-J0` say where that piece sits in the whole grid.
        """
        field = FIELDS.get(name)
        if field is None:
            raise HTTPException(status_code=404, detail="unknown field")
        if (lat is None) != (lon is None):
            raise HTTPException(status_code=422, detail="lat and lon go together")

        def plan(meta):
            grid = meta["grid"]
            if lat is None:
                window = (0, grid["nx"], 0, grid["ny"])
            else:
                window = field_window(grid, lat, lon, span)
                if window is None:
                    raise HTTPException(status_code=404, detail="outside the field's grid")
            i0, i1, j0, j1 = window
            headers = {
                "Cache-Control": "public, max-age=60",
                "X-Wx-Kind": field["kind"],
                "X-Wx-Source": field["source"],
                "X-Wx-Encoding": field["encoding"],
                "X-Wx-Grid": "lambert",
                "X-Wx-Nx": str(grid["nx"]),
                "X-Wx-Ny": str(grid["ny"]),
                "X-Wx-I0": str(i0),
                "X-Wx-J0": str(j0),
                "X-Wx-Lat1": f"{grid['lat1']:.6f}",
                "X-Wx-Lon1": f"{grid['lon1']:.6f}",
                "X-Wx-Lad": f"{grid['lad']:g}",
                "X-Wx-Lov": f"{grid['lov']:g}",
                "X-Wx-Latin1": f"{grid['latin1']:g}",
                "X-Wx-Latin2": f"{grid['latin2']:g}",
                "X-Wx-Dx": f"{grid['dx']:g}",
                "X-Wx-Dy": f"{grid['dy']:g}",
            }
            return window, _etag(name, meta["version"], *window), headers, (lambda values: values[j0:j1, i0:i1])

        return _respond(field["layer"], request, plan)
