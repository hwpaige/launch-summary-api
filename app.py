import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal, Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
import requests
import ast
import collections
import re
import redis
import json
import gzip
import math
import time
import threading
import zlib
import base64
import hashlib
import pytz
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed, wait as wait_for_futures
from dotenv import load_dotenv

import launch_hazards
import trajectory_model as tm

load_dotenv()  # Load environment variables from .env if present

GROK_MODEL = "grok-4-1-fast-reasoning"
GROK_API_URL = "https://api.x.ai/v1/chat/completions"
# The cache key holds every field the text is written from (NET, status, probability,
# pad...), so a change regenerates at once. The TTL only bounds how often unchanged
# text is rewritten, and each rewrite is one Grok call per launch and alert.
NOTIFY_COPY_TTL = 6 * 3600
# Countdown alerts whose text is shipped on each upcoming launch in the list.
LIST_NOTIFY_EVENTS = ("t24h", "t1h", "t5m")
# Request-path wait for Grok. Past this, the handler returns template copy
# and the in-flight call fills the cache. Hard cap for the handler is ~2s.
NOTIFY_COPY_BUDGET_SEC = 1.5
# Background Grok socket budget (connect, read). Longer than the request
# budget so a slow completion can still warm the cache, but a hung socket
# cannot pin a worker.
NOTIFY_COPY_GROK_TIMEOUT = (3.0, 12.0)
NOTIFY_TITLE_MAX = 50
NOTIFY_BODY_MAX = 150
NOTIFY_COPY_CACHE_PREFIX = "notify_copy_v2"
NotifyEvent = Literal["t5m", "t1h", "t24h", "scrub"]

app = FastAPI(
    title="SpaceX Launch Summary API",
    description=(
        "Witty SpaceX launch narratives, upcoming-launch data, weather, "
        "cached satellite GP/TLE for the dashboard globe, and "
        "Launch Buddy notification copy. Past-launch narratives and "
        "`/notify/copy` both use the xAI Grok model "
        f"`{GROK_MODEL}` via `XAI_API_KEY`."
    ),
    openapi_tags=[
        {
            "name": "Notifications",
            "description": (
                "Grok-powered push/local-notification title+body for Launch Buddy "
                "upcoming-launch alerts (`t24h`, `t1h`, `t5m`, `scrub`). "
                "Includes launch probability in the copy when provided."
            ),
        },
        {
            "name": "Starship",
            "description": (
                "Cached live Starship ship and booster positions and FAA / "
                "maritime closure polygons. A background poller reads the "
                "public feeds. These routes serve that document and do not "
                "call upstream on the request."
            ),
        },
        {
            "name": "Satellites",
            "description": (
                "Cached GP/OMM element sets (Starlink, stations, and a "
                "small allowlist) plus deployed Starlink TLEs for every "
                "launched Starship V3 flight. Starlink GP is loaded from Space-Track "
                "when SPACE_TRACK_IDENTITY and SPACE_TRACK_PASSWORD are set, "
                "and from CelesTrak otherwise. SATCAT is preferred once "
                "cataloged; until then, SpaceX public MEME ephemerides fill "
                "the same TLE shape. Clients propagate with SGP4 "
                "(e.g. satellite.js); this is not live telemetry."
            ),
        },
    ],
)


# Redis connections this dyno may hold in total. The add-on (Heroku Redis Mini) allows
# 20 and reports 18 as usable. The default client pool has no useful cap (100), and
# every thread that talks to Redis at the same moment opens its own connection: a
# burst of 40+ concurrent requests went past the limit, after which every read failed.
# The budget leaves room for one-off dynos and for the old and new release overlapping
# during a deploy. With more than one dyno, lower it so that dynos x budget stays
# under the limit.
REDIS_CONNECTION_BUDGET = max(1, int(os.getenv("REDIS_CONNECTION_BUDGET", "12")))


def _redis_connections_per_process(workers=None, budget=None):
    """This process's share of the budget.

    uvicorn starts WEB_CONCURRENCY worker processes (the Python buildpack sets it from
    the dyno's memory, 4 on Standard-2X), and each has its own pool.
    """
    if workers is None:
        try:
            workers = int(os.getenv("WEB_CONCURRENCY") or 1)
        except ValueError:
            workers = 1
    budget = REDIS_CONNECTION_BUDGET if budget is None else budget
    return max(2, budget // max(1, workers))


# A thread that cannot get one of these waits for REDIS_POOL_WAIT_SEC; Redis calls take
# milliseconds, so the wait is short.
REDIS_MAX_CONNECTIONS = max(
    1, int(os.getenv("REDIS_MAX_CONNECTIONS") or _redis_connections_per_process())
)
REDIS_POOL_WAIT_SEC = float(os.getenv("REDIS_POOL_WAIT_SEC", "2"))
REDIS_CONNECT_TIMEOUT_SEC = float(os.getenv("REDIS_CONNECT_TIMEOUT_SEC", "3"))
REDIS_SOCKET_TIMEOUT_SEC = float(os.getenv("REDIS_SOCKET_TIMEOUT_SEC", "10"))
# Heroku Redis drops a connection idle for 300s; a ping before reuse replaces a dead
# one instead of failing the command that got it.
REDIS_HEALTH_CHECK_SEC = 30


def _build_redis_client(url):
    """A client on a bounded, blocking pool with timeouts and one quick retry."""
    from redis.backoff import ExponentialBackoff
    from redis.retry import Retry

    kwargs = {
        "decode_responses": True,
        "max_connections": REDIS_MAX_CONNECTIONS,
        "timeout": REDIS_POOL_WAIT_SEC,
        "socket_connect_timeout": REDIS_CONNECT_TIMEOUT_SEC,
        "socket_timeout": REDIS_SOCKET_TIMEOUT_SEC,
        "socket_keepalive": True,
        "health_check_interval": REDIS_HEALTH_CHECK_SEC,
        # The library default retries three times with up to 10s of backoff, which
        # holds a request thread for the whole wait when Redis is down.
        "retry": Retry(ExponentialBackoff(cap=0.25, base=0.05), 1),
        "retry_on_error": [redis.exceptions.ConnectionError, redis.exceptions.TimeoutError],
    }
    if url.startswith("rediss://"):
        # Heroku Redis often requires SSL with cert verification disabled for self-signed certs
        kwargs["ssl_cert_reqs"] = None
    pool = redis.BlockingConnectionPool.from_url(url, **kwargs)
    return redis.Redis(connection_pool=pool)


class _RedisCircuit:
    """Fail Redis calls at once while Redis is unreachable.

    Without this, every call during an outage waits out a connect timeout, and with
    40 request threads doing that the whole server stalls. After a connection or
    timeout error the circuit opens for `cooldown` seconds: calls raise immediately
    and callers use their in-memory copies. One call is then let through as a probe;
    its success closes the circuit. Other errors (a bad command, a decode failure)
    do not count.
    """

    def __init__(self, client, cooldown=None):
        self._client = client
        self._cooldown = REDIS_CIRCUIT_COOLDOWN_SEC if cooldown is None else cooldown
        self._lock = threading.Lock()
        self._open_until = 0.0
        self._probing = False

    def is_open(self):
        return self._open_until > 0.0

    def _enter(self):
        with self._lock:
            if self._open_until == 0.0:
                return
            if time.time() < self._open_until or self._probing:
                raise redis.exceptions.ConnectionError("Redis circuit open")
            self._probing = True

    def _succeeded(self):
        with self._lock:
            self._open_until = 0.0
            self._probing = False

    def _failed(self):
        with self._lock:
            if self._open_until == 0.0:
                print(f"Redis unreachable; skipping it for {self._cooldown:g}s at a time")
            self._open_until = time.time() + self._cooldown
            self._probing = False

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def guarded(*args, **kwargs):
            self._enter()
            try:
                result = attr(*args, **kwargs)
            except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
                self._failed()
                raise
            except Exception:
                self._succeeded()
                raise
            self._succeeded()
            return result

        return guarded


REDIS_CIRCUIT_COOLDOWN_SEC = float(os.getenv("REDIS_CIRCUIT_COOLDOWN_SEC", "5"))


# The launch list is ~170 KB of JSON and the satellite catalogs run to megabytes;
# compressed they are a fraction of that on a phone's connection.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)


# Redis Configuration for persistence across Heroku builds
def get_redis_client():
    # List of potential Redis environment variables used by various Heroku add-ons
    redis_env_vars = ["REDIS_URL", "REDISCLOUD_URL", "REDISTOGO_URL"]

    # Also check for HEROKU_REDIS_*_URL
    for key in os.environ:
        if key.startswith("HEROKU_REDIS_") and key.endswith("_URL"):
            redis_env_vars.append(key)

    unreachable = None
    for var in redis_env_vars:
        url = os.getenv(var)
        if url:
            client = None
            try:
                client = _RedisCircuit(_build_redis_client(url))
                client.ping()
                print(f"Connected to Redis via {var} (pool cap {REDIS_MAX_CONNECTIONS})")
                return client
            except Exception as e:
                print(f"Failed to connect to Redis via {var}: {e}")
                if unreachable is None and client is not None and isinstance(
                    e, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)
                ):
                    unreachable = client

    if unreachable is not None:
        # Configured but down at boot. Returning None here used to leave the process
        # without Redis until its next restart; keep the client so it reconnects.
        print("Redis is configured but unreachable at startup; will keep retrying.")
        return unreachable

    print("No Redis instance found or connection failed. Using in-memory fallback (non-persistent).")
    return None


r = get_redis_client()


def _encode_for_cache(data) -> str:
    """JSON, zlib-compressed and base64 encoded (the Redis string format)."""
    json_str = json.dumps(data)
    compressed = zlib.compress(json_str.encode('utf-8'))
    return base64.b64encode(compressed).decode('utf-8')


def set_cached_data(key, data, ttl=None):
    """Set data in Redis with compression and better error handling."""
    if not r:
        return False
    try:
        encoded = _encode_for_cache(data)
        if ttl:
            r.setex(key, ttl, encoded)
        else:
            r.set(key, encoded)
        return True
    except Exception as e:
        print(f"Redis write error for {key}: {e}")
        return False


def get_cached_data(key, strict=False):
    """Get data from Redis with decompression support.

    ``strict`` re-raises a Redis transport error so a caller can avoid
    writing an empty value over a key it failed to read. Decode failures
    still return None: the bytes were not a catalog.
    """
    if not r:
        return None
    try:
        data = r.get(key)
        if not data:
            return None

        # Try to decompress (it will be base64 encoded string)
        try:
            decoded = base64.b64decode(data)
            decompressed = zlib.decompress(decoded)
            return json.loads(decompressed)
        except Exception:
            # Fallback for old uncompressed data
            try:
                return json.loads(data)
            except:
                return None
    except Exception as e:
        print(f"Redis read error for {key}: {e}")
        if strict:
            raise
        return None


# In-memory storage fallback (used only if Redis is unavailable)
_local_cache = {
    "launch_narratives": None,
    "last_updated": None
}
_local_notify_copy = {}
_notify_copy_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="notify-copy")
_notify_copy_flights = {}
_notify_copy_flights_lock = threading.RLock()
_local_metrics = {
    "total_requests": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "api_calls": 0
}
_local_metrics_history = []

CACHE_KEY = "launch_narratives_v2"
CACHE_TIME_KEY = "last_updated_v2"
METRICS_KEY = "app_metrics_v2"
METRICS_HISTORY_KEY = "app_metrics_history_v2"
LAUNCHES_CACHE_KEY = "launches_cache_v2"
RAW_LAUNCH_KEY_PREFIX = "launch_raw_v2:"
HOT_RAW_KEY_PREFIX = "launch_raw_hot_v1:"
CACHE_TTL = 900  # 15 minutes TTL in seconds (aligned with dashboard)
# Launch Library allows this account 45 requests an hour, and the two list reads every
# ten minutes use 12 of them. The old 20s refresh asked for 180 an hour for one launch,
# so Launch Library refused it from about fifteen minutes in, through liftoff. One
# launch now costs at most ~29 an hour: every HOT_RAW_TTL_NEAR seconds from T-15 min to
# T+10 min, every HOT_RAW_TTL seconds otherwise.
HOT_RAW_TTL = int(os.getenv("HOT_RAW_TTL", "180"))
HOT_RAW_TTL_NEAR = int(os.getenv("HOT_RAW_TTL_NEAR", "90"))
HOT_RAW_NEAR_BEFORE_SEC = 15 * 60
HOT_RAW_NEAR_AFTER_SEC = 10 * 60
# Single-launch reads allowed in any hour, so the list refresh always has room.
LL_SINGLE_LAUNCH_BUDGET_PER_HOUR = int(os.getenv("LL_SINGLE_LAUNCH_BUDGET_PER_HOUR", "30"))
LAUNCHES_MEM_TTL = 45  # seconds; avoid repeatedly inflating the Redis blob
# After a failed read of a list cache, serve the copy in memory for this long before
# asking Redis again.
CACHE_READ_BACKOFF_SEC = 10.0
# Sent with a 503 when a list cannot be read and this process holds no copy of it.
CACHE_UNAVAILABLE_RETRY_AFTER = "15"
WEATHER_CACHE_TTL = 300
WEATHER_DEBOUNCE_SEC = 20.0
REFRESH_LOCK_TTL = 90
HEAVY_LAUNCH_FIELDS = ("all_data",)

# GP / OMM — 1h freshness, keep a longer stale copy so Pi clients are not
# sent upstream when a fetch blips. Starlink GP prefers Space-Track (their
# GP class is 1/hour). CelesTrak is the secondary if that query fails.
CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
CELESTRAK_HEADERS = {
    "User-Agent": (
        "launch-summary-api/satellites "
        "(https://github.com/hwpaige/launch-summary-api; SpaceX dashboard GP cache)"
    ),
    "Accept": "application/json",
}
SATELLITE_GROUPS = ("starlink", "stations", "visual", "oneweb", "gps-ops", "weather")
SATELLITES_CACHE_PREFIX = "satellites_gp_v1:"
# Pre-rendered JSON (fresh + stale) so a cold dyno can return bytes without
# rebuilding the 11k-record object graph on the request path. These bytes are
# a rendering of the catalog below, never a second catalog: they are served
# only when their fetched_at matches the shared stamp.
SATELLITES_HTTP_CACHE_PREFIX = "satellites_gp_http_v1:"
# Small shared generation record. Dynos compare this before trusting process
# memory, so /satellites/meta and /satellites/starlink cannot drift apart.
SATELLITES_STAMP_PREFIX = "satellites_gp_stamp_v1:"
SATELLITES_CACHE_TTL = 3600  # serve fresh for 1 hour
SATELLITES_STALE_TTL = 48 * 3600  # Redis retains stale GP for fallback
SATELLITES_FETCH_TIMEOUT = 45  # per-socket timeout; not a wall clock
# Wall-clock cap. requests' timeout resets on every socket read, so a
# trickle from CelesTrak can otherwise pin a worker well past Heroku's router.
SATELLITES_GP_DEADLINE_SEC = 40
# Cold request budget. Heroku's router returns 503 HTML at ~30s; stay under it.
SATELLITES_REQUEST_BUDGET_SEC = 18
SATELLITES_REFRESH_COOLDOWN_SEC = 60
OMM_PROP_FIELDS = (
    "OBJECT_NAME",
    "OBJECT_ID",
    "NORAD_CAT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
)
SATELLITE_NOTE = (
    "Positions are SGP4 predictions from GP/TLE element sets, not live telemetry."
)
# SATCAT has no LAUNCH_DATE query. GROUP=starlink is filtered locally; only the
# slim recent-date index is cached (the raw catalog is ~4MB and is not stored).
CELESTRAK_SATCAT_URL = "https://celestrak.org/satcat/records.php"
CELESTRAK_SUP_GP_URL = "https://celestrak.org/NORAD/elements/supplemental/sup-gp.php"
DEPLOYED_CACHE_PREFIX = "satellites_deployed_v2:"
SATCAT_RECENT_CACHE_KEY = "satellites_satcat_starlink_recent_v1"
SATCAT_RECENT_DAYS = 45
DEPLOYED_SAT_CAP = 128  # per flight; the globe Points shell also stops at 128
DEPLOYED_UNION_SOURCE_MIXED = "mixed"
DEPLOYED_INTDES_CAP = 4
DEPLOYED_SOURCE = "celestrak-satcat"
# Pre-catalog bridge. SATCAT is still preferred once it lists the launch date.
DEPLOYED_MANIFEST_SOURCE = "spacex-manifest-ephemeris"
DEPLOYED_MANIFEST_TTL = 600  # OEM coast; shorter than the 1h SATCAT GP cache
DEPLOYED_EMPTY_TTL = 600  # do not pin a SATCAT miss for an hour
SPACEX_EPHEM_BASE = "https://api.starlink.com/public-files/ephemerides/"
SPACEX_MANIFEST_URL = SPACEX_EPHEM_BASE + "MANIFEST.txt"
# Falcon-era STARLINK ids in the public manifest top out below this
# (38451 on 2026-09-28). 40xxx is the post-Falcon series SpaceX publishes
# before CelesTrak assigns catalog numbers (Flight 14: 40075–40103).
SPACEX_POST_FALCON_STARLINK_ID_MIN = 40000
SPACEX_EPHEM_CONCURRENCY = 8
SPACEX_EPHEM_FETCH_TIMEOUT = 20
SPACEX_EPHEM_BUDGET_SEC = 22
# SpaceX republishes MEME files daily, so the window can start after the
# launch calendar day. The manifest is only consulted while SATCAT has no
# plottable rows for the launch date, and only post-Falcon ids (>= 40000) are
# candidates, so keep treating rolled-forward files as this flight for ~90 days.
# 21 days dropped all 26 Flight 14 (2026-09-28) sats once the files rolled past
# 2026-10-19 while SATCAT still had not catalogued the flight. A much older
# launch date must still not pick up today's post-Falcon set.
MEME_ROLL_FORWARD_DAYS = 90
SPACEX_EPHEM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/plain,*/*",
}
# MEME rows are inertial km / km/s. UVW names the covariance block, not the state.
_EARTH_MU_KM3_S2 = 398600.4418
_WGS84_A_KM = 6378.137
_WGS84_E2 = (1.0 / 298.257223563) * (2.0 - 1.0 / 298.257223563)
_MANIFEST_NAME_RE = re.compile(
    r"(MEME_\d+_STARLINK-(\d+)_\d+_Operational_\d+_UNCLASSIFIED\.txt)"
)
_MANIFEST_FILE_RE = re.compile(
    r"^MEME_(\d+)_STARLINK-(\d+)_"
)
_STARLINK_PAYLOAD_RE = re.compile(r"^STARLINK-(\d+)$", re.IGNORECASE)
# Alpha-5 catalog numbers stop at 339999. SpaceX uses larger internal ids
# (799501835 on 2026-12-25) in MEME filenames before CelesTrak assigns a NORAD.
NORAD_CATALOG_ID_MAX = 339999
_MEME_EPOCH_RE = re.compile(
    r"^(?P<epoch>\d{13}(?:\.\d+)?)\s+"
    r"(?P<x>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"(?P<y>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"(?P<z>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"(?P<vx>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"(?P<vy>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"(?P<vz>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$"
)
_MEME_STAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")
_INTDES_RE = re.compile(r"^(\d{4}-\d{3})")
_TLE_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # I and O omitted (Space-Track alpha-5)

# Space-Track session auth. Password is read from the environment at call
# time and is never logged. There is no API-key product; the session cookie
# name is chocolatechip.
SPACE_TRACK_BASE = "https://www.space-track.org"
SPACE_TRACK_LOGIN_URL = SPACE_TRACK_BASE + "/ajaxauth/login"
# One GP-class query per hour (Space-Track published limit). decay_date null
# and epoch within 10 days keeps the set propagable, per their GP guidance.
SPACE_TRACK_STARLINK_GP_PATH = (
    "/basicspacedata/query/class/gp/"
    "OBJECT_NAME/STARLINK~~/"
    "decay_date/null-val/epoch/%3Enow-10/"
    "orderby/NORAD_CAT_ID%20asc/format/json/emptyresult/show"
)
# SATCAT is a different class (1/day). Used only when CelesTrak SATCAT fails.
SPACE_TRACK_STARLINK_SATCAT_PATH = (
    "/basicspacedata/query/class/satcat/"
    "SATNAME/STARLINK~~/"
    "orderby/NORAD_CAT_ID%20asc/format/json/emptyresult/show"
)
SPACE_TRACK_HEADERS = {
    "User-Agent": (
        "launch-summary-api/satellites "
        "(https://github.com/hwpaige/launch-summary-api; SpaceX dashboard GP cache)"
    ),
    "Accept": "application/json",
}
SPACE_TRACK_LOGIN_TIMEOUT = 20
SPACE_TRACK_QUERY_TIMEOUT = 45
# Stay under the published 30/minute and 300/hour ceilings.
SPACE_TRACK_MAX_PER_MINUTE = 29
SPACE_TRACK_MAX_PER_HOUR = 299
SPACE_TRACK_GP_SUCCESS_SEC = 3600
SPACE_TRACK_GP_FAIL_BACKOFF_SEC = 120
SPACE_TRACK_GP_MAX_ATTEMPTS = 3
SPACE_TRACK_SATCAT_SUCCESS_SEC = 24 * 3600
SPACE_TRACK_SATCAT_FAIL_BACKOFF_SEC = 900
SPACE_TRACK_SATCAT_MAX_ATTEMPTS = 2
SPACE_TRACK_GP_OK_KEY = "space_track_gp_starlink_ok_v1"
SPACE_TRACK_SATCAT_OK_KEY = "space_track_satcat_starlink_ok_v1"
# Held only while a Starlink GP download is running, so a second dyno cannot
# start another GP-class query before the success key is written.
SPACE_TRACK_GP_FLIGHT_KEY = "space_track_gp_starlink_flight_v1"
SATELLITES_STALE_ALERT_SEC = 6 * 3600
# Starlink GP feeds the globes. Warn sooner than the generic 6h catalog alert.
SATELLITES_STARLINK_STALE_ALERT_SEC = 2 * 3600
SATELLITES_STALE_ALERT_REPEAT_SEC = 15 * 60


_UTC_NOW = object()


class _SingleFlight:
    """Coalesce concurrent callers so only one refresh function runs at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._event = None
        self._result = None
        self._error = None

    def do(self, fn, wait_timeout=None):
        leader = False
        with self._lock:
            if self._event is None:
                self._event = threading.Event()
                self._result = None
                self._error = None
                leader = True
            event = self._event
        if not leader:
            # Callers on the HTTP path pass a short wait so a refresh that is
            # already running cannot hold them until Heroku's router times out.
            timeout = REFRESH_LOCK_TTL if wait_timeout is None else wait_timeout
            finished = event.wait(timeout=timeout)
            if self._error is not None and (finished or wait_timeout is None):
                raise self._error
            if not finished:
                return None
            return self._result
        try:
            self._result = fn()
            return self._result
        except Exception as exc:
            self._error = exc
            raise
        finally:
            event.set()
            with self._lock:
                if self._event is event:
                    self._event = None

    def reset(self):
        with self._lock:
            self._event = None
            self._result = None
            self._error = None


_weather_flight = _SingleFlight()
_launches_flight = _SingleFlight()
_narratives_flight = _SingleFlight()
_hot_raw_flights = {}
_hot_raw_flights_lock = threading.Lock()
_weather_last_refresh_at = 0.0
_weather_last_result = None
_local_weather_store = {}
_local_raw_launches = {}
_local_hot_raw = {}
_launches_mem = {"data": None, "at": 0.0, "retry_at": 0.0}
_narratives_mem = {"payload": None, "at": 0.0, "retry_at": 0.0}
_local_satellites = {}
_local_satellite_http = {}
_satellite_flights = {}
_satellite_flights_lock = threading.Lock()
_satellite_refresh_lock = threading.Lock()
_satellite_refresh_inflight = set()
_satellite_refresh_after = {}
_local_deployed = {}
_local_satcat_index = None
# Dates whose Redis read raised. An empty fetch must not SET over a value
# this process could not see, and must not shadow it with an empty local copy.
_deployed_redis_failed = set()
_deployed_flights = {}
_deployed_flights_lock = threading.Lock()
_deployed_refresh_lock = threading.Lock()
_deployed_refresh_inflight = set()
_deployed_refresh_after = {}
_satcat_flight = _SingleFlight()
_stale_alert_after = {}
_stale_alert_lock = threading.Lock()
_space_track_unconfigured_logged = False


def _redact_space_track_secret(exc) -> str:
    """Exception text safe to log. SPACE_TRACK_PASSWORD is never included."""
    text = f"{type(exc).__name__}: {exc}"
    password = os.getenv("SPACE_TRACK_PASSWORD") or ""
    if password:
        text = text.replace(password, "[redacted]")
    return text


class _SpaceTrackSkipped(Exception):
    """Space-Track was not queried (no credentials, or a class rate limit)."""


class _SpaceTrackError(Exception):
    """Space-Track was queried and did not return a usable catalog."""


class _SpaceTrackClient:
    """Identity/password session against space-track.org.

    Login is POST /ajaxauth/login. Later calls send the chocolatechip cookie.
    A 401 logs in again once. Request rate stays under 30/minute and 300/hour.
    The GP class is additionally limited to one successful Starlink download
    per hour, and SATCAT to one successful download per day.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._session = None
        self._logged_in = False
        self._request_times = []
        self._gp_success_mono = 0.0
        self._satcat_success_mono = 0.0
        self._gp_attempts = []
        self._satcat_attempts = []
        self._gp_flight_token = None

    def reset(self):
        with self._lock:
            self._session = None
            self._logged_in = False
            self._request_times = []
            self._gp_success_mono = 0.0
            self._satcat_success_mono = 0.0
            self._gp_attempts = []
            self._satcat_attempts = []
            self._gp_flight_token = None

    def configured(self) -> bool:
        identity = (os.getenv("SPACE_TRACK_IDENTITY") or "").strip()
        password = os.getenv("SPACE_TRACK_PASSWORD") or ""
        return bool(identity and password)

    def gp_allowed(self) -> bool:
        with self._lock:
            if self._recent_success(
                self._gp_success_mono, SPACE_TRACK_GP_OK_KEY, SPACE_TRACK_GP_SUCCESS_SEC
            ):
                return False
            return not self._attempts_blocked(
                "gp",
                SPACE_TRACK_GP_MAX_ATTEMPTS,
                SPACE_TRACK_GP_FAIL_BACKOFF_SEC,
                SPACE_TRACK_GP_SUCCESS_SEC,
            )

    def satcat_allowed(self) -> bool:
        with self._lock:
            if self._recent_success(
                self._satcat_success_mono,
                SPACE_TRACK_SATCAT_OK_KEY,
                SPACE_TRACK_SATCAT_SUCCESS_SEC,
            ):
                return False
            return not self._attempts_blocked(
                "satcat",
                SPACE_TRACK_SATCAT_MAX_ATTEMPTS,
                SPACE_TRACK_SATCAT_FAIL_BACKOFF_SEC,
                SPACE_TRACK_SATCAT_SUCCESS_SEC,
            )

    def note_gp_attempt(self):
        with self._lock:
            self._gp_attempts.append(time.monotonic())
            self._incr_redis("space_track_gp_attempts_v1", SPACE_TRACK_GP_SUCCESS_SEC)

    def note_satcat_attempt(self):
        with self._lock:
            self._satcat_attempts.append(time.monotonic())
            self._incr_redis(
                "space_track_satcat_attempts_v1", SPACE_TRACK_SATCAT_SUCCESS_SEC
            )

    def note_gp_success(self):
        with self._lock:
            self._gp_success_mono = time.monotonic()
        set_cached_data(
            SPACE_TRACK_GP_OK_KEY,
            {"fetched_at": _utc_isoformat()},
            ttl=SPACE_TRACK_GP_SUCCESS_SEC,
        )

    def claim_gp_flight(self) -> bool:
        """Single-flight the Starlink GP download across dynos.

        Process memory cannot see another dyno's download. The Redis NX key
        can. A missing Redis client keeps the in-process behavior (tests).
        """
        if not r:
            self._gp_flight_token = None
            return True
        token = f"{os.getpid()}:{threading.get_ident()}:{time.time()}"
        try:
            acquired = r.set(
                SPACE_TRACK_GP_FLIGHT_KEY,
                token,
                nx=True,
                ex=SPACE_TRACK_QUERY_TIMEOUT + 15,
            )
        except Exception as exc:
            print(f"Space-Track GP flight claim failed: {exc}")
            return True
        if not acquired:
            # Leave an existing token alone. Another thread on this process may
            # still own the claim; wiping it would skip the release.
            return False
        self._gp_flight_token = token
        return True

    def release_gp_flight(self):
        if not r:
            return
        token = self._gp_flight_token
        self._gp_flight_token = None
        if not token:
            return
        try:
            if r.get(SPACE_TRACK_GP_FLIGHT_KEY) == token:
                r.delete(SPACE_TRACK_GP_FLIGHT_KEY)
        except Exception as exc:
            print(f"Space-Track GP flight release failed: {exc}")

    def gp_flight_in_progress(self) -> bool:
        """True while some dyno holds the Starlink GP download claim."""
        if not r:
            return False
        try:
            return bool(r.exists(SPACE_TRACK_GP_FLIGHT_KEY))
        except Exception:
            return False

    def note_satcat_success(self):
        with self._lock:
            self._satcat_success_mono = time.monotonic()
        set_cached_data(
            SPACE_TRACK_SATCAT_OK_KEY,
            {"fetched_at": _utc_isoformat()},
            ttl=SPACE_TRACK_SATCAT_SUCCESS_SEC,
        )

    def get_json(self, path: str, timeout: float):
        url = SPACE_TRACK_BASE + path
        with self._lock:
            self._ensure_login(timeout)
            response = self._get_locked(url, timeout)
            if getattr(response, "status_code", None) == 401:
                self._logged_in = False
                self._ensure_login(timeout)
                response = self._get_locked(url, timeout)
            status = getattr(response, "status_code", None)
            if status != 200:
                raise _SpaceTrackError(f"HTTP {status}")
            try:
                return response.json()
            except ValueError as exc:
                raise _SpaceTrackError("non-JSON response") from exc

    def _ensure_login(self, timeout: float):
        if self._logged_in and _space_track_cookie(self._session):
            return
        self._logged_in = False
        self._login(timeout)

    def _login(self, timeout: float):
        identity = (os.getenv("SPACE_TRACK_IDENTITY") or "").strip()
        password = os.getenv("SPACE_TRACK_PASSWORD") or ""
        if not identity or not password:
            raise _SpaceTrackSkipped("credentials not configured")
        if self._session is None:
            self._session = requests.Session()
        self._reserve_request()
        try:
            response = self._session.post(
                SPACE_TRACK_LOGIN_URL,
                data={"identity": identity, "password": password},
                headers={"Accept": "application/json, text/plain, */*"},
                timeout=min(SPACE_TRACK_LOGIN_TIMEOUT, max(1.0, timeout)),
            )
        except _SpaceTrackError:
            self._logged_in = False
            raise
        except Exception as exc:
            self._logged_in = False
            raise _SpaceTrackError(_redact_space_track_secret(exc)) from None
        status = getattr(response, "status_code", None)
        if status != 200 or not _space_track_cookie(self._session):
            self._logged_in = False
            raise _SpaceTrackError(f"login failed: HTTP {status}")
        self._logged_in = True

    def _get_locked(self, url: str, timeout: float):
        if self._session is None:
            raise _SpaceTrackError("not logged in")
        self._reserve_request()
        try:
            return self._session.get(
                url,
                headers=SPACE_TRACK_HEADERS,
                timeout=max(1.0, min(SPACE_TRACK_QUERY_TIMEOUT, timeout)),
            )
        except _SpaceTrackError:
            raise
        except Exception as exc:
            raise _SpaceTrackError(_redact_space_track_secret(exc)) from None

    def _reserve_request(self):
        now = time.monotonic()
        self._request_times = [t for t in self._request_times if now - t < 3600]
        in_minute = sum(1 for t in self._request_times if now - t < 60)
        if (
            in_minute >= SPACE_TRACK_MAX_PER_MINUTE
            or len(self._request_times) >= SPACE_TRACK_MAX_PER_HOUR
        ):
            raise _SpaceTrackError("Space-Track rate limit reached")
        # Account-wide caps. Each dyno also keeps the local window above so a
        # Redis blip cannot multiply requests, and so unit tests without Redis
        # still stop at 30/minute and 300/hour.
        self._redis_reserve_request()
        self._request_times.append(now)

    def _redis_reserve_request(self):
        if not r:
            return
        now = datetime.now(timezone.utc)
        minute_key = now.strftime("space_track_req_min_v1:%Y%m%d%H%M")
        hour_key = now.strftime("space_track_req_hour_v1:%Y%m%d%H")
        try:
            minute_count = int(r.incr(minute_key))
            if minute_count == 1:
                r.expire(minute_key, 120)
            hour_count = int(r.incr(hour_key))
            if hour_count == 1:
                r.expire(hour_key, 7200)
        except Exception as exc:
            print(f"Space-Track rate-limit counter failed: {exc}")
            return
        if (
            minute_count > SPACE_TRACK_MAX_PER_MINUTE
            or hour_count > SPACE_TRACK_MAX_PER_HOUR
        ):
            raise _SpaceTrackError("Space-Track rate limit reached")

    def _recent_success(self, mono_stamp, redis_key, interval) -> bool:
        if mono_stamp and (time.monotonic() - mono_stamp) < interval:
            return True
        cached = get_cached_data(redis_key)
        if isinstance(cached, dict):
            age = satellite_age_seconds(cached)
            if age is not None and age < interval:
                return True
        return False

    def _attempts_blocked(self, kind, max_attempts, backoff, window) -> bool:
        now = time.monotonic()
        stamps = self._gp_attempts if kind == "gp" else self._satcat_attempts
        recent = [t for t in stamps if now - t < window]
        if kind == "gp":
            self._gp_attempts = recent
        else:
            self._satcat_attempts = recent
        count = len(recent)
        redis_count = self._redis_count(f"space_track_{kind}_attempts_v1")
        if redis_count is not None:
            count = max(count, redis_count)
        if count >= max_attempts:
            return True
        if recent and (now - recent[-1]) < backoff:
            return True
        return False

    def _incr_redis(self, key, ttl):
        if not r:
            return
        try:
            count = int(r.incr(key))
            if count == 1:
                r.expire(key, int(ttl))
        except Exception as exc:
            print(f"Space-Track rate-limit counter failed for {key}: {exc}")

    def _redis_count(self, key):
        if not r:
            return None
        try:
            raw = r.get(key)
            if raw is None:
                return 0
            return int(raw)
        except Exception:
            return None


def _space_track_cookie(session):
    if session is None:
        return None
    jar = getattr(session, "cookies", None)
    if jar is None:
        return None
    direct = jar.get("chocolatechip") if hasattr(jar, "get") else None
    if direct:
        return direct
    try:
        for cookie in jar:
            name = getattr(cookie, "name", "")
            if str(name).lower() == "chocolatechip":
                return getattr(cookie, "value", None) or True
    except TypeError:
        return None
    return None


_space_track = _SpaceTrackClient()


def _reset_cache_coordination_for_tests():
    """Reset single-flight / debounce state between unit tests."""
    global _weather_last_refresh_at, _weather_last_result, _background_enabled, _TRAJECTORY_DATA_CACHE
    global _local_satcat_index, _space_track_unconfigured_logged
    _background_enabled = False
    _space_track_unconfigured_logged = False
    _space_track.reset()
    _TRAJECTORY_DATA_CACHE = {}
    global _trajectory_legacy_checked
    _trajectory_legacy_checked = False
    _redis_memory_probe.update({"at": 0.0, "used": None, "max": None})
    _weather_flight.reset()
    _launches_flight.reset()
    _narratives_flight.reset()
    with _hot_raw_flights_lock:
        for flight in _hot_raw_flights.values():
            flight.reset()
        _hot_raw_flights.clear()
    _weather_last_refresh_at = 0.0
    _weather_last_result = None
    _local_weather_store.clear()
    _local_raw_launches.clear()
    _local_hot_raw.clear()
    _drain_notify_copy_flights(timeout=1.0)
    with _notify_copy_flights_lock:
        _notify_copy_flights.clear()
        _local_notify_copy.clear()
    _launches_mem["data"] = None
    _launches_mem["at"] = 0.0
    _launches_mem["retry_at"] = 0.0
    _narratives_mem.update({"payload": None, "at": 0.0, "retry_at": 0.0})
    with _prebuilt_json_lock:
        _prebuilt_json.clear()
    _ll_backoff["until"] = 0.0
    with _ll_single_calls_lock:
        _ll_single_calls.clear()
    _ll_budget_logged["at"] = 0.0
    _raw_launch_mem.clear()
    with _user_weather_lock:
        _user_weather_mem.clear()
        _user_weather_flights.clear()
    with _metric_pending_lock:
        _metric_pending.clear()
    _local_satellites.clear()
    _local_satellite_http.clear()
    with _satellite_refresh_lock:
        _satellite_refresh_inflight.clear()
        _satellite_refresh_after.clear()
    with _satellite_flights_lock:
        for flight in _satellite_flights.values():
            flight.reset()
        _satellite_flights.clear()
    _local_deployed.clear()
    _local_satcat_index = None
    _satcat_flight.reset()
    with _deployed_flights_lock:
        for flight in _deployed_flights.values():
            flight.reset()
        _deployed_flights.clear()
        _deployed_redis_failed.clear()
    with _deployed_refresh_lock:
        _deployed_refresh_inflight.clear()
        _deployed_refresh_after.clear()
    with _stale_alert_lock:
        _stale_alert_after.clear()


def _redis_single_flight(name, fn, wait_timeout=None):
    """Cross-process lock so multiple dyno workers don't stampede the same refresh."""
    if not r:
        return fn()
    lock_key = f"refresh_lock_v1_{name}"
    token = f"{time.time()}:{os.getpid()}:{threading.get_ident()}"
    try:
        acquired = r.set(lock_key, token, nx=True, ex=REFRESH_LOCK_TTL)
    except Exception as e:
        print(f"Redis lock error for {name}: {e}")
        return fn()
    if acquired:
        try:
            return fn()
        finally:
            try:
                if r.get(lock_key) == token:
                    r.delete(lock_key)
            except Exception:
                pass
    timeout = REFRESH_LOCK_TTL if wait_timeout is None else wait_timeout
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if not r.exists(lock_key):
                break
        except Exception:
            break
        time.sleep(0.15)
    return None


def _keep_list_trajectory(bucket, idx, upcoming_count):
    """Keep globe path on the next launch only (upcoming[0], or previous[0] if none)."""
    if bucket == "upcoming" and idx == 0:
        return True
    if bucket == "previous" and idx == 0 and upcoming_count == 0:
        return True
    return False


# The launch records clients opened most recently, so a failed Redis read does not
# turn each detail request into a live Launch Library GET (which then rate-limits).
RAW_LAUNCH_MEM_MAX = 48
# A record fetched live for a launch with no stored copy is reused for this long.
RAW_LAUNCH_LIVE_TTL = 300
_raw_launch_mem = {}
_raw_launch_mem_lock = threading.Lock()


def _remember_raw_launch(launch_id, raw, ttl=None):
    if not launch_id or raw is None:
        return
    key = str(launch_id)
    expires_at = time.time() + ttl if ttl else None
    with _raw_launch_mem_lock:
        _raw_launch_mem.pop(key, None)
        _raw_launch_mem[key] = (raw, expires_at)
        while len(_raw_launch_mem) > RAW_LAUNCH_MEM_MAX:
            _raw_launch_mem.pop(next(iter(_raw_launch_mem)))


def _remembered_raw_launch(launch_id):
    with _raw_launch_mem_lock:
        entry = _raw_launch_mem.get(str(launch_id))
    if entry and (entry[1] is None or entry[1] > time.time()):
        return entry[0]
    return None


def _store_raw_launch(launch_id, raw):
    """Persist one launch's raw LL blob outside the slim list cache."""
    if not launch_id or raw is None:
        return
    if r:
        set_cached_data(f"{RAW_LAUNCH_KEY_PREFIX}{launch_id}", raw)
    else:
        _local_raw_launches[str(launch_id)] = raw


def _get_raw_launch(launch_id):
    if not launch_id:
        return None
    key = str(launch_id)
    if r:
        cached = get_cached_data(f"{RAW_LAUNCH_KEY_PREFIX}{key}")
        if cached is not None:
            _remember_raw_launch(key, cached)
            return cached
        held = _remembered_raw_launch(key)
        if held is not None:
            return held
    return _local_raw_launches.get(key)


def _hot_flight(launch_id):
    key = str(launch_id)
    with _hot_raw_flights_lock:
        flight = _hot_raw_flights.get(key)
        if flight is None:
            flight = _SingleFlight()
            _hot_raw_flights[key] = flight
        return flight


def _read_hot_raw(launch_id):
    """Return the short-TTL hot blob if it is still fresh.

    This process's copy first: it is as fresh as the Redis one, and without it a
    failed Redis read sent every ?hot=1 poll to Launch Library.
    """
    key = str(launch_id)
    entry = _local_hot_raw.get(key)
    if entry and entry[1] > time.time():
        return entry[0]
    if r:
        return get_cached_data(f"{HOT_RAW_KEY_PREFIX}{key}")
    return None


def _hot_raw_ttl(raw, now=None):
    """How long one launch's fresh copy is reused before Launch Library is asked again."""
    net = raw.get("net") if isinstance(raw, dict) else None
    if isinstance(net, str) and net.strip():
        try:
            parsed = datetime.fromisoformat(net.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            delta = parsed.timestamp() - (time.time() if now is None else now)
            if -HOT_RAW_NEAR_AFTER_SEC <= delta <= HOT_RAW_NEAR_BEFORE_SEC:
                return min(HOT_RAW_TTL, HOT_RAW_TTL_NEAR)
        except ValueError:
            pass
    return HOT_RAW_TTL


def _write_hot_raw(launch_id, raw):
    """Store hot raw on a short TTL; also refresh the long-lived side store."""
    if not launch_id or raw is None:
        return
    key = str(launch_id)
    ttl = _hot_raw_ttl(raw)
    _local_hot_raw[key] = (raw, time.time() + ttl)
    if r:
        set_cached_data(f"{HOT_RAW_KEY_PREFIX}{key}", raw, ttl=ttl)
    _store_raw_launch(key, raw)


def _current_next_launch_ids(data=None):
    """IDs of the next upcoming launch, plus previous[0] if nothing is upcoming."""
    if data is None:
        data = _load_launch_payload(force=False)
    if not isinstance(data, dict):
        return set()
    ids = set()
    upcoming = [l for l in (data.get("upcoming") or []) if isinstance(l, dict)]
    previous = [l for l in (data.get("previous") or []) if isinstance(l, dict)]
    if upcoming and upcoming[0].get("id"):
        ids.add(str(upcoming[0]["id"]))
    next_l = get_next_launch_info(upcoming, pytz.UTC) if upcoming else None
    if next_l and next_l.get("id"):
        ids.add(str(next_l["id"]))
    if not upcoming and previous and previous[0].get("id"):
        ids.add(str(previous[0]["id"]))
    return ids


def _is_current_or_next_launch(launch_id):
    if not launch_id:
        return False
    return str(launch_id) in _current_next_launch_ids()


# What a fresh single-launch read may change on that launch's list row between two list
# refreshes. The list is what widgets, the watch and background fetches read, and it
# was up to ten minutes behind a NET or status change this server already held.
HOT_LIST_FIELDS = (
    "date", "time", "net", "status", "status_id", "window_start", "window_end",
    "probability", "holdreason", "failreason", "net_precision", "net_precision_id",
    "weather_concerns",
)
FINISHED_STATUS_IDS = (3, 4, 7)


def _apply_hot_raw_to_list(launch_id, raw):
    """Copy a fresh record's NET and status onto its upcoming list row. True when it changed.

    A finished launch is left to the list refresh, which moves it to `previous`. The
    list is replaced with a new object and a new `last_updated`, so the prebuilt
    `/launches_slim` body and its ETag change with it.
    """
    if not isinstance(raw, dict) or str(raw.get("id")) != str(launch_id):
        return False
    if not raw.get("net") or not isinstance(raw.get("status"), dict):
        return False
    try:
        parsed = parse_launch_data(raw, is_detailed=True)
    except Exception as exc:
        print(f"Hot record for {launch_id} not applied to the list: {exc}")
        return False
    if not parsed.get("net") or parsed.get("status_id") in FINISHED_STATUS_IDS:
        return False
    data = get_cached_data(LAUNCHES_CACHE_KEY) or _launches_mem["data"]
    if not isinstance(data, dict):
        return False
    upcoming = list(data.get("upcoming") or [])
    for idx, row in enumerate(upcoming):
        if not isinstance(row, dict) or str(row.get("id")) != str(launch_id):
            continue
        changes = {
            field: parsed.get(field) for field in HOT_LIST_FIELDS
            if parsed.get(field) != row.get(field)
        }
        if not changes:
            return False
        upcoming[idx] = {**row, **changes}
        result = {**data, "upcoming": upcoming, "last_updated": _utc_isoformat()}
        if "net" in changes:
            attach_notify_copy(result)
        set_cached_data(LAUNCHES_CACHE_KEY, result)
        _remember_launches(result)
        print(f"List row {launch_id} updated from its single-launch read: {sorted(changes)}")
        return True
    return False


def _fetch_and_store_hot_raw(launch_id):
    details = fetch_launch_details(launch_id)
    if details:
        _write_hot_raw(launch_id, details)
        try:
            _apply_hot_raw_to_list(launch_id, details)
        except Exception as exc:
            print(f"Hot record for {launch_id} not applied to the list: {exc}")
        return details
    stale = _get_raw_launch(launch_id)
    if stale:
        # Failed LL2 GET: keep serving leftover and cooldown the hot key.
        _write_hot_raw(launch_id, stale)
        return stale
    return None


# The next launch is read from Launch Library on the hot TTL from this long before its
# NET, whether or not an app is open and asking. Without it the list, the push alerts
# and the widgets only saw a slip at the next ten-minute list refresh. About 20 reads
# an hour, inside LL_SINGLE_LAUNCH_BUDGET_PER_HOUR. 0 turns it off.
HOT_SELF_POLL_LEAD_SEC = int(os.getenv("HOT_SELF_POLL_LEAD_SEC", str(24 * 3600)))


def poll_next_launch_hot(now=None):
    """Refresh the next launch's record when its NET is near. Returns its id, else None."""
    if HOT_SELF_POLL_LEAD_SEC <= 0:
        return None
    data = _load_launch_payload(force=False)
    upcoming = [l for l in (data.get("upcoming") or []) if isinstance(l, dict)]
    next_l = get_next_launch_info(upcoming, pytz.UTC) if upcoming else None
    if not next_l or not next_l.get("id"):
        return None
    net = _parse_net_dt(next_l.get("net"))
    if net is None:
        return None
    now = time.time() if now is None else now
    # A NET already passed is the in-window launch `get_next_launch_info` still returns.
    if net.timestamp() - now > HOT_SELF_POLL_LEAD_SEC:
        return None
    launch_id = str(next_l["id"])
    _refresh_hot_launch_raw(launch_id)
    return launch_id


def _refresh_hot_launch_raw(launch_id):
    """Single-flight (in-process + Redis) so concurrent ?hot=1 polls share one LL2 GET."""
    def _do():
        cached = _read_hot_raw(launch_id)
        if cached is not None:
            return cached
        result = _redis_single_flight(f"hot_raw_{launch_id}", lambda: _fetch_and_store_hot_raw(launch_id))
        if result is None:
            return _read_hot_raw(launch_id) or _get_raw_launch(launch_id)
        return result

    return _hot_flight(launch_id).do(_do)


def _get_hot_launch_raw(launch_id):
    """Stale-while-revalidate: serve the fresh copy (90s near liftoff, else 180s), else one LL2 GET.

    Returns (payload, cache_hit).
    """
    cached = _read_hot_raw(launch_id)
    if cached is not None:
        return cached, True
    refreshed = _refresh_hot_launch_raw(launch_id)
    if refreshed is not None:
        return refreshed, False
    leftover = _get_raw_launch(launch_id)
    return leftover, leftover is not None


def _serve_cached_or_live_raw(launch_id):
    """Existing /launch_raw behavior: side store, leftover list blob, or live GET."""
    leftover = _get_raw_launch(launch_id)
    if leftover:
        return leftover, True
    cached = _load_launch_payload(force=False)
    for launch in (cached.get("upcoming", []) or []) + (cached.get("previous", []) or []):
        if launch.get("id") == launch_id:
            leftover = launch.get("all_data")
            if leftover:
                return leftover, True
            break
    details = fetch_launch_details(launch_id)
    if details and r:
        _remember_raw_launch(launch_id, details, ttl=RAW_LAUNCH_LIVE_TTL)
    return details, False


def _strip_heavy_launch_fields(data, persist_key=None):
    """Drop leftover raw LL blobs / extra trajectories from a list payload."""
    if not isinstance(data, dict):
        return False
    changed = False
    upcoming_count = len(data.get("upcoming") or [])
    for bucket in ("upcoming", "previous"):
        launches = data.get(bucket) or []
        for idx, launch in enumerate(launches):
            if not isinstance(launch, dict):
                continue
            for field in HEAVY_LAUNCH_FIELDS:
                if field in launch:
                    launch.pop(field, None)
                    changed = True
            if launch.get("trajectory_data") and not _keep_list_trajectory(bucket, idx, upcoming_count):
                launch.pop("trajectory_data", None)
                changed = True
    if changed and persist_key:
        set_cached_data(persist_key, data)
    return changed


def _sanitize_launch_list_cache(data, persist=False):
    """Move inline all_data into the side store and keep the list cache slim."""
    if not isinstance(data, dict):
        return False
    changed = False
    for bucket in ("upcoming", "previous"):
        for launch in data.get(bucket) or []:
            if not isinstance(launch, dict):
                continue
            raw = launch.pop("all_data", None)
            if raw is not None:
                _store_raw_launch(launch.get("id"), raw)
                changed = True
    if _strip_heavy_launch_fields(data):
        changed = True
    if changed and persist:
        set_cached_data(LAUNCHES_CACHE_KEY, data)
    return changed


def _hydrate_launch_payload(data):
    """Copy a slim list and reattach all_data. Does not mutate the hot cache."""
    if not isinstance(data, dict):
        return {"upcoming": [], "previous": [], "last_updated": None}
    out = {
        "upcoming": [],
        "previous": [],
        "last_updated": data.get("last_updated"),
    }
    for bucket in ("upcoming", "previous"):
        for launch in data.get(bucket) or []:
            if not isinstance(launch, dict):
                out[bucket].append(launch)
                continue
            item = dict(launch)
            raw = item.get("all_data")
            if raw is None:
                raw = _get_raw_launch(item.get("id"))
            if raw is not None:
                item["all_data"] = raw
            out[bucket].append(item)
    return out


def _remember_launches(data):
    _launches_mem["data"] = data
    _launches_mem["at"] = time.time()
    _launches_mem["retry_at"] = 0.0
    return data


class CacheUnavailable(Exception):
    """A list cache could not be read and this process holds no copy of it."""


def _cache_unavailable_response(what):
    return HTTPException(
        status_code=503,
        detail=f"{what} temporarily unavailable",
        headers={"Retry-After": CACHE_UNAVAILABLE_RETRY_AFTER},
    )


def _set_weather_loc(location, data, ttl=WEATHER_CACHE_TTL):
    _local_weather_store[location] = (data, time.time() + ttl)
    if r:
        try:
            r.setex(f"weather_cache_v2_{location}", ttl, json.dumps(data))
        except Exception:
            pass


def _read_weather_loc(location):
    if r:
        try:
            cached = r.get(f"weather_cache_v2_{location}")
            if cached:
                return _finalize_weather(json.loads(cached))
        except Exception:
            pass
    entry = _local_weather_store.get(location)
    if entry and entry[1] > time.time():
        return entry[0]
    return None


def _assemble_weather_all():
    weather_results = {}
    timestamps = []
    for loc in WEATHER_LOCATIONS:
        data = _read_weather_loc(loc)
        if not data:
            continue
        weather_results[loc] = data
        if data.get("last_updated"):
            timestamps.append(_utc_isoformat(data.get("last_updated")))
    if not weather_results:
        return None
    return {
        "weather": weather_results,
        "last_updated": min(timestamps) if timestamps else None,
    }


def _utc_isoformat(value=_UTC_NOW):
    """Return a UTC ISO-8601 timestamp without fractional seconds."""
    if value is _UTC_NOW:
        dt = datetime.now(timezone.utc)
    elif value is None:
        return None
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except Exception:
            return value
    else:
        return value

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _coerce_weather_numbers(value):
    """Recursively convert weather numeric values to floats for Swift decoding."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {k: _coerce_weather_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce_weather_numbers(v) for v in value]
    return value

# Canonical dashboard sites. Hardware/settings stay on-device; this API
# serves weather, launches, narratives, and derived dashboard snapshots.
DASHBOARD_LOCATIONS = {
    'Starbase': {
        'lat': 25.9975,
        'lon': -97.1566,
        'timezone': 'America/Chicago',
        'metar_stations': ['KBRO', 'KHRL', 'KMFE'],
        'radar_url': 'https://embed.windy.com/embed2.html?lat=25.7975&lon=-95.1566&zoom=8&level=surface&overlay=radar&menu=&message=true&marker=&calendar=&pressure=&type=map&location=coordinates&detail=&detailLat=25.9975&detailLon=-96.1566&metricWind=mph&metricTemp=%C2%B0F',
    },
    'Vandy': {
        'lat': 34.632,
        'lon': -120.611,
        'timezone': 'America/Los_Angeles',
        'metar_stations': ['KVBG', 'KLPC', 'KSMX'],
        'radar_url': 'https://embed.windy.com/embed2.html?lat=34.432&lon=-118.611&zoom=8&level=surface&overlay=radar&menu=&message=true&marker=&calendar=&pressure=&type=map&location=coordinates&detail=&detailLat=34.632&detailLon=-119.611&metricWind=mph&metricTemp=%C2%B0F',
    },
    'Cape': {
        'lat': 28.392,
        'lon': -80.605,
        'timezone': 'America/New_York',
        'metar_stations': ['KXMR', 'KTTS', 'KCOF', 'KMLB'],
        'radar_url': 'https://embed.windy.com/embed2.html?lat=28.192&lon=-78.605&zoom=8&level=surface&overlay=radar&menu=&message=true&marker=&calendar=&pressure=&type=map&location=coordinates&detail=&detailLat=28.392&detailLon=-79.605&metricWind=mph&metricTemp=%C2%B0F',
    },
    'Hawthorne': {
        'lat': 33.916,
        'lon': -118.352,
        'timezone': 'America/Los_Angeles',
        'metar_stations': ['KHHR', 'KLAX', 'KSMO'],
        'radar_url': 'https://embed.windy.com/embed2.html?lat=33.716&lon=-116.352&zoom=8&level=surface&overlay=radar&menu=&message=true&marker=&calendar=&pressure=&type=map&location=coordinates&detail=&detailLat=33.916&detailLon=-117.352&metricWind=mph&metricTemp=%C2%B0F',
    },
    'Bastrop': {
        'lat': 30.1105,
        'lon': -97.3151,
        'timezone': 'America/Chicago',
        'metar_stations': ['KAUS', 'KEDC', 'KHYI'],
        'radar_url': 'https://embed.windy.com/embed2.html?lat=29.9105&lon=-95.3151&zoom=8&level=surface&overlay=radar&menu=&message=true&marker=&calendar=&pressure=&type=map&location=coordinates&detail=&detailLat=30.1105&detailLon=-96.3151&metricWind=mph&metricTemp=%C2%B0F',
    },
}

METAR_STATIONS = {name: loc['metar_stations'] for name, loc in DASHBOARD_LOCATIONS.items()}
LOCATION_COORDS = {name: {'lat': loc['lat'], 'lon': loc['lon']} for name, loc in DASHBOARD_LOCATIONS.items()}
WEATHER_LOCATIONS = list(DASHBOARD_LOCATIONS.keys())
T_PLUS_ACTIVE_WINDOW_SECONDS = 45 * 60
HISTORY_LIMIT = 43200  # 30 days at 1 minute intervals
SEEDING_STATUS_KEY = "seeding_status_v2"
SEEDING_STOP_SIGNAL_KEY = "seeding_stop_signal_v2"
_last_snapshot_time = 0


# Trajectory Helpers and Cache
class Profiler:
    def mark(self, msg):
        print(f"[PROFILER] {msg}")


class Logger:
    def info(self, msg):
        print(f"[INFO] {msg}")

    def warning(self, msg):
        print(f"[WARNING] {msg}")


profiler = Profiler()
logger = Logger()

_TRAJECTORY_DATA_CACHE = None
TRAJECTORY_CACHE_FILE = "trajectory_cache.json"
# Bump when the trajectory model changes; older entries are dropped on load.
TRAJECTORY_CACHE_VERSION = 'v264-azimuth'
# One small Redis key per trajectory, with a TTL. The previous design kept every
# trajectory ever computed in one ever-growing, never-expiring blob
# (``trajectory_cache_v2``), which filled the 25 MB Heroku Redis.
TRAJECTORY_REDIS_PREFIX = "trajectory_cache_v3:"
TRAJECTORY_LEGACY_REDIS_KEY = "trajectory_cache_v2"
TRAJECTORY_CACHE_TTL = 14 * 24 * 3600
TRAJECTORY_LOCAL_MAX = 32  # in-process / disk entries kept per dyno
# Redis is noeviction. Optional cache writes (trajectories) are skipped unless
# this much room stays free, so the Starlink GP catalog, its pre-rendered body
# and the shared stamp can always be written.
# The largest critical write (Starlink pre-rendered body, ~1.8 MB) needs about
# twice its size free at once (request buffer + new value): ~3.7 MB.
REDIS_CRITICAL_RESERVE_BYTES = int(
    os.getenv("REDIS_CRITICAL_RESERVE_BYTES", str(int(4.5 * 1024 * 1024)))
)
REDIS_MEMORY_PROBE_SEC = 15
_redis_memory_probe = {"at": 0.0, "used": None, "max": None}
_redis_memory_probe_lock = threading.Lock()
_trajectory_legacy_checked = False


def _redis_memory_snapshot(force: bool = False):
    """(used_memory, maxmemory) from INFO memory, cached for a few seconds."""
    if not r:
        return None, None
    now = time.monotonic()
    with _redis_memory_probe_lock:
        if not force and _redis_memory_probe["at"] and (
            now - _redis_memory_probe["at"] < REDIS_MEMORY_PROBE_SEC
        ):
            return _redis_memory_probe["used"], _redis_memory_probe["max"]
    try:
        info = r.info("memory")
        used = int(info.get("used_memory") or 0)
        maxmem = int(info.get("maxmemory") or 0)
    except Exception as e:
        print(f"Redis memory probe failed: {e}")
        return None, None
    with _redis_memory_probe_lock:
        _redis_memory_probe.update({"at": now, "used": used, "max": maxmem})
    return used, maxmem


def _redis_has_room(nbytes: int) -> bool:
    """True when an optional write of ``nbytes`` leaves the critical reserve.

    The write needs room for the request buffer and the new value at once, so
    the size counts twice. Unknown limits (no maxmemory, probe failure) allow
    the write, matching the old behavior.
    """
    if not r:
        return False
    used, maxmem = _redis_memory_snapshot()
    if not used or not maxmem:
        return True
    return used + 2 * int(nbytes) + REDIS_CRITICAL_RESERVE_BYTES <= maxmem


def _trajectory_redis_key(cache_key: str) -> str:
    digest = hashlib.sha1(str(cache_key).encode("utf-8")).hexdigest()[:24]
    return f"{TRAJECTORY_REDIS_PREFIX}{digest}"


def _prune_trajectory_cache(data, version=None):
    """Keep only current-model entries, newest last, capped in size."""
    if not isinstance(data, dict):
        return {}
    prefix = f"{version or TRAJECTORY_CACHE_VERSION}:"
    kept = [(k, v) for k, v in data.items() if str(k).startswith(prefix) and isinstance(v, dict)]
    if len(kept) > TRAJECTORY_LOCAL_MAX:
        kept = kept[-TRAJECTORY_LOCAL_MAX:]
    return dict(kept)


def _load_trajectory_entry(cache_key):
    """One trajectory from the shared Redis store, or None."""
    if not r:
        return None
    cached = get_cached_data(_trajectory_redis_key(cache_key))
    if isinstance(cached, dict) and cached.get("cache_key") == cache_key:
        entry = cached.get("entry")
        if isinstance(entry, dict):
            return entry
    return None


def _save_trajectory_entry(cache_key, entry) -> bool:
    """Store one trajectory with a TTL, only if Redis keeps its reserve."""
    if not r or not isinstance(entry, dict):
        return False
    try:
        encoded = _encode_for_cache({"cache_key": cache_key, "entry": entry})
    except Exception as e:
        print(f"Trajectory cache encode failed: {e}")
        return False
    if not _redis_has_room(len(encoded)):
        print(
            "Trajectory cache write skipped: Redis reserve for satellite "
            f"catalogs ({len(encoded)} bytes)"
        )
        return False
    try:
        r.setex(_trajectory_redis_key(cache_key), TRAJECTORY_CACHE_TTL, encoded)
        return True
    except Exception as e:
        print(f"Redis write error for trajectory cache: {e}")
        return False


def _migrate_legacy_trajectory_cache():
    """Move current-model entries out of the old single blob, then delete it.

    The legacy key is no longer read or written by this code. Its stale
    model versions are dropped. Runs once per process.
    """
    global _trajectory_legacy_checked
    if _trajectory_legacy_checked or not r:
        return {}
    _trajectory_legacy_checked = True
    try:
        if not r.exists(TRAJECTORY_LEGACY_REDIS_KEY):
            return {}
    except Exception:
        return {}
    legacy = get_cached_data(TRAJECTORY_LEGACY_REDIS_KEY)
    try:
        # Free the space before writing the per-entry keys.
        r.delete(TRAJECTORY_LEGACY_REDIS_KEY)
        print("Removed legacy trajectory_cache_v2 blob from Redis")
        # The freed space must count before the per-entry writes below.
        _redis_memory_snapshot(force=True)
    except Exception as e:
        print(f"Legacy trajectory cache delete failed: {e}")
        return {}
    kept = _prune_trajectory_cache(legacy)
    for key, entry in kept.items():
        _save_trajectory_entry(key, entry)
    return kept


def load_cache_from_file(filename):
    """Load this dyno's trajectory cache from disk (current model only).

    Shared copies live in per-trajectory Redis keys and are read on demand
    by ``_load_trajectory_entry``.
    """
    data = {}
    if os.path.exists(filename):
        try:
            with open(filename, 'r') as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except Exception as e:
            print(f"Error loading cache file: {e}")
    legacy = _migrate_legacy_trajectory_cache()
    for key, entry in legacy.items():
        data.setdefault(key, entry)
    return {"data": _prune_trajectory_cache(data)}


def save_cache_to_file(filename, data, updated_at=None):
    """Save this dyno's (pruned) trajectory cache to the local file.

    Redis is written per entry by ``_save_trajectory_entry``.
    """
    try:
        with open(filename, 'w') as f:
            json.dump(_prune_trajectory_cache(data), f)
    except Exception as e:
        print(f"Error saving cache file: {e}")


# ── Orbital-mechanics physical constants ──────────────────────────────────────
_EARTH_RADIUS_KM = 6371.0          # mean Earth radius, km
_GM_KM3_S2 = 3.986004418e5         # Earth gravitational parameter, km³/s²
_J2 = 1.08263e-3                   # Earth oblateness coefficient
# Use the sidereal year (365.25636 d) — the correct period for J2 RAAN precession
_N_SUN_RAD_S = 2 * math.pi / (365.25636 * 24 * 3600)  # Earth mean motion around Sun, rad/s
_EARTH_SIDEREAL_DAY_S = 86164.1    # sidereal rotation period, s
# Pre-computed orbital circumference at Earth's surface (km); used for landing-range fractions
_EARTH_CIRCUMFERENCE_KM = 2 * math.pi * _EARTH_RADIUS_KM


# Orbit-family helpers live in trajectory_model so the dashboard's copy of
# that file draws the same orbits.
_compute_sso_inclination_deg = tm.sso_inclination_deg
compute_orbital_period_min = tm.orbital_period_min
compute_orbit_radius = tm.orbit_radius


def _ang_dist_deg(p1, p2):
    """Calculate angular distance between two points in degrees."""
    lat1, lon1 = math.radians(p1['lat']), math.radians(p1['lon'])
    lat2, lon2 = math.radians(p2['lat']), math.radians(p2['lon'])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(1e-12, 1 - a)))
    return math.degrees(c)


def get_destination_point(lat, lon, distance_km, bearing_deg):
    """Calculate destination point given start point, distance, and bearing."""
    R = 6371.0
    brng = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    lat2 = math.asin(math.sin(lat1) * math.cos(distance_km / R) +
                     math.cos(lat1) * math.sin(distance_km / R) * math.cos(brng))
    lon2 = lon1 + math.atan2(math.sin(brng) * math.sin(distance_km / R) * math.cos(lat1),
                             math.cos(distance_km / R) - math.sin(lat1) * math.sin(lat2))
    return {'lat': math.degrees(lat2), 'lon': (math.degrees(lon2) + 180) % 360 - 180}


# Surveyed Launch Library coordinates for Starbase OLP-2 (Boca Chica).
# Unknown pad names must not fall through to LC-39A.
STARBASE_LAUNCH_SITE = {'lat': 25.99677, 'lon': -97.15799, 'name': 'Starbase, TX'}
_LC39A_LAUNCH_SITE = {'lat': 28.6084, 'lon': -80.6043, 'name': 'Cape Canaveral, FL'}
_LC40_LAUNCH_SITE = {'lat': 28.5619, 'lon': -80.5773, 'name': 'Cape Canaveral, FL'}
_SLC4E_LAUNCH_SITE = {'lat': 34.6321, 'lon': -120.6107, 'name': 'Vandenberg, CA'}

# Case-insensitive substrings. Starbase aliases are first so OLP-2 / Boca Chica
# never match a later Cape key. Longer phrases sit beside the shorter prefixes.
_PAD_SITE_ALIASES = (
    (
        (
            'orbital launch pad 2',
            'orbital launch pad',
            'orbital launch mount',
            'olp-2',
            'olp 2',
            'olp-',
            'olp ',
            'olm-2',
            'olm 2',
            'olm-',
            'olm ',
            'boca chica',
            'boca',
            'starbase',
        ),
        STARBASE_LAUNCH_SITE,
    ),
    (
        ('launch complex 39a', 'lc-39a', 'pad 39a'),
        _LC39A_LAUNCH_SITE,
    ),
    (
        ('launch complex 40', 'slc-40', 'lc-40'),
        _LC40_LAUNCH_SITE,
    ),
    (
        ('space launch complex 4e', 'launch complex 4e', 'slc-4e'),
        _SLC4E_LAUNCH_SITE,
    ),
)

_SITE_MISMATCH_DEG = 0.2


def _finite_coord(value):
    """Parse a pad coordinate from LL (float or string). Invalid values are None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _usable_pad_coords(lat, lon):
    if lat is None or lon is None:
        return False
    if abs(lat) > 90 or abs(lon) > 180:
        return False
    # Launch Library uses 0,0 when a pad has not been surveyed.
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return False
    return True


def _name_from_coords(lat, lon):
    """Canonical site name when coordinates fall on a known SpaceX complex."""
    if 25.8 <= lat <= 26.3 and -97.5 <= lon <= -96.8:
        return STARBASE_LAUNCH_SITE['name']
    if 28.3 <= lat <= 28.8 and -80.9 <= lon <= -80.4:
        return _LC39A_LAUNCH_SITE['name']
    if 34.4 <= lat <= 34.9 and -120.9 <= lon <= -120.4:
        return _SLC4E_LAUNCH_SITE['name']
    return None


def _match_known_pad(text):
    lowered = (text or '').lower()
    if not lowered.strip():
        return None
    for aliases, site in _PAD_SITE_ALIASES:
        if any(alias in lowered for alias in aliases):
            return site
    return None


def _site_cache_key(site):
    return f"{site['name']}:{float(site['lat']):.5f}:{float(site['lon']):.5f}"


def resolve_launch_site(pad, latitude=None, longitude=None, location_name=None):
    """Resolve a launch site from a pad name and optional upstream coordinates.

    Real pad latitude/longitude win over hardcoded defaults. OLP-2,
    "Orbital Launch Pad 2", and Boca Chica aliases map to Starbase, TX.
    An unknown pad is left unresolved instead of being treated as LC-39A.
    """
    pad_name = ''
    if isinstance(pad, dict):
        pad_name = pad.get('name') or ''
        if latitude is None:
            latitude = pad.get('latitude')
        if longitude is None:
            longitude = pad.get('longitude')
        loc = pad.get('location')
        if location_name is None and isinstance(loc, dict):
            location_name = loc.get('name')
    elif pad:
        pad_name = str(pad)

    known = _match_known_pad(f"{pad_name} {location_name or ''}")
    lat = _finite_coord(latitude)
    lon = _finite_coord(longitude)
    if _usable_pad_coords(lat, lon):
        prox_name = _name_from_coords(lat, lon)
        if known and (prox_name is None or prox_name == known['name']):
            name = known['name']
        elif prox_name:
            name = prox_name
        elif location_name:
            name = location_name
        elif known:
            name = known['name']
        else:
            name = 'Unknown'
        site = {'lat': lat, 'lon': lon, 'name': name}
        return site, _site_cache_key(site)

    if known:
        site = {'lat': known['lat'], 'lon': known['lon'], 'name': known['name']}
        return site, _site_cache_key(site)

    logger.info(f"Unknown pad {pad_name!r}; not defaulting to LC-39A")
    return None, None


def _pad_fields_from_launch(launch):
    """Pad name plus coordinates, preferring fields kept on the slim launch."""
    if not isinstance(launch, dict):
        return '', None, None, None
    pad = launch.get('pad') or ''
    if isinstance(pad, dict):
        pad_name = pad.get('name') or ''
        latitude = pad.get('latitude')
        longitude = pad.get('longitude')
        loc = pad.get('location')
        location_name = loc.get('name') if isinstance(loc, dict) else None
    else:
        pad_name = str(pad) if pad else ''
        latitude = launch.get('pad_latitude')
        longitude = launch.get('pad_longitude')
        location_name = launch.get('pad_location')
    raw = launch.get('all_data')
    raw_pad = raw.get('pad') if isinstance(raw, dict) else None
    if isinstance(raw_pad, dict):
        if not pad_name:
            pad_name = raw_pad.get('name') or ''
        if latitude is None:
            latitude = raw_pad.get('latitude')
        if longitude is None:
            longitude = raw_pad.get('longitude')
        if not location_name and isinstance(raw_pad.get('location'), dict):
            location_name = raw_pad['location'].get('name')
    return pad_name, latitude, longitude, location_name


def _coords_far(point, expected):
    if not isinstance(point, dict) or not isinstance(expected, dict):
        return False
    try:
        dlat = abs(float(point.get('lat')) - float(expected.get('lat')))
        dlon = abs(float(point.get('lon')) - float(expected.get('lon')))
    except (TypeError, ValueError):
        return False
    return dlat > _SITE_MISMATCH_DEG or dlon > _SITE_MISMATCH_DEG


# Droneship downranges in Launch Library are hundreds of kilometres.
# Sub-30 km figures are the landing pad's offset from the launch pad, not how
# far the booster flew.
_ASDS_DOWNRANGE_MIN_KM = tm.ASDS_DOWNRANGE_MIN_KM
_BOOSTER_TRACK_KINDS = (None, "along_track_return", "along_track_downrange")


def _distance_km(a, b):
    """Great-circle distance in kilometres."""
    return _ang_dist_deg(a, b) * (_EARTH_CIRCUMFERENCE_KM / 360.0)


def _mission_blob(launch, orbit_label=""):
    parts = []
    if isinstance(launch, dict):
        for key in ("mission", "name", "description"):
            value = launch.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value)
    if isinstance(orbit_label, str) and orbit_label.strip():
        parts.append(orbit_label)
    return " ".join(parts)


def _select_stage_landing(launcher_stage):
    """Pick the recovery Launch Library actually located.

    Fixed pads (LZ-1, LZ-2, LZ-4, LZ-40) include latitude and longitude.
    Droneships usually include a downrange distance and null coordinates.
    An expended stage is skipped when another stage is recovered.
    """
    parsed = []
    if not isinstance(launcher_stage, list):
        return {}
    for stage in launcher_stage:
        if not isinstance(stage, dict):
            continue
        landing = stage.get("landing")
        if not isinstance(landing, dict):
            continue
        loc = landing.get("landing_location")
        if not isinstance(loc, dict):
            alt = landing.get("location")
            loc = alt if isinstance(alt, dict) else {}
        raw_type = landing.get("type")
        ltype = raw_type.get("name") if isinstance(raw_type, dict) else None
        lat = _finite_coord(loc.get("latitude")) if loc else None
        lon = _finite_coord(loc.get("longitude")) if loc else None
        if not _usable_pad_coords(lat, lon):
            lat, lon = None, None
        down = _finite_coord(landing.get("downrange_distance"))
        if down is not None and down < 0:
            down = None
        parsed.append({
            "landing_type": ltype,
            "landing_location": loc.get("name") if loc else None,
            "landing_latitude": lat,
            "landing_longitude": lon,
            "landing_downrange_km": down,
        })

    def recoverable(item):
        name = (item.get("landing_type") or "").lower()
        return bool(name) and "expend" not in name

    with_coords = [
        item for item in parsed
        if recoverable(item) and item["landing_latitude"] is not None
    ]
    if with_coords:
        return with_coords[0]
    with_range = [
        item for item in parsed
        if recoverable(item)
        and item["landing_downrange_km"] is not None
        and item["landing_downrange_km"] >= _ASDS_DOWNRANGE_MIN_KM
    ]
    if with_range:
        return with_range[0]
    recovered = [item for item in parsed if recoverable(item)]
    if recovered:
        return recovered[0]
    return parsed[0] if parsed else {}


def _landing_numbers(launch):
    """Parsed landing latitude, longitude, and downrange kilometres."""
    if not isinstance(launch, dict):
        return None, None, None
    lat = _finite_coord(launch.get("landing_latitude"))
    lon = _finite_coord(launch.get("landing_longitude"))
    if not _usable_pad_coords(lat, lon):
        lat, lon = None, None
    down = _finite_coord(launch.get("landing_downrange_km"))
    if down is not None and down < 0:
        down = None
    return lat, lon, down


def _polyline_length_km(path):
    total = 0.0
    for start, end in zip(path, path[1:]):
        total += _distance_km(start, end)
    return total


def _parse_launch_net(value):
    """Launch NET as an aware UTC datetime, or None."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def get_launch_trajectory_data(upcoming_launches, previous_launches=None):
    """
    Get trajectory data for the next upcoming launch or a specific launch.
    If upcoming_launches is a dict, treat it as a single launch object.
    If upcoming_launches is a list, use the first item (existing behavior).
    Standalone version of Backend.get_launch_trajectory.
    """
    profiler.mark("get_launch_trajectory_data Start")
    logger.info("get_launch_trajectory_data called")

    # Handle single launch object (dict) vs list of launches
    if isinstance(upcoming_launches, dict):
        # Single launch object
        display_launches = [upcoming_launches]
    else:
        # List of launches (existing behavior)
        display_launches = upcoming_launches
        if not display_launches:
            logger.info("No upcoming launches, trying recent launches")
            if previous_launches:
                recent_launches = previous_launches[:5]
                if recent_launches:
                    display_launches = [{
                        'mission': launch.get('mission', 'Unknown'),
                        'pad': launch.get('pad', 'Cape Canaveral'),
                        'orbit': launch.get('orbit', 'LEO'),
                        'net': launch.get('net', ''),
                        'landing_type': launch.get('landing_type'),
                        'landing_location': launch.get('landing_location')
                    } for launch in recent_launches]
                    logger.info(f"Using {len(display_launches)} recent launches for demo")

    if not display_launches:
        logger.info("No launches available at all")
        return None

    next_launch = display_launches[0]
    mission_name = next_launch.get('mission', 'Unknown')
    pad, pad_latitude, pad_longitude, pad_location = _pad_fields_from_launch(next_launch)
    orbit = next_launch.get('orbit', '')
    logger.info(f"Next launch: {mission_name} from {pad}")

    # Upstream LL pad coordinates win. OLP-2 / Boca Chica map to Starbase.
    # Unknown pads are not assigned LC-39A.
    launch_site, matched_site_key = resolve_launch_site(
        pad,
        latitude=pad_latitude,
        longitude=pad_longitude,
        location_name=pad_location,
    )
    if not launch_site:
        return None

    # Azimuth, most trusted first: hazard areas the range has published for
    # this launch, an inclination stated in the launch text, the public shell
    # or programme the payload belongs to, then the orbit family.
    name_text = " ".join(
        str(next_launch.get(key) or "") for key in ("mission", "name")
    )
    landing_type = next_launch.get('landing_type')
    landing_loc = next_launch.get('landing_location')
    landing_lat, landing_lon, landing_downrange_km = _landing_numbers(next_launch)
    net_dt = _parse_launch_net(next_launch.get('net'))
    notices = None
    if net_dt is not None:
        try:
            notices = launch_hazards.notices(background=_background_enabled)
        except Exception as e:
            logger.warning(f"Hazard notices unavailable: {e}")
    plan = tm.flight_plan(
        launch_site,
        name_text=name_text,
        full_text=_mission_blob(next_launch, orbit),
        orbit_label=orbit,
        rocket_text=str(next_launch.get('rocket') or ''),
        landing_type=landing_type,
        net=net_dt,
        notices=notices,
    )
    normalized_orbit = plan['family']
    azimuth = plan['azimuth_deg']
    inclination_source = plan['source']
    vehicle_key = plan['vehicle_key']
    assumed_incl = plan['target_inclination_deg']
    if plan['hazard']:
        logger.info(
            f"Launch azimuth {azimuth:.1f}° from {plan['hazard']['areas']} published hazard "
            f"areas (rms {plan['hazard']['rms_km']:.0f} km) for {mission_name}"
        )

    ORBIT_CACHE_VERSION = TRAJECTORY_CACHE_VERSION
    coord_key = (
        f"{landing_lat:.4f},{landing_lon:.4f}" if landing_lat is not None else "none"
    )
    down_key = "none" if landing_downrange_km is None else f"{landing_downrange_km:.1f}"
    cache_key = (
        f"{ORBIT_CACHE_VERSION}:{matched_site_key}:{normalized_orbit}:{vehicle_key}:"
        f"{azimuth:.1f}:{inclination_source}:{landing_type}:{landing_loc}:{coord_key}:{down_key}"
    )

    global _TRAJECTORY_DATA_CACHE
    if _TRAJECTORY_DATA_CACHE is None:
        logger.info("Loading trajectory cache from disk...")
        cache_loaded = load_cache_from_file(TRAJECTORY_CACHE_FILE)
        if cache_loaded and isinstance(cache_loaded.get('data'), dict):
            _TRAJECTORY_DATA_CACHE = cache_loaded['data']
        else:
            # Handle direct dictionary without 'data' wrapper if it exists
            _TRAJECTORY_DATA_CACHE = cache_loaded if isinstance(cache_loaded, dict) else {}

    if cache_key not in _TRAJECTORY_DATA_CACHE:
        shared = _load_trajectory_entry(cache_key)
        if isinstance(shared, dict):
            _TRAJECTORY_DATA_CACHE[cache_key] = shared

    if cache_key in _TRAJECTORY_DATA_CACHE:
        cached = _TRAJECTORY_DATA_CACHE[cache_key]
        logger.info(f"Trajectory in-memory cache hit for {cache_key}")
        return {
            'launch_site': cached.get('launch_site', launch_site),
            'trajectory': cached.get('trajectory', []),
            'booster_trajectory': cached.get('booster_trajectory', []),
            'sep_idx': cached.get('sep_idx'),
            'orbit_path': cached.get('orbit_path', []),
            'orbit': orbit or cached.get('orbit', normalized_orbit),
            'mission': mission_name,
            'pad': pad,
            'landing_type': landing_type,
            'landing_location': cached.get('landing_location', next_launch.get('landing_location')),
            'landing_site': cached.get('landing_site'),
            'landing_downrange_km': cached.get('landing_downrange_km', landing_downrange_km),
            'booster_ground_track': cached.get('booster_ground_track'),
            'inclination_deg': cached.get('inclination_deg', assumed_incl),
            'inclination_source': cached.get('inclination_source', inclination_source),
            'launch_azimuth_deg': cached.get('launch_azimuth_deg', azimuth),
        }

    traj_cache = _TRAJECTORY_DATA_CACHE
    logger.info(f"Trajectory cache miss for {cache_key}; generating new trajectory")

    # The ascent is a constant-heading leg from the pad to engine cutoff, with
    # distance and altitude following a Falcon-class burn. The orbit path is
    # one revolution from the cutoff state with the Earth turning under it, so
    # its two ends are one ground-track step apart.
    flight = tm.build_flight(
        launch_site, azimuth,
        orbit_r=plan['orbit_r'],
        period_min=plan['period_min'],
        orbital=plan['orbital'],
        vehicle_key=vehicle_key,
    )
    trajectory = flight['trajectory']
    orbit_path = flight['orbit_path']
    achieved_incl = flight['inclination_deg']

    # Booster polyline lies on the same ground line as the ascent. RTLS
    # carries on a short way past staging, then comes back to the published
    # landing coordinate. ASDS continues to the published downrange. Both
    # follow a ballistic arc. No side bulge, and no pad-to-pad stub.
    landing_site = None
    if landing_lat is not None:
        landing_site = {
            'lat': landing_lat,
            'lon': landing_lon,
            'name': next_launch.get('landing_location') or '',
        }
    booster_trajectory = []
    booster_ground_track = None
    sep_idx = None
    try:
        booster_trajectory, booster_ground_track = tm.booster_for(
            flight, plan, landing_type,
            landing_site=landing_site, downrange_km=landing_downrange_km,
        )
        if booster_trajectory:
            sep_idx = 0
            logger.info(f"Booster leg {booster_ground_track} from {flight['meco_km']:.0f} km downrange")
        else:
            logger.info("No published booster ground range; omitting booster track")
    except Exception as e:
        logger.warning(f"Booster trajectory generation failed: {e}")
        booster_trajectory = []
        booster_ground_track = None
        sep_idx = None

    result = {
        'launch_site': launch_site,
        'trajectory': trajectory,
        'booster_trajectory': booster_trajectory,
        'booster_ground_track': booster_ground_track,
        'sep_idx': sep_idx,
        'orbit_path': orbit_path,
        'orbit': orbit,
        'mission': mission_name,
        'pad': pad,
        'landing_type': landing_type,
        'landing_location': next_launch.get('landing_location'),
        'landing_site': landing_site,
        'landing_downrange_km': landing_downrange_km,
        'inclination_deg': achieved_incl,
        'inclination_source': inclination_source,
        'launch_azimuth_deg': azimuth,
    }

    # Persist to cache
    try:
        traj_cache[cache_key] = {
            'launch_site': launch_site,
            'trajectory': trajectory,
            'booster_trajectory': booster_trajectory,
            'sep_idx': sep_idx,
            'orbit_path': orbit_path,
            'orbit': normalized_orbit,
            'inclination_deg': achieved_incl,
            'inclination_source': inclination_source,
            'launch_azimuth_deg': azimuth,
            'landing_type': landing_type,
            'landing_location': next_launch.get('landing_location'),
            'landing_site': landing_site,
            'landing_downrange_km': landing_downrange_km,
            'booster_ground_track': booster_ground_track,
            'model': tm.MODEL_VERSION
        }
        pruned = _prune_trajectory_cache(traj_cache, version=ORBIT_CACHE_VERSION)
        for stale_key in [k for k in list(traj_cache) if k not in pruned]:
            traj_cache.pop(stale_key, None)
        _save_trajectory_entry(cache_key, traj_cache.get(cache_key))
        save_cache_to_file(TRAJECTORY_CACHE_FILE, traj_cache, datetime.now(pytz.utc))
    except Exception as e:
        logger.warning(f"Failed to save trajectory cache: {e}")

    return result


_local_seeding_status = {"is_running": False, "last_status": "Idle", "total_pulled": 0, "oldest_launch": None}
_stop_seeding_requested = False


def update_seeding_status(is_running, last_status, total_pulled=0, oldest_launch=None):
    """Update the seeding status in Redis and memory."""
    global _local_seeding_status
    status = {
        "is_running": is_running,
        "last_status": last_status,
        "total_pulled": total_pulled,
        "oldest_launch": oldest_launch,
        "updated_at": _utc_isoformat()
    }
    _local_seeding_status = status
    if r:
        try:
            r.set(SEEDING_STATUS_KEY, json.dumps(status))
        except Exception as e:
            print(f"Redis error in update_seeding_status: {e}")
    return status


def reset_stuck_seeding():
    """Reset seeding status if it's marked as running but the app just started."""
    if r:
        try:
            data = r.get(SEEDING_STATUS_KEY)
            if data:
                status = json.loads(data)
                if status.get("is_running"):
                    print("Detected stuck seeding status at startup. Resetting.")
                    update_seeding_status(False, "Interrupted (App Restart)", status.get("total_pulled", 0),
                                          status.get("oldest_launch"))
        except Exception as e:
            print(f"Error resetting stuck seeding: {e}")


# Counters are added up in memory and written to Redis every METRICS_FLUSH_SEC, so a
# request does not make two Redis round trips just to be counted.
METRICS_FLUSH_SEC = 10.0
_metric_pending = {}
_metric_pending_lock = threading.Lock()
_metric_last_flush = 0.0


def increment_metric(field):
    """Count one event. Redis sees it at the next flush; memory at once without Redis."""
    global _metric_last_flush
    if not r:
        if field in _local_metrics:
            _local_metrics[field] += 1
        return
    now = time.time()
    with _metric_pending_lock:
        _metric_pending[field] = _metric_pending.get(field, 0) + 1
        due = now - _metric_last_flush >= METRICS_FLUSH_SEC
        if due:
            _metric_last_flush = now
    if due:
        flush_metrics()


def flush_metrics():
    """Write the buffered counters to Redis. Counts are kept for the next try on failure."""
    global _metric_last_flush
    if not r:
        return
    with _metric_pending_lock:
        batch = dict(_metric_pending)
        _metric_pending.clear()
        _metric_last_flush = time.time()
    written = set()
    try:
        for field, amount in batch.items():
            r.hincrby(METRICS_KEY, field, amount)
            written.add(field)
    except Exception as e:
        print(f"Redis error in flush_metrics: {e}")
        with _metric_pending_lock:
            for field, amount in batch.items():
                if field not in written:
                    _metric_pending[field] = _metric_pending.get(field, 0) + amount


def record_snapshot():
    """Record a snapshot of current metrics for historical tracking."""
    global _last_snapshot_time
    now = datetime.now(timezone.utc).timestamp()
    if now - _last_snapshot_time < 55:  # Throttle to ~1m
        return
    _last_snapshot_time = now

    current_metrics = get_metrics(include_history=False)
    snapshot = {
        "timestamp": _utc_isoformat(),
        "data": current_metrics
    }

    if r:
        try:
            r.lpush(METRICS_HISTORY_KEY, json.dumps(snapshot))
            r.ltrim(METRICS_HISTORY_KEY, 0, HISTORY_LIMIT - 1)
        except Exception as e:
            print(f"Redis error in record_snapshot: {e}")

    _local_metrics_history.append(snapshot)
    if len(_local_metrics_history) > HISTORY_LIMIT:
        _local_metrics_history.pop(0)


@app.post("/reset_metrics")
def reset_app_metrics():
    """Endpoint to reset all metrics and history."""
    global _local_metrics, _local_metrics_history, _last_snapshot_time

    # Reset in-memory
    _local_metrics = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "api_calls": 0
    }
    _local_metrics_history = []
    _last_snapshot_time = 0

    # Reset Redis
    if r:
        try:
            r.delete(METRICS_KEY)
            r.delete(METRICS_HISTORY_KEY)
        except Exception as e:
            print(f"Redis error in reset_app_metrics: {e}")
            return {"status": "Error", "message": str(e)}

    return {"status": "Success", "message": "All metrics and history have been reset."}


# Snapshots are throttled to one per 55 s per process. Twice that rate plus a little
# is read so a second process recording snapshots cannot cut a range short; the time
# filter below drops whatever is older than the range.
_METRICS_RANGE_HOURS = {"1h": 1, "24h": 24, "7d": 7 * 24}


def _metrics_history_read_limit(range_type) -> int:
    hours = _METRICS_RANGE_HOURS.get(range_type)
    if hours is None:
        return HISTORY_LIMIT
    return min(HISTORY_LIMIT, hours * 132 + 20)


def get_metrics(include_history=True, range_type="1h"):
    """Retrieve metrics from Redis or memory."""
    current = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "api_calls": 0
    }

    if r:
        flush_metrics()
        try:
            data = r.hgetall(METRICS_KEY)
            if data:
                current = {k: int(v) for k, v in data.items()}
        except Exception as e:
            print(f"Redis error in get_metrics: {e}")
    else:
        current = _local_metrics.copy()

    if not include_history:
        return current

    history = []
    if r:
        try:
            # Newest first. Read only as far back as the range asks for: the whole
            # 30 day list is several megabytes and was pulled on every call.
            history_data = r.lrange(METRICS_HISTORY_KEY, 0, _metrics_history_read_limit(range_type) - 1)
            history = [json.loads(s) for s in history_data]
            history.reverse()  # Oldest first for charting
        except Exception as e:
            print(f"Redis error fetching history: {e}")
    else:
        history = _local_metrics_history.copy()

    # Filter by range
    now = datetime.now(timezone.utc)
    if range_type == "1h":
        start_time = now - timedelta(hours=1)
        history = [h for h in history if datetime.fromisoformat(h['timestamp'].replace('Z', '+00:00')) > start_time]
    elif range_type == "24h":
        start_time = now - timedelta(hours=24)
        history = [h for h in history if datetime.fromisoformat(h['timestamp'].replace('Z', '+00:00')) > start_time]
    elif range_type == "7d":
        start_time = now - timedelta(days=7)
        history = [h for h in history if datetime.fromisoformat(h['timestamp'].replace('Z', '+00:00')) > start_time]
    elif range_type == "30d":
        start_time = now - timedelta(days=30)
        history = [h for h in history if datetime.fromisoformat(h['timestamp'].replace('Z', '+00:00')) > start_time]

    # Calculate range-relative current stats if we have history
    range_stats = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "api_calls": 0
    }
    if history:
        first = history[0]['data']
        last = history[-1]['data']
        range_stats = {
            "total_requests": last.get('total_requests', 0) - first.get('total_requests', 0),
            "cache_hits": last.get('cache_hits', 0) - first.get('cache_hits', 0),
            "cache_misses": last.get('cache_misses', 0) - first.get('cache_misses', 0),
            "api_calls": last.get('api_calls', 0) - first.get('api_calls', 0)
        }

    # Calculate live hits/day BEFORE downsampling for better accuracy
    hits_per_day = 0
    if len(history) > 1:
        first_h = history[0]
        last_h = history[-1]
        try:
            t1 = datetime.fromisoformat(first_h['timestamp'].replace('Z', '+00:00'))
            t2 = datetime.fromisoformat(last_h['timestamp'].replace('Z', '+00:00'))
            duration_hours = (t2 - t1).total_seconds() / 3600
            if duration_hours > 0.1:  # At least 6 mins of data
                hits_diff = last_h['data']['total_requests'] - first_h['data']['total_requests']
                hits_per_day = (hits_diff / duration_hours) * 24
        except:
            pass

    # Downsample history for charting
    if range_type == "24h" and len(history) > 100:
        history = history[::15]  # ~15m intervals
    elif range_type == "7d" and len(history) > 200:
        history = history[::60]  # ~1h intervals
    elif range_type == "30d" and len(history) > 300:
        history = history[::240]  # ~4h intervals

    return {
        "current": current,
        "range_stats": range_stats,
        "history": history,
        "hits_per_day": round(hits_per_day, 1)
    }


def generate_narratives(existing_narratives=None):
    """Fetch launches and generate narratives using Grok, appending new ones only."""
    increment_metric("api_calls")
    current_time = datetime.now(timezone.utc)
    three_months_ago = current_time - timedelta(days=90)
    # Use v2.3.0
    url = (
        f"https://ll.thespacedevs.com/2.3.0/launches/previous/"
        f"?lsp__name=SpaceX"
        f"&net__gte={three_months_ago.strftime('%Y-%m-%d')}"
        f"&net__lte={current_time.strftime('%Y-%m-%d')}"
        f"&limit=5"
        f"&ordering=-net"
    )
    response = requests.get(url)
    if response.status_code != 200:
        raise ValueError(f"Failed to fetch launches: {response.status_code}")

    data = response.json().get('results', [])

    launches = []
    for launch in data:
        net_str = launch['net']
        # Handle cases where Z might be missing or other ISO formats
        try:
            net_dt = datetime.fromisoformat(net_str.replace('Z', '+00:00'))
        except ValueError:
            # Fallback if the format is slightly different
            net_dt = datetime.strptime(net_str, "%Y-%m-%dT%H:%M:%SZ")

        date_time = net_dt.strftime("%m/%d %H%M")

        mission = launch['name']
        pad = launch['pad']['name']
        rocket = launch['rocket']['configuration']['name']
        orbit = launch.get('mission', {}).get('orbit', {}).get('name', 'Unknown')
        status = launch['status']['name']

        launches.append({
            "date_time": date_time,
            "mission": mission,
            "pad": pad,
            "rocket": rocket,
            "orbit": orbit,
            "status": status
        })

    if not launches:
        return existing_narratives if existing_narratives else []

    # Identify new launches not in the current cache
    existing_keys = set()
    if existing_narratives:
        for narr in existing_narratives:
            # Extract "MM/DD HHMM" from the start of the narrative
            parts = narr.split(': ', 1)
            if parts:
                existing_keys.add(parts[0])

    new_launches = [l for l in launches if l['date_time'] not in existing_keys]

    if existing_narratives and not new_launches:
        print("No new launches found. Cache is up to date.")
        return existing_narratives

    # If we have existing narratives, only process the new ones to append
    # If no cache exists, process all fetched launches
    launches_to_process = new_launches if existing_narratives else launches

    launch_list = "\n".join([
        f"{l['date_time']}: {l['mission']} from {l['pad']}, {l['rocket']} to {l['orbit']}, status {l['status']}"
        for l in launches_to_process
    ])

    prompt = f"""Generate a list of short news like descriptions for these SpaceX launches:
{launch_list}

In the style of Cities Skylines notifications: kind of witty and dry. Factual, complete, somewhat technical - think Kerbal Space Program.

IMPORTANT: Return ONLY a Python list assignment and nothing else. Be extremely concise for each entry to avoid truncation. No conversational filler, no introductory text, no markdown formatting.

Examples:
- Falcon 9 hoists MTG-S1/Sentinel-4A to geosync from LC-39A; Ariane's loss is our nominal gain, booster recovered without drama.
- 500th Falcon 9 ignites with 27 Starlinks from SLC-40; B1067 clocks 29th flight, orbit insertion as predictable as gravity.
- Starship Flight 10 ignites from Starbase; hot-staging clean, ship splashes precisely in Indian Ocean, Super Heavy boosts back nominally.

Format each as: month/day HHMM: description

Output as a Python list assignment: launch_descriptions = [...]"""

    try:
        generated_text = call_grok(prompt, temperature=0.7, max_tokens=4000)
    except Exception as e:
        raise ValueError(f"Grok API call failed: {str(e)}")

    try:
        # Robust extraction: find all strings that match the pattern "month/day HHMM: description"
        new_descriptions = re.findall(r'["\'](\d{1,2}/\d{1,2} \d{4}: .*?)["\']', generated_text)

        if not new_descriptions:
            # Fallback for alternative formatting
            start_idx = generated_text.find('[')
            end_idx = generated_text.rfind(']') + 1
            if start_idx != -1 and end_idx > start_idx:
                try:
                    list_str = generated_text[start_idx:end_idx]
                    new_descriptions = ast.literal_eval(list_str)
                except:
                    pass

        if not new_descriptions:
            raise ValueError("No valid launch descriptions found in response")

        if not isinstance(new_descriptions, list) or not all(isinstance(d, str) for d in new_descriptions):
            raise ValueError("Parsed content is not a list of strings")

        print(f"Successfully generated {len(new_descriptions)} new narratives.")

        if existing_narratives:
            # Prepend new ones while preserving the full existing history.
            combined = new_descriptions + existing_narratives
            return combined

        return new_descriptions
    except Exception as e:
        raise ValueError(f"Failed to parse Grok response: {str(e)}")


def call_grok(prompt, temperature=0.7, max_tokens=4000, timeout=None):
    """Shared xAI Grok chat-completions path used by narratives and notify copy.

    ``timeout`` is a requests timeout (seconds or ``(connect, read)``).
    Narrative generation leaves it unset. Notify copy always sets one so a
    stalled socket cannot outlive the background fill.
    """
    headers = {
        "Authorization": f"Bearer {os.getenv('XAI_API_KEY')}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    request_kwargs = {"headers": headers, "json": payload}
    if timeout is not None:
        request_kwargs["timeout"] = timeout
    response = requests.post(GROK_API_URL, **request_kwargs)
    if response.status_code != 200:
        raise ValueError(f"Grok API call failed: {response.status_code} - {response.text}")

    data = response.json()
    generated_text = data["choices"][0]["message"]["content"]
    print(f"DEBUG: Raw Grok response: {generated_text}")
    return generated_text


class NotifyCopyRequest(BaseModel):
    """Launch Buddy upcoming-launch alert input for Grok notification copy."""

    launch_id: str = Field(..., examples=["a7e1c2d4-1111-4b2a-9c33-0f1e2d3c4b5a"], description="Launch Library / Launch Buddy launch id")
    event: NotifyEvent = Field(
        ...,
        description="Alert type: T-24 hours, T-1 hour, or scrub/delay/hold",
        examples=["t1h"],
    )
    mission: Optional[str] = Field(default=None, examples=["Starlink Group 10-20"])
    net: Optional[str] = Field(default=None, examples=["2026-09-06T02:15:00Z"], description="Launch NET as ISO8601")
    status: Optional[str] = Field(default=None, examples=["Go"], description="Current launch status")
    pad: Optional[str] = Field(default=None, examples=["SLC-40"])
    rocket: Optional[str] = Field(default=None, examples=["Falcon 9"])
    orbit: Optional[str] = Field(default=None, examples=["LEO"])
    probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        examples=[70],
        description="Launch probability 0-100, or omit/null when unknown",
    )
    previous_status: Optional[str] = Field(
        default=None,
        examples=["Go"],
        description="Prior status, used for scrub/delay/hold context",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "launch_id": "a7e1c2d4-1111-4b2a-9c33-0f1e2d3c4b5a",
                    "event": "t1h",
                    "mission": "Starlink Group 10-20",
                    "net": "2026-09-06T02:15:00Z",
                    "status": "Go",
                    "pad": "SLC-40",
                    "rocket": "Falcon 9",
                    "orbit": "LEO",
                    "probability": 70,
                },
                {
                    "launch_id": "a7e1c2d4-1111-4b2a-9c33-0f1e2d3c4b5a",
                    "event": "t24h",
                    "mission": "Starlink Group 10-20",
                    "net": "2026-09-07T02:15:00Z",
                    "status": "Go",
                    "pad": "SLC-40",
                    "rocket": "Falcon 9",
                    "orbit": "LEO",
                    "probability": 80,
                },
                {
                    "launch_id": "a7e1c2d4-1111-4b2a-9c33-0f1e2d3c4b5a",
                    "event": "scrub",
                    "mission": "Starlink Group 10-20",
                    "net": "2026-09-06T02:15:00Z",
                    "status": "Hold",
                    "previous_status": "Go",
                    "pad": "SLC-40",
                    "rocket": "Falcon 9",
                    "orbit": "LEO",
                    "probability": 40,
                },
            ]
        }
    }


class NotifyCopyResponse(BaseModel):
    title: str = Field(..., description="Push/local notification title, ≤50 characters", max_length=NOTIFY_TITLE_MAX)
    body: str = Field(..., description="Push/local notification body, ≤150 characters", max_length=NOTIFY_BODY_MAX)
    launch_id: str
    event: NotifyEvent
    cached: bool = Field(..., description="True when served from the Redis/local notify-copy cache")
    model: str = Field(default=GROK_MODEL, examples=[GROK_MODEL])


def _normalize_probability(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    if number == int(number):
        return int(number)
    return number


def _probability_token(probability):
    normalized = _normalize_probability(probability)
    if normalized is None:
        return None
    return f"{normalized}%"


def _probability_phrase(probability):
    """Short phrase for copy: '70% go' or 'weather 40%'."""
    normalized = _normalize_probability(probability)
    if normalized is None:
        return None
    token = _probability_token(normalized)
    if normalized < 50:
        return f"weather {token}"
    return f"{token} go"


def _probability_mentioned(text, probability):
    token = _probability_token(probability)
    if not token:
        return True
    if not text:
        return False
    number = re.escape(token[:-1])
    return bool(re.search(rf"{number}\s*%|{number}\s*percent", text, flags=re.IGNORECASE))


def _short_mission(mission):
    if not mission or not str(mission).strip():
        return "Upcoming launch"
    name = str(mission).strip()
    if "|" in name:
        name = name.split("|")[-1].strip() or name
    return name


def _clip_notify_text(text, limit):
    cleaned = re.sub(r"[*_`#]+", "", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[:limit].rsplit(" ", 1)[0].rstrip(".,;: ")
    return clipped or cleaned[:limit]


def _ensure_probability_in_copy(title, body, probability):
    if _probability_mentioned(f"{title} {body}", probability):
        return title, body
    phrase = _probability_phrase(probability)
    if not phrase:
        return title, body
    suffix = f" {phrase}."
    if len(body) + len(suffix) <= NOTIFY_BODY_MAX:
        return title, body + suffix
    trimmed = _clip_notify_text(body, NOTIFY_BODY_MAX - len(suffix))
    return title, trimmed + suffix


def notify_copy_cache_key(
    launch_id,
    event,
    net,
    status,
    probability,
    previous_status=None,
    mission=None,
    pad=None,
    rocket=None,
    orbit=None,
):
    """Stable cache identity for every input that changes the copy."""
    prob = _normalize_probability(probability)
    blob = json.dumps(
        [
            launch_id or "",
            event or "",
            net or "",
            status or "",
            previous_status or "",
            "" if prob is None else prob,
            mission or "",
            pad or "",
            rocket or "",
            orbit or "",
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"{NOTIFY_COPY_CACHE_PREFIX}:{blob}"


def _notify_copy_cache_key_for(payload: NotifyCopyRequest):
    return notify_copy_cache_key(
        payload.launch_id,
        payload.event,
        payload.net,
        payload.status,
        payload.probability,
        previous_status=payload.previous_status,
        mission=payload.mission,
        pad=payload.pad,
        rocket=payload.rocket,
        orbit=payload.orbit,
    )


def _get_notify_copy_cached(key):
    """Local memory first so a warm worker does not wait on Redis."""
    now = time.time()
    with _notify_copy_flights_lock:
        entry = _local_notify_copy.get(key)
        if entry:
            data, expires_at = entry
            if now < expires_at and isinstance(data, dict) and data.get("title") and data.get("body"):
                return data
            _local_notify_copy.pop(key, None)
    cached = get_cached_data(key)
    if isinstance(cached, dict) and cached.get("title") and cached.get("body"):
        with _notify_copy_flights_lock:
            _local_notify_copy[key] = (cached, time.time() + NOTIFY_COPY_TTL)
        return cached
    return None


def _set_notify_copy_cached(key, data):
    set_cached_data(key, data, ttl=NOTIFY_COPY_TTL)
    with _notify_copy_flights_lock:
        _local_notify_copy[key] = (data, time.time() + NOTIFY_COPY_TTL)


def fallback_notify_copy(payload: NotifyCopyRequest):
    """Template copy used when Grok is unavailable. Still includes probability."""
    mission = _short_mission(payload.mission)
    pad = (payload.pad or "").strip()
    status = (payload.status or "").strip()
    phrase = _probability_phrase(payload.probability)
    prob_bit = f" {phrase}." if phrase else ""
    pad_bit = f" from {pad}" if pad else ""

    if payload.event == "t5m":
        title = f"T-5m: {mission}"
        body = f"{mission} lifts off in 5 minutes{pad_bit}.{prob_bit}"
    elif payload.event == "t1h":
        title = f"T-1h: {mission}"
        body = f"{mission} T-1 hour{pad_bit}.{prob_bit}"
    elif payload.event == "t24h":
        title = f"T-24h: {mission}"
        body = f"{mission} T-24 hours{pad_bit}.{prob_bit}"
    else:
        status_bit = status or "scrubbed / delayed"
        title = f"Hold: {mission}"
        body = f"{mission} {status_bit} — plans changed.{prob_bit}"

    title = _clip_notify_text(title, NOTIFY_TITLE_MAX)
    body = _clip_notify_text(body, NOTIFY_BODY_MAX)
    return _ensure_probability_in_copy(title, body, payload.probability)


def _event_prompt_instructions(event):
    if event == "t5m":
        return (
            "t5m: liftoff is five minutes away; this is the last call to tune in. "
            "Include the mission short name and a T-5m feel. Include the pad if it fits."
        )
    if event == "t1h":
        return (
            "t1h: convey T-1 hour urgency without sounding like spam. "
            "Include the mission short name and a T-1h feel. Include the pad if it fits."
        )
    if event == "t24h":
        return (
            "t24h: this is a 24-hour heads-up, not last-call. "
            "Include the mission short name and a T-24h feel. Include the pad if it fits."
        )
    return (
        "scrub: make it clear plans changed (scrub / delay / hold). "
        "Include the new status if given."
    )


def build_notify_copy_prompt(payload: NotifyCopyRequest):
    prob = _normalize_probability(payload.probability)
    if prob is None:
        probability_line = "not provided — do not invent a percentage"
    else:
        probability_line = f"{prob} (ALWAYS mention this, e.g. '70% go' or 'weather 40%')"

    return f"""Write a short push notification for an upcoming SpaceX launch alert.

Event type: {payload.event}
Mission: {payload.mission or "Unknown mission"}
NET: {payload.net or "unknown"}
Status: {payload.status or "unknown"}
Previous status: {payload.previous_status or "n/a"}
Pad: {payload.pad or "unknown"}
Rocket: {payload.rocket or "unknown"}
Orbit: {payload.orbit or "unknown"}
Launch probability: {probability_line}

Tone: witty but clear, spaceflight-nerd friendly — same spirit as Cities Skylines / Kerbal Space Program notifications, but SHORT enough for a phone banner.

Rules:
- Title ≤ {NOTIFY_TITLE_MAX} characters. Body ≤ {NOTIFY_BODY_MAX} characters.
- No markdown, no hashtags, at most one emoji (zero is preferred).
- ALWAYS mention launch probability when it is provided (e.g. "70% go" or "weather 40%").
- {_event_prompt_instructions(payload.event)}
- Return ONLY a JSON object: {{"title":"...","body":"..."}}

Examples:
- t24h: {{"title":"T-24h: Starlink 10-20","body":"Falcon 9 is on the 24-hour clock at SLC-40. Weather 80% go."}}
- t1h: {{"title":"T-1h: Starlink 10-20","body":"T-1 hour at SLC-40. 70% go — last coffee before liftoff."}}
- t5m: {{"title":"T-5m: Starlink 10-20","body":"Five minutes to liftoff at SLC-40. 70% go — eyes up."}}
- scrub: {{"title":"Hold: Starlink 10-20","body":"Go became Hold at SLC-40. Plans changed; weather 40%."}}
"""


def _parse_notify_copy_response(generated_text):
    text = (generated_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    candidates = [text]
    match = re.search(r"\{[^{}]*\"title\"[^{}]*\"body\"[^{}]*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("title") and data.get("body"):
            return str(data["title"]), str(data["body"])
    raise ValueError("No valid notify copy JSON found in Grok response")


def _notify_copy_result(payload: NotifyCopyRequest, title, body, cached: bool):
    title = _clip_notify_text(title, NOTIFY_TITLE_MAX)
    body = _clip_notify_text(body, NOTIFY_BODY_MAX)
    title, body = _ensure_probability_in_copy(title, body, payload.probability)
    return {
        "title": title,
        "body": body,
        "launch_id": payload.launch_id,
        "event": payload.event,
        "cached": bool(cached),
        "model": GROK_MODEL,
    }


def _cached_launch_summary(launch_id):
    """Slim launch already in this process. Never reads Redis and never calls Launch Library."""
    if not launch_id:
        return None
    data = _launches_mem.get("data")
    if not isinstance(data, dict):
        return None
    wanted = str(launch_id)
    for bucket in ("upcoming", "previous"):
        rows = data.get(bucket) or []
        if not isinstance(rows, list):
            continue
        for launch in rows:
            if isinstance(launch, dict) and str(launch.get("id") or "") == wanted:
                return launch
    return None


def _notify_copy_with_cached_launch(payload: NotifyCopyRequest) -> NotifyCopyRequest:
    """Fill blank copy fields from the in-memory launch list.

    A request that already has a mission can build template copy by itself.
    Missing fields use only the warm list cache. This path does not fetch.
    """
    if payload.mission:
        return payload
    launch = _cached_launch_summary(payload.launch_id)
    if not launch:
        return payload
    updates = {}
    for field, key in (
        ("mission", "mission"),
        ("pad", "pad"),
        ("net", "net"),
        ("status", "status"),
        ("rocket", "rocket"),
        ("orbit", "orbit"),
        ("probability", "probability"),
    ):
        if getattr(payload, field) is not None:
            continue
        value = launch.get(key)
        if field == "mission" and not value:
            value = launch.get("name")
        if value is not None and value != "":
            updates[field] = value
    if not updates:
        return payload
    return payload.model_copy(update=updates)


def _produce_notify_copy(payload: NotifyCopyRequest):
    """Rich path. Upstream failures become template copy; this does not raise."""
    try:
        generated_text = call_grok(
            build_notify_copy_prompt(payload),
            temperature=0.7,
            max_tokens=250,
            timeout=NOTIFY_COPY_GROK_TIMEOUT,
        )
        title, body = _parse_notify_copy_response(generated_text)
        title = _clip_notify_text(title, NOTIFY_TITLE_MAX)
        body = _clip_notify_text(body, NOTIFY_BODY_MAX)
        title, body = _ensure_probability_in_copy(title, body, payload.probability)
    except Exception as exc:
        print(f"Notify copy Grok fallback: {exc}")
        title, body = fallback_notify_copy(payload)
    return {"title": title, "body": body}


def _run_notify_copy_flight(cache_key, payload: NotifyCopyRequest, increment_metrics: bool):
    if increment_metrics:
        increment_metric("api_calls")
    produced = _produce_notify_copy(payload)
    _set_notify_copy_cached(cache_key, produced)
    return produced


def _begin_notify_copy_flight(cache_key, payload: NotifyCopyRequest, increment_metrics: bool):
    """Return the single in-flight future for this key, starting one if needed."""
    with _notify_copy_flights_lock:
        state = _notify_copy_flights.get(cache_key)
        if state is not None:
            future, started = state
            if not future.done():
                return future, started
        started = time.monotonic()
        future = _notify_copy_executor.submit(
            _run_notify_copy_flight,
            cache_key,
            payload,
            increment_metrics,
        )
        _notify_copy_flights[cache_key] = (future, started)

        def _clear(done, key=cache_key):
            with _notify_copy_flights_lock:
                current = _notify_copy_flights.get(key)
                if current is not None and current[0] is done:
                    _notify_copy_flights.pop(key, None)

        future.add_done_callback(_clear)
        return future, started


def _list_notify_request(launch, event):
    """The /notify/copy request a client would send for this launch and alert."""
    probability = launch.get("probability")
    if not isinstance(probability, (int, float)) or isinstance(probability, bool) or not 0 <= probability <= 100:
        probability = None

    def text(key):
        value = launch.get(key)
        return value if isinstance(value, str) and value else None

    return NotifyCopyRequest(
        launch_id=str(launch["id"]),
        event=event,
        mission=text("mission") or text("name"),
        net=text("net"),
        status=text("status"),
        pad=text("pad"),
        rocket=text("rocket"),
        orbit=text("orbit"),
        probability=probability,
    )


def attach_notify_copy(data):
    """Put the countdown alert text on every upcoming launch: `notify_copy[event]`.

    The text is the same for every device, but each client asked `/notify/copy` for it
    once per launch and alert, about 45 requests per device per refresh. With it on
    the list a client needs none. Cached Grok text when there is some, else the
    template; a miss starts one Grok call (same key a client's request would use) and
    its text is on the list at the next refresh.
    """
    if not isinstance(data, dict):
        return data
    for launch in data.get("upcoming") or []:
        if not isinstance(launch, dict) or not launch.get("id"):
            continue
        copies = {}
        for event in LIST_NOTIFY_EVENTS:
            try:
                payload = _list_notify_request(launch, event)
                cache_key = _notify_copy_cache_key_for(payload)
                cached = _get_notify_copy_cached(cache_key)
                if cached:
                    title, body = cached["title"], cached["body"]
                else:
                    title, body = fallback_notify_copy(payload)
                    if _background_enabled:
                        _begin_notify_copy_flight(cache_key, payload, False)
            except Exception as exc:
                print(f"Notify copy for list skipped ({launch.get('id')} {event}): {exc}")
                continue
            copies[event] = {"title": title, "body": body}
        launch["notify_copy"] = copies
    return data


def _drain_notify_copy_flights(timeout=1.0):
    """Wait briefly so a test's background fill can finish before the next case."""
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        with _notify_copy_flights_lock:
            pending = [state[0] for state in _notify_copy_flights.values() if not state[0].done()]
        if not pending:
            return
        time.sleep(0.02)


def _template_notify_result(payload: NotifyCopyRequest):
    title, body = fallback_notify_copy(payload)
    return _notify_copy_result(payload, title, body, cached=False)


def generate_notify_copy(payload: NotifyCopyRequest, increment_metrics: bool = False):
    """Cached notification title+body.

    Cache hits return immediately. A miss waits at most ``NOTIFY_COPY_BUDGET_SEC``
    for Grok. If that budget expires, or Grok/upstream fails, the response is
    deterministic template copy with the same JSON shape. The rich call keeps
    running in the background (one flight per cache key) and fills the cache.
    """
    try:
        return _generate_notify_copy_bounded(payload, increment_metrics=increment_metrics)
    except Exception as exc:
        print(f"Notify copy failed closed to template: {exc}")
        return _template_notify_result(payload)


def _generate_notify_copy_bounded(payload: NotifyCopyRequest, increment_metrics: bool = False):
    payload = _notify_copy_with_cached_launch(payload)
    cache_key = _notify_copy_cache_key_for(payload)
    cached = _get_notify_copy_cached(cache_key)
    if cached:
        if increment_metrics:
            increment_metric("cache_hits")
        return _notify_copy_result(payload, cached["title"], cached["body"], cached=True)

    if increment_metrics:
        increment_metric("cache_misses")

    future, started = _begin_notify_copy_flight(cache_key, payload, increment_metrics)
    if future.done():
        produced = future.result()
        return _notify_copy_result(payload, produced["title"], produced["body"], cached=False)

    remaining = NOTIFY_COPY_BUDGET_SEC - (time.monotonic() - started)
    if remaining <= 0:
        return _template_notify_result(payload)
    try:
        produced = future.result(timeout=remaining)
    except FuturesTimeout:
        print(
            f"Notify copy budget {NOTIFY_COPY_BUDGET_SEC:.1f}s exceeded "
            f"for {payload.launch_id} {payload.event}; serving template"
        )
        return _template_notify_result(payload)
    except Exception as exc:
        print(f"Notify copy flight failed closed to template: {exc}")
        return _template_notify_result(payload)
    return _notify_copy_result(payload, produced["title"], produced["body"], cached=False)


# --- Ported Fetch Functions from functions.py ---

LL_API_KEY = os.getenv("LL_API_KEY", "9b91363961799d7f79aabe547ed0f7be914664dd")


def _ll_request_headers():
    """Same Launch Library token used by the 10-min list fetch."""
    return {"Authorization": f"Token {LL_API_KEY}"} if LL_API_KEY else {}


def parse_launch_data(launch: dict, is_detailed: bool = False) -> dict:
    """Helper to parse raw API launch data into the dashboard's internal format."""
    rocket = launch.get('rocket') if isinstance(launch.get('rocket'), dict) else {}
    launcher_stage = rocket.get('launcher_stage', [])
    landing = _select_stage_landing(launcher_stage if isinstance(launcher_stage, list) else [])
    landing_type = landing.get('landing_type')
    landing_location = landing.get('landing_location')

    mission_data = launch.get('mission') or {}
    launch_name = launch.get('name', 'Unknown')
    normalized_net = _utc_isoformat(launch.get('net'))

    raw_pad = launch.get('pad')
    if isinstance(raw_pad, dict):
        pad_name = raw_pad.get('name') or 'Unknown'
        pad_latitude = _finite_coord(raw_pad.get('latitude'))
        pad_longitude = _finite_coord(raw_pad.get('longitude'))
        pad_location_obj = raw_pad.get('location')
        pad_location = pad_location_obj.get('name') if isinstance(pad_location_obj, dict) else None
    elif raw_pad:
        pad_name = str(raw_pad)
        pad_latitude = None
        pad_longitude = None
        pad_location = None
    else:
        pad_name = 'Unknown'
        pad_latitude = None
        pad_longitude = None
        pad_location = None

    raw_image = launch.get('image')
    image_url = ''
    if isinstance(raw_image, str):
        image_url = raw_image
    elif isinstance(raw_image, dict):
        image_url = (
            raw_image.get('image_url')
            or raw_image.get('url')
            or raw_image.get('thumbnail_url')
            or ''
        )

    # API v2.3.0 uses vid_urls, while v2.0.0 uses vidURLs
    raw_vid_urls = launch.get('vid_urls') or launch.get('vidURLs') or []
    vid_urls = raw_vid_urls if isinstance(raw_vid_urls, list) else []

    return {
        'id': launch.get('id'),
        'name': launch_name,
        'mission': launch_name,
        'date': normalized_net.split('T')[0] if normalized_net else 'TBD',
        'time': normalized_net.split('T')[1].split('Z')[0] if normalized_net and 'T' in normalized_net else 'TBD',
        'net': normalized_net,
        'status': launch.get('status', {}).get('name', 'Unknown'),
        'status_id': launch.get('status', {}).get('id'),
        'rocket': launch.get('rocket', {}).get('configuration', {}).get('name', 'Unknown'),
        'orbit': mission_data.get('orbit', {}).get('name', 'Unknown'),
        'pad': pad_name,
        'pad_latitude': pad_latitude,
        'pad_longitude': pad_longitude,
        'pad_location': pad_location,
        'video_url': vid_urls[0].get('url', '') if vid_urls else '',
        'x_video_url': next((v['url'] for v in vid_urls if
                             v.get('url') and ('x.com' in v['url'].lower() or 'twitter.com' in v['url'].lower())),
                            '') if vid_urls else '',
        'landing_type': landing_type,
        'landing_location': landing_location,
        'landing_latitude': landing.get('landing_latitude'),
        'landing_longitude': landing.get('landing_longitude'),
        'landing_downrange_km': landing.get('landing_downrange_km'),
        'is_detailed': is_detailed,
        # New enriched fields for "ALL data" view
        'description': mission_data.get('description', ''),
        'image': image_url,
        'window_start': _utc_isoformat(launch.get('window_start')),
        'window_end': _utc_isoformat(launch.get('window_end')),
        'probability': launch.get('probability'),
        'holdreason': launch.get('holdreason'),
        'failreason': launch.get('failreason'),
        # How firm the NET is. A launch dated to a month or a quarter carries a
        # placeholder day and time; clients need this to avoid showing them.
        'net_precision': _net_precision_name(launch),
        'net_precision_id': _net_precision_id(launch),
        'weather_concerns': _clean_text(launch.get('weather_concerns')),
        # Captured for GET /launches compatibility, then moved to a side store
        # so the Redis list cache / slim / dashboard hot path stays small.
        'all_data': {k: v for k, v in launch.items() if
                     k not in ['vidURLs', 'infoURLs', 'vid_urls', 'info_urls', 'infographic']},
    }


def _net_precision(launch):
    precision = launch.get('net_precision') if isinstance(launch, dict) else None
    return precision if isinstance(precision, dict) else {}


def _net_precision_name(launch):
    """Launch Library's name for how exact the NET is: "Minute", "Day",
    "Month", "Quarter 1", "Year"... None when the feed does not say."""
    name = _net_precision(launch).get('name')
    return name.strip() if isinstance(name, str) and name.strip() else None


def _net_precision_id(launch):
    value = _net_precision(launch).get('id')
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _clean_text(value):
    """A non-empty stripped string, else None."""
    return value.strip() if isinstance(value, str) and value.strip() else None


# After Launch Library answers 429, single-launch fetches are skipped for this long
# (or for its Retry-After, up to the cap). The hot path asked again every ~20s while
# limited, which kept the limit in force; callers already serve their stored copy when
# this returns None.
LL_RATE_LIMIT_BACKOFF_SEC = 300.0
LL_RATE_LIMIT_BACKOFF_MAX_SEC = 900.0
_ll_backoff = {"until": 0.0}
_ll_single_calls = collections.deque()
_ll_single_calls_lock = threading.Lock()
_ll_budget_logged = {"at": 0.0}


def _ll_single_launch_allowed(now=None):
    """Count one single-launch read against this hour's budget. False when it is spent."""
    now = time.time() if now is None else now
    with _ll_single_calls_lock:
        while _ll_single_calls and now - _ll_single_calls[0] >= 3600:
            _ll_single_calls.popleft()
        if len(_ll_single_calls) >= LL_SINGLE_LAUNCH_BUDGET_PER_HOUR:
            if now - _ll_budget_logged["at"] >= 600:
                _ll_budget_logged["at"] = now
                print(
                    "Launch Library single-launch budget spent "
                    f"({LL_SINGLE_LAUNCH_BUDGET_PER_HOUR}/hour); serving stored copies"
                )
            return False
        _ll_single_calls.append(now)
        return True


def _note_ll_rate_limit(response):
    wait = LL_RATE_LIMIT_BACKOFF_SEC
    try:
        wait = float(response.headers.get("Retry-After"))
    except (TypeError, ValueError, AttributeError):
        pass
    wait = max(30.0, min(wait, LL_RATE_LIMIT_BACKOFF_MAX_SEC))
    _ll_backoff["until"] = time.time() + wait
    print(f"Launch Library rate limit: no single-launch fetches for {wait:.0f}s")


def fetch_launch_details(launch_id: str):
    """Fetch one launch from Launch Library using the same auth token as list fetch."""
    if not launch_id:
        return None
    if time.time() < _ll_backoff["until"]:
        return None
    if not _ll_single_launch_allowed():
        return None
    increment_metric("api_calls")
    url = f"https://ll.thespacedevs.com/2.3.0/launches/{launch_id}/"
    headers = _ll_request_headers()
    print(f"Fetching details for launch {launch_id}")
    try:
        try:
            response = requests.get(url, headers=headers, timeout=10, verify=True)
        except Exception:
            # Fallback for SSL issues
            response = requests.get(url, headers=headers, timeout=10, verify=False)
        if getattr(response, "status_code", None) == 429:
            _note_ll_rate_limit(response)
            return None
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Failed to fetch launch details for {launch_id}: {e}")
        return None


def fetch_launches(existing_previous=None, existing_upcoming=None):
    """Fetch SpaceX launch data (v2.3.0) using detailed mode to get all fields."""
    headers = _ll_request_headers()

    combined_prev = existing_previous or []
    combined_up = existing_upcoming or []

    # 1. Fetch Previous (Incremental)
    try:
        increment_metric("api_calls")
        prev_url = 'https://ll.thespacedevs.com/2.3.0/launches/previous/?lsp__name=SpaceX&limit=15&mode=detailed'
        prev_response = requests.get(prev_url, headers=headers, timeout=15)
        prev_response.raise_for_status()
        prev_data = prev_response.json().get('results', [])
        parsed_prev = [parse_launch_data(l, is_detailed=True) for l in prev_data]

        if existing_previous:
            # Incremental update: Replace existing ones with fresh data if present in latest fetch
            new_ids = {l['id'] for l in parsed_prev if 'id' in l}
            filtered_old = [l for l in existing_previous if l.get('id') not in new_ids]
            # Maintain newest-first order by sorting after merge
            combined_prev = sorted(parsed_prev + filtered_old, key=lambda x: x.get('net') or '', reverse=True)
            # Limit history to 2000 items for efficiency and to allow seeding
            combined_prev = combined_prev[:2000]
        else:
            combined_prev = sorted(parsed_prev, key=lambda x: x.get('net') or '', reverse=True)
    except Exception as e:
        print(f"Error fetching previous launches: {e}")

    # 2. Fetch Upcoming (Full Refresh)
    try:
        # Upcoming is always fully refreshed as statuses and dates shift frequently
        increment_metric("api_calls")
        up_url = 'https://ll.thespacedevs.com/2.3.0/launches/upcoming/?lsp__name=SpaceX&limit=15&mode=detailed'
        up_response = requests.get(up_url, headers=headers, timeout=15)
        up_response.raise_for_status()
        up_data = up_response.json().get('results', [])

        parsed_up = [parse_launch_data(l, is_detailed=True) for l in up_data]
        # Filter out finished launches from upcoming list to satisfy user request
        # Status IDs: 3=Success, 4=Failure, 7=Partial Failure
        # This keeps "active" launches like "In Flight" (ID 6) and "Go" (ID 1)
        combined_up = [l for l in parsed_up if l.get('status_id') not in [3, 4, 7]]
    except Exception as e:
        print(f"Error fetching upcoming launches: {e}")

    return {
        'previous': combined_prev,
        'upcoming': combined_up
    }


def seed_historical_launches():
    """Seed the historical launch cache by pulling increasingly older launches in batches of 5 until we hit the api limit."""
    print("Starting historical launch seeding...")
    cache_key = LAUNCHES_CACHE_KEY

    # Get initial state
    existing_previous = []
    cached_data = get_cached_data(cache_key)
    if cached_data:
        _sanitize_launch_list_cache(cached_data)
        existing_previous = cached_data.get('previous', [])

    # Sort to find the actual oldest launch
    if existing_previous:
        existing_previous.sort(key=lambda x: x.get('net') or '', reverse=True)
        oldest_so_far = existing_previous[-1].get('net')
    else:
        oldest_so_far = None

    total_so_far = len(existing_previous)
    update_seeding_status(True, "Starting batch fetch...", total_so_far, oldest_so_far)

    # We use a loop to keep fetching until we hit a limit or run out of data
    upcoming = []
    while True:
        # Check for stop signal
        global _stop_seeding_requested
        stop_signal = _stop_seeding_requested
        if r:
            try:
                if r.get(SEEDING_STOP_SIGNAL_KEY) == "true":
                    stop_signal = True
            except:
                pass

        if stop_signal:
            print("Seeding: Stop signal received. Terminating.")
            update_seeding_status(False, "Stopped by user.", total_so_far, oldest_so_far)
            _stop_seeding_requested = False
            if r:
                try:
                    r.delete(SEEDING_STOP_SIGNAL_KEY)
                except:
                    pass
            break

        # Get current state from cache to determine where we are
        # This allows us to pick up any new launches added by the regular refresh
        cached_data = get_cached_data(cache_key)
        if cached_data:
            _sanitize_launch_list_cache(cached_data)
            existing_previous = cached_data.get('previous', [])
            upcoming = cached_data.get('upcoming', [])

        if existing_previous:
            # Crucial: Always sort to ensure the last item is truly the oldest
            existing_previous.sort(key=lambda x: x.get('net') or '', reverse=True)
            oldest_so_far = existing_previous[-1].get('net')
        else:
            oldest_so_far = None

        total_so_far = len(existing_previous)

        if total_so_far >= 2000:
            print(f"Seeding: Already at history limit ({total_so_far}). Stopping.")
            update_seeding_status(False, f"Complete. Hit history limit ({total_so_far}).", total_so_far, oldest_so_far)
            break

        # Use date-based pagination for robustness against cache shifts
        status_msg = f"Fetching launches older than {oldest_so_far.split('T')[0] if oldest_so_far else 'now'}..."
        update_seeding_status(True, status_msg, total_so_far, oldest_so_far)
        print(f"Seeding: {status_msg}")

        try:
            headers = {'Authorization': f'Token {LL_API_KEY}'}
            params = {
                'lsp__name': 'SpaceX',
                'limit': 20,
                'mode': 'detailed',
                'ordering': '-net'
            }
            if oldest_so_far:
                params['net__lt'] = oldest_so_far

            # Pull increasingly older launches in batches
            increment_metric("api_calls")
            url = 'https://ll.thespacedevs.com/2.3.0/launches/previous/'
            response = requests.get(url, headers=headers, params=params, timeout=15)

            if response.status_code == 429:
                print("Hit API rate limit (429) during seeding. Stopping for now.")
                update_seeding_status(False, "Hit API rate limit (429).", total_so_far, oldest_so_far)
                break

            response.raise_for_status()
            data = response.json()
            results = data.get('results', [])

            if not results:
                print("No more historical launches found. Seeding complete.")
                update_seeding_status(False, "Seeding complete. No more data.", total_so_far, oldest_so_far)
                break

            parsed_new = [parse_launch_data(l, is_detailed=True) for l in results]

            # Filter out duplicates (possible if multiple launches have exact same timestamp)
            existing_ids = {l['id'] for l in existing_previous if 'id' in l}
            unique_new = [l for l in parsed_new if l.get('id') not in existing_ids]

            if not unique_new and results:
                print("Seeding: All fetched results are duplicates. Stopping.")
                update_seeding_status(False, "Stopped to avoid duplicate loop.", total_so_far, oldest_so_far)
                break

            # Append older launches and maintain sorted order
            combined_prev = sorted(existing_previous + unique_new, key=lambda x: x.get('net') or '', reverse=True)

            # Limit history to 2000 items for efficiency
            combined_prev = combined_prev[:2000]

            # Update cache in Redis
            result = {
                "upcoming": upcoming,
                "previous": combined_prev,
                "last_updated": _utc_isoformat()
            }
            _sanitize_launch_list_cache(result)
            set_cached_data(cache_key, result)
            _remember_launches(result)

            total_so_far = len(combined_prev)
            oldest_so_far = combined_prev[-1].get('net')
            print(f"Added {len(unique_new)} historical launches. Total: {total_so_far}")
            update_seeding_status(True, f"Added {len(unique_new)} launches.", total_so_far, oldest_so_far)

            # Brief sleep between batches
            time.sleep(1)

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                print("Hit API rate limit (429) during seeding. Stopping.")
                update_seeding_status(False, "Hit API rate limit (429).", total_so_far, oldest_so_far)
                break
            else:
                msg = f"HTTP error during seeding: {e}"
                print(msg)
                update_seeding_status(False, msg, total_so_far, oldest_so_far)
                break
        except Exception as e:
            msg = f"Unexpected error during seeding: {e}"
            print(msg)
            update_seeding_status(False, msg, total_so_far, oldest_so_far)
            break


def parse_metar(raw_metar: str):
    """Parse METAR string to extract weather data."""
    temperature_c = 25
    dewpoint_c = 15
    wind_speed_kts = 0
    wind_gust_kts = 0
    wind_direction = 0
    cloud_cover = 0
    visibility_sm = 10
    altimeter_inhg = 29.92

    try:
        # Extract temperature and dewpoint
        # Format: 18/14 or M01/M05
        temp_dew_match = re.search(r'(M?\d{2})/(M?\d{2})', raw_metar)
        if temp_dew_match:
            t_str = temp_dew_match.group(1)
            d_str = temp_dew_match.group(2)

            temperature_c = int(t_str.replace('M', '-'))
            dewpoint_c = int(d_str.replace('M', '-'))

        # Extract wind
        # Format: 16008KT or 16008G15KT or VRB05KT
        wind_match = re.search(r'(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT', raw_metar)
        if wind_match:
            dir_str = wind_match.group(1)
            wind_direction = int(dir_str) if dir_str != 'VRB' else 0
            wind_speed_kts = int(wind_match.group(2))
            if wind_match.group(3):
                wind_gust_kts = int(wind_match.group(3))

        # Extract visibility
        # Format: 10SM or 1/2SM
        vis_match = re.search(r'(\d+(?:\s\d/\d)?SM)', raw_metar)
        if vis_match:
            vis_str = vis_match.group(1).replace('SM', '')
            if ' ' in vis_str:
                parts = vis_str.split(' ')
                visibility_sm = float(parts[0]) + (eval(parts[1]) if '/' in parts[1] else 0)
            elif '/' in vis_str:
                visibility_sm = eval(vis_str)
            else:
                visibility_sm = float(vis_str)

        # Extract altimeter
        # Format: A3012
        alt_match = re.search(r'A(\d{4})', raw_metar)
        if alt_match:
            altimeter_inhg = int(alt_match.group(1)) / 100.0

        # Cloud cover estimation and ceiling
        ceiling_ft = 10000
        if 'SKC' in raw_metar or 'CLR' in raw_metar or 'NCD' in raw_metar:
            cloud_cover = 0
        elif 'FEW' in raw_metar:
            cloud_cover = 25
        elif 'SCT' in raw_metar:
            cloud_cover = 50
        elif 'BKN' in raw_metar:
            cloud_cover = 75
        elif 'OVC' in raw_metar:
            cloud_cover = 100
        else:
            cloud_cover = 50

        # Extract ceiling (lowest BKN or OVC layer)
        ceiling_match = re.search(r'(BKN|OVC)(\d{3})', raw_metar)
        if ceiling_match:
            ceiling_ft = int(ceiling_match.group(2)) * 100

        # Humidity calculation (August-Roche-Magnus)
        import math
        es = 6.112 * math.exp((17.67 * temperature_c) / (temperature_c + 243.5))
        e = 6.112 * math.exp((17.67 * dewpoint_c) / (dewpoint_c + 243.5))
        humidity = min(100, max(0, int(100 * (e / es))))

        # Flight category
        if visibility_sm > 5 and ceiling_ft > 3000:
            flight_category = "VFR"
        elif visibility_sm >= 3 and ceiling_ft >= 1000:
            flight_category = "MVFR"
        elif visibility_sm >= 1 and ceiling_ft >= 500:
            flight_category = "IFR"
        else:
            flight_category = "LIFR"

    except Exception as e:
        print(f"Error parsing METAR: {e}")
        humidity = 50
        flight_category = "VFR"

    return {
        'temperature_c': temperature_c,
        'temperature_f': round(temperature_c * 9 / 5 + 32, 1),
        'dewpoint_c': dewpoint_c,
        'dewpoint_f': round(dewpoint_c * 9 / 5 + 32, 1),
        'humidity': humidity,
        'wind_speed_kts': wind_speed_kts,
        'wind_gust_kts': wind_gust_kts,
        'wind_direction': wind_direction,
        'visibility_sm': visibility_sm,
        'altimeter_inhg': altimeter_inhg,
        'cloud_cover': cloud_cover,
        'flight_category': flight_category,
        'raw': raw_metar
    }


def fetch_forecast(location: str = None, lat: float = None, lon: float = None):
    """Fetch 7-day forecast (daily + hourly) from Open-Meteo."""
    increment_metric("api_calls")
    if lat is None or lon is None:
        coords = LOCATION_COORDS.get(location) or LOCATION_COORDS['Starbase']
        lat, lon = coords['lat'], coords['lon']

    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=temperature_2m_max,temperature_2m_min,weathercode&hourly=temperature_2m,windspeed_10m,winddirection_10m,windgusts_10m,cloudcover,precipitation_probability,precipitation&current_weather=true&timezone=auto"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error fetching forecast for {location or (lat, lon)}: {e}")
        return None


def is_nws_fresh(timestamp_str):
    """Check if NWS timestamp is within the last 3 hours."""
    if not timestamp_str: return False
    try:
        # NWS timestamp is often like 2024-01-01T00:00:00+00:00
        ts = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        return datetime.now(timezone.utc) - ts < timedelta(hours=3)
    except Exception:
        return False


# Half-size of the box searched for reporting stations, in nautical miles.
METAR_SEARCH_RADIUS_NM = 50.0
METAR_SEARCH_MAX_STATIONS = 3


def nearest_metar_stations(lat, lon, limit=METAR_SEARCH_MAX_STATIONS):
    """ICAO ids of the stations reporting nearest to a point, nearest first.

    aviationweather.gov dropped the `radialDistance` search this used (it answers 400),
    after which every nearby-weather request without a station silently got
    Brownsville's METAR. The bounding-box search is the supported one; it returns each
    station's coordinates, so the nearest is chosen here.
    """
    try:
        lat = float(lat)
        lon = float(lon)
        dlat = METAR_SEARCH_RADIUS_NM / 60.0
        dlon = dlat / max(0.2, math.cos(math.radians(lat)))
        box = f"{lat - dlat:.3f},{lon - dlon:.3f},{lat + dlat:.3f},{lon + dlon:.3f}"
        res = requests.get(
            f"https://aviationweather.gov/api/data/metar?bbox={box}&format=json", timeout=5
        )
        if res.status_code != 200:
            return []
        found = {}
        for row in res.json() or []:
            sid = row.get("icaoId")
            slat, slon = row.get("lat"), row.get("lon")
            if not sid or not isinstance(slat, (int, float)) or not isinstance(slon, (int, float)):
                continue
            north = (slat - lat) * 60.0
            east = (slon - lon) * 60.0 * math.cos(math.radians(lat))
            distance = math.hypot(north, east)
            if sid not in found or distance < found[sid]:
                found[sid] = distance
        return [sid for sid, _distance in sorted(found.items(), key=lambda item: item[1])[:limit]]
    except Exception as e:
        print(f"METAR station search error: {e}")
        return []


def fetch_weather(location: str = None, station_id: str = None, lat: float = None, lon: float = None):
    """Fetch METAR weather data with multiple station fallbacks and Open-Meteo backup."""
    increment_metric("api_calls")

    stations_to_try = []
    if station_id:
        stations_to_try = [station_id]
    elif location and location in METAR_STATIONS:
        stations_to_try = METAR_STATIONS[location]
        if not lat or not lon:
            coords = LOCATION_COORDS.get(location)
            if coords:
                lat, lon = coords['lat'], coords['lon']
    elif lat is not None and lon is not None:
        stations_to_try = nearest_metar_stations(lat, lon)

    if not stations_to_try:
        if lat is not None and lon is not None and not location:
            # A place with no reporting station nearby: leave the list empty so the
            # modeled weather for these coordinates is used below. This used to fall
            # through to Brownsville's station for every such request.
            pass
        elif location == 'Starbase' or not location:
            stations_to_try = ['KBRO']
            if not lat: lat, lon = LOCATION_COORDS['Starbase']['lat'], LOCATION_COORDS['Starbase']['lon']
        else:
            # If we have a location but it's not in METAR_STATIONS, we might still have coords
            if not lat and location in LOCATION_COORDS:
                lat, lon = LOCATION_COORDS[location]['lat'], LOCATION_COORDS[location]['lon']

    errors = []
    # Try each station until one succeeds
    for sid in stations_to_try:
        try:
            # 1. Try to fetch live wind/data from NWS API
            live_data = {}
            try:
                nws_headers = {'User-Agent': '(my-launch-app, contact@example.com)'}
                nws_url = f"https://api.weather.gov/stations/{sid}/observations/latest"
                nws_res = requests.get(nws_url, headers=nws_headers, timeout=5)
                if nws_res.status_code == 200:
                    props = nws_res.json().get('properties', {})
                    live_data = {
                        'temp': props.get('temperature', {}).get('value'),
                        'dew': props.get('dewpoint', {}).get('value'),
                        'wind_speed': props.get('windSpeed', {}).get('value'),
                        'wind_gust': props.get('windGust', {}).get('value'),
                        'wind_dir': props.get('windDirection', {}).get('value'),
                        'vis': props.get('visibility', {}).get('value'),
                        'timestamp': props.get('timestamp'),
                        'source': 'NWS Real-time'
                    }
            except Exception as e:
                print(f"NWS error for {sid}: {e}")

            # 2. Try to fetch METAR from Aviation Weather
            aw_url = f"https://aviationweather.gov/api/data/metar?ids={sid}&format=raw"
            aw_res = requests.get(aw_url, timeout=5)
            raw_metar = aw_res.text.strip() if aw_res.status_code == 200 else ""

            if raw_metar:
                parsed = parse_metar(raw_metar)
                # Merge with NWS data if NWS is fresh
                if live_data.get('timestamp') and is_nws_fresh(live_data['timestamp']):
                    if live_data['temp'] is not None:
                        parsed['temperature_c'] = live_data['temp']
                        parsed['temperature_f'] = round(live_data['temp'] * 9 / 5 + 32, 1)
                    if live_data['wind_speed'] is not None:
                        parsed['wind_speed_kts'] = round(live_data['wind_speed'] * 0.539957, 1)
                    if live_data['wind_gust'] is not None:
                        parsed['wind_gust_kts'] = round(live_data['wind_gust'] * 0.539957, 1)
                    if live_data['wind_dir'] is not None:
                        parsed['wind_direction'] = int(live_data['wind_dir'])
                    parsed['live_wind'] = live_data  # Backward compatibility
                return parsed

            # 3. If no METAR but NWS data is fresh, use NWS as primary
            if live_data.get('temp') is not None and is_nws_fresh(live_data['timestamp']):
                temp_c = live_data['temp']
                return {
                    'temperature_c': temp_c,
                    'temperature_f': round(temp_c * 9 / 5 + 32, 1),
                    'dewpoint_c': live_data.get('dew') or (temp_c - 5),
                    'dewpoint_f': round((live_data.get('dew') or (temp_c - 5)) * 9 / 5 + 32, 1),
                    'wind_speed_kts': round(live_data.get('wind_speed', 0) * 0.539957, 1) if live_data.get(
                        'wind_speed') else 0,
                    'wind_gust_kts': round(live_data.get('wind_gust', 0) * 0.539957, 1) if live_data.get(
                        'wind_gust') else 0,
                    'wind_direction': int(live_data.get('wind_dir') or 0),
                    'visibility_sm': round(live_data.get('vis', 16093) / 1609.34, 1) if live_data.get('vis') else 10.0,
                    'flight_category': 'VFR',
                    'timestamp': live_data['timestamp'],
                    'source': 'NWS Real-time (No METAR)'
                }
        except Exception as e:
            errors.append(f"{sid}: {str(e)}")

    # 4. If all station attempts failed, fall back to Open-Meteo (model-based current weather)
    if lat is not None and lon is not None:
        try:
            forecast = fetch_forecast(lat=lat, lon=lon)
            if forecast and 'current_weather' in forecast:
                cw = forecast['current_weather']
                temp_c = cw['temperature']
                return {
                    'temperature_c': temp_c,
                    'temperature_f': round(temp_c * 9 / 5 + 32, 1),
                    'wind_speed_kts': round(cw.get('windspeed', 0) * 0.539957, 1),
                    'wind_direction': cw.get('winddirection', 0),
                    'flight_category': 'VFR',
                    'source': 'Open-Meteo',
                    'note': 'Modeled data (all METAR/NWS stations failed)'
                }
        except Exception as e:
            errors.append(f"Open-Meteo: {str(e)}")

    # Final fallback if everything failed - at least it's marked as an error
    return {
        'temperature_c': 25, 'temperature_f': 77,
        'wind_speed_kts': 0, 'flight_category': 'VFR',
        'error': f"All weather sources failed: {'; '.join(errors)}"
    }


def fetch_external_narratives():
    """Fetch narratives from the external API as specified in functions.py."""
    url = "https://launch-narrative-api-dafccc521fb8.herokuapp.com/recent_launches_narratives"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict) and 'descriptions' in data:
            return data['descriptions']
        return data
    except Exception as e:
        print(f"Error fetching external narratives: {e}")
        return []


# --- Background Refresh Helpers ---

def refresh_narratives_internal():
    """Internal helper to refresh narratives cache."""
    def _do():
        print("Refreshing narratives cache...")
        cached_narratives = get_cached_data(CACHE_KEY)
        if not cached_narratives:
            cached_narratives = _local_cache["launch_narratives"]

        try:
            descriptions = generate_narratives(existing_narratives=cached_narratives)
            current_time_dt = datetime.now(timezone.utc)
            current_time = _utc_isoformat(current_time_dt)
            set_cached_data(CACHE_KEY, descriptions)
            set_cached_data(CACHE_TIME_KEY, current_time)

            _local_cache["launch_narratives"] = descriptions
            _local_cache["last_updated"] = current_time_dt
            return descriptions
        except Exception as e:
            print(f"Error in refresh_narratives_internal: {e}")
            return cached_narratives

    return _narratives_flight.do(_do)


def _refresh_launches_uncached():
    """Fetch launches and write a slim cache. Not concurrency-safe on its own."""
    print("Refreshing launches cache...")
    existing_previous = None
    existing_upcoming = None

    cached_data = get_cached_data(LAUNCHES_CACHE_KEY)
    if cached_data:
        _sanitize_launch_list_cache(cached_data)
        existing_previous = cached_data.get('previous')
        existing_upcoming = cached_data.get('upcoming')

    try:
        data = fetch_launches(existing_previous=existing_previous, existing_upcoming=existing_upcoming)

        # Add trajectory data to the first upcoming launch only
        upcoming = data.get("upcoming", [])
        previous = data.get("previous", [])
        if upcoming:
            traj = get_launch_trajectory_data(upcoming[0], previous)
            if traj:
                upcoming[0]['trajectory_data'] = traj
        elif previous:
            # Fallback to most recent previous launch if no upcoming
            traj = get_launch_trajectory_data(previous[0], previous)
            if traj:
                previous[0]['trajectory_data'] = traj

        last_updated = _utc_isoformat()
        result = {
            "upcoming": upcoming,
            "previous": previous,
            "last_updated": last_updated
        }
        _sanitize_launch_list_cache(result)
        attach_notify_copy(result)
        set_cached_data(LAUNCHES_CACHE_KEY, result)
        return _remember_launches(result)
    except Exception as e:
        print(f"Error in refresh_launches_internal: {e}")
        return None


def refresh_launches_internal():
    """Internal helper to refresh launches cache (single-flight)."""
    def _do():
        result = _redis_single_flight("launches", _refresh_launches_uncached)
        if result is None:
            cached = get_cached_data(LAUNCHES_CACHE_KEY)
            if cached:
                _sanitize_launch_list_cache(cached, persist=True)
                return _remember_launches(cached)
        return result

    return _launches_flight.do(_do)


def _finalize_weather(data):
    """Normalize weather objects for dashboard clients."""
    if not isinstance(data, dict):
        return data
    normalized = _coerce_weather_numbers(data)
    def _normalize_timestamp_fields(obj):
        if isinstance(obj, dict):
            out = {}
            for key, value in obj.items():
                if key in ('last_updated', 'timestamp'):
                    out[key] = _utc_isoformat(value)
                else:
                    out[key] = _normalize_timestamp_fields(value)
            return out
        if isinstance(obj, list):
            return [_normalize_timestamp_fields(item) for item in obj]
        return obj

    normalized = _normalize_timestamp_fields(normalized)
    if 'wind_gusts_kts' not in normalized:
        gust = normalized.get('wind_gust_kts')
        speed = normalized.get('wind_speed_kts') or 0
        normalized['wind_gusts_kts'] = gust if gust not in (None, 0) else speed
    return normalized


# Sites are fetched side by side, and each site's observation and forecast are too.
# Two pools, so a site task waiting on its forecast can never hold the worker that
# forecast needs.
_weather_site_executor = ThreadPoolExecutor(
    max_workers=max(1, len(WEATHER_LOCATIONS)), thread_name_prefix="weather-site"
)
_weather_call_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="weather-call")


def _observation_and_forecast(weather_kwargs, forecast_kwargs):
    """`fetch_weather` and `fetch_forecast` at the same time: (observation, forecast)."""
    forecast_future = _weather_call_executor.submit(fetch_forecast, **forecast_kwargs)
    try:
        data = fetch_weather(**weather_kwargs)
    finally:
        wait_for_futures([forecast_future])
    return data, forecast_future.result()


def _fetch_site_weather(loc):
    data, forecast = _observation_and_forecast({"location": loc}, {"location": loc})
    data['forecast'] = forecast
    return data


def _fetch_all_weather():
    """Hit METAR / Open-Meteo for every dashboard site and write per-location cache."""
    print("Refreshing weather cache...")
    weather_results = {}
    timestamps = []

    # One site at a time took the sum of every upstream wait (about 11 s for five
    # sites); together they take about as long as the slowest site.
    futures = [(loc, _weather_site_executor.submit(_fetch_site_weather, loc)) for loc in WEATHER_LOCATIONS]
    # Let every site finish before a failure is raised, so none is left running.
    wait_for_futures([future for _loc, future in futures])
    for loc, future in futures:
        data = future.result()
        last_updated = _utc_isoformat()
        data['last_updated'] = last_updated
        data = _finalize_weather(data)
        weather_results[loc] = data
        timestamps.append(last_updated)
        _set_weather_loc(loc, data)

    result = {
        "weather": weather_results,
        "last_updated": min(timestamps) if timestamps else _utc_isoformat()
    }
    global _weather_last_refresh_at, _weather_last_result
    _weather_last_refresh_at = time.time()
    _weather_last_result = result
    if r:
        try:
            r.setex("weather_refresh_done_at", 60, str(_weather_last_refresh_at))
        except Exception:
            pass
    return result


def _weather_is_fresh(force=False):
    if force:
        return False
    now = time.time()
    if _weather_last_result is not None and (now - _weather_last_refresh_at) < WEATHER_DEBOUNCE_SEC:
        return True
    if r:
        try:
            stamp = r.get("weather_refresh_done_at")
            if stamp and (now - float(stamp)) < WEATHER_DEBOUNCE_SEC:
                return True
        except Exception:
            pass
    return False


def refresh_weather_internal(force: bool = False):
    """Refresh all weather caches with debounce + single-flight coalescing."""
    def _do():
        if _weather_is_fresh(force=force):
            assembled = _weather_last_result or _assemble_weather_all()
            if assembled and assembled.get("weather"):
                return assembled
        result = _redis_single_flight("weather", _fetch_all_weather)
        if result is None:
            return _weather_last_result or _assemble_weather_all() or {
                "weather": {},
                "last_updated": None,
            }
        return result

    return _weather_flight.do(_do)


def _normalize_satellite_group(group: str) -> str:
    """Allowlisted CelesTrak GROUP values only (prevents unbounded upstream fetches)."""
    normalized = (group or "").strip().lower()
    if normalized not in SATELLITE_GROUPS:
        allowed = ", ".join(SATELLITE_GROUPS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported satellite group '{group}'. Allowed: {allowed}",
        )
    return normalized


def _satellite_cache_key(group: str) -> str:
    return f"{SATELLITES_CACHE_PREFIX}{group}"


def _get_satellite_flight(group: str) -> _SingleFlight:
    with _satellite_flights_lock:
        flight = _satellite_flights.get(group)
        if flight is None:
            flight = _SingleFlight()
            _satellite_flights[group] = flight
        return flight


def _tle_checksum(line: str) -> str:
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return str(total % 10)


def _tle_norad5(norad_id) -> str:
    """5-char NORAD field; Space-Track alpha-5 for catalog numbers >= 100000."""
    try:
        n = int(norad_id)
    except (TypeError, ValueError):
        return "00000"
    if n < 0:
        n = 0
    if n < 100000:
        return f"{n:05d}"
    letter_idx = (n // 10000) - 10
    if 0 <= letter_idx < len(_TLE_ALPHA5):
        return f"{_TLE_ALPHA5[letter_idx]}{n % 10000:04d}"
    return f"{n:05d}"[-5:]


def _tle_intl_designator(object_id) -> str:
    if not object_id or "-" not in str(object_id):
        return " " * 8
    year, rest = str(object_id).split("-", 1)
    yy = year[-2:] if len(year) >= 2 and year[-2:].isdigit() else "  "
    return f"{yy}{rest:<6}"[:8]


def _tle_exp_field(value) -> str:
    """8-char TLE scientific notation with implied leading decimal (BSTAR / n_ddot)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number == 0.0:
        return " 00000+0"
    sign = "-" if number < 0 else " "
    abs_val = abs(number)
    exp = 0
    while abs_val >= 1.0:
        abs_val /= 10.0
        exp += 1
    while abs_val < 0.1:
        abs_val *= 10.0
        exp -= 1
    mantissa = int(round(abs_val * 1e5))
    if mantissa >= 100000:
        mantissa = 10000
        exp += 1
    exp_sign = "+" if exp >= 0 else "-"
    return f"{sign}{mantissa:05d}{exp_sign}{abs(exp)}"


def _tle_n_dot_field(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    sign = "-" if number < 0 else " "
    return f"{sign}{abs(number):.8f}"[0] + f"{abs(number):.8f}"[1:]


def _epoch_year_and_day(epoch) -> tuple:
    text = str(epoch).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    year2 = dt.year % 100
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6
    epoch_day = dt.timetuple().tm_yday + seconds / 86400.0
    return year2, epoch_day


def omm_to_tle_lines(omm: dict):
    """Build TLE line 1/2 from a CelesTrak GP/OMM JSON object."""
    if not isinstance(omm, dict) or omm.get("NORAD_CAT_ID") is None or not omm.get("EPOCH"):
        return None, None
    try:
        norad5 = _tle_norad5(omm.get("NORAD_CAT_ID"))
        classification = str(omm.get("CLASSIFICATION_TYPE") or "U")[:1] or "U"
        intl = _tle_intl_designator(omm.get("OBJECT_ID"))
        year2, epoch_day = _epoch_year_and_day(omm.get("EPOCH"))
        n_dot = _tle_n_dot_field(omm.get("MEAN_MOTION_DOT") or 0)
        n_ddot = _tle_exp_field(omm.get("MEAN_MOTION_DDOT") or 0)
        bstar = _tle_exp_field(omm.get("BSTAR") or 0)
        eph_type = int(omm.get("EPHEMERIS_TYPE") or 0)
        elset = int(omm.get("ELEMENT_SET_NO") or 999) % 10000
        line1 = (
            f"1 {norad5}{classification} {intl} {year2:02d}{epoch_day:012.8f} "
            f"{n_dot} {n_ddot} {bstar} {eph_type} {elset:4d}"
        )
        if len(line1) < 68:
            line1 = line1.ljust(68)
        line1 = line1[:68] + _tle_checksum(line1)

        inclination = float(omm["INCLINATION"])
        raan = float(omm["RA_OF_ASC_NODE"])
        eccentricity = float(omm["ECCENTRICITY"])
        argp = float(omm["ARG_OF_PERICENTER"])
        mean_anomaly = float(omm["MEAN_ANOMALY"])
        mean_motion = float(omm["MEAN_MOTION"])
        rev = int(omm.get("REV_AT_EPOCH") or 0) % 100000
        ecc_digits = f"{int(round(abs(eccentricity) * 1e7)):07d}"[:7]
        line2 = (
            f"2 {norad5} {inclination:8.4f} {raan:8.4f} {ecc_digits} "
            f"{argp:8.4f} {mean_anomaly:8.4f} {mean_motion:11.8f}{rev:05d}"
        )
        if len(line2) < 68:
            line2 = line2.ljust(68)
        line2 = line2[:68] + _tle_checksum(line2)
        return line1, line2
    except (TypeError, ValueError, KeyError, OverflowError):
        return None, None


def _official_tle_lines(omm: dict):
    """Use upstream TLE lines when both are already valid 69-character lines."""
    line1 = str((omm or {}).get("TLE_LINE1") or "").strip()
    line2 = str((omm or {}).get("TLE_LINE2") or "").strip()
    if len(line1) == 69 and len(line2) == 69 and line1[0] == "1" and line2[0] == "2":
        return line1, line2
    return None, None


def slim_gp_record(omm: dict) -> dict:
    """Compact satellite.js record: name + norad + TLE, with slim OMM fallback."""
    name = omm.get("OBJECT_NAME") or ""
    norad = omm.get("NORAD_CAT_ID")
    record = {"name": name, "norad_id": norad}
    line1, line2 = _official_tle_lines(omm)
    if not line1 or not line2:
        line1, line2 = omm_to_tle_lines(omm)
    if line1 and line2:
        record["tle_line1"] = line1
        record["tle_line2"] = line2
        return record
    for key in OMM_PROP_FIELDS:
        if key in omm:
            record[key] = omm[key]
    return record


def _satellite_fetched_dt(payload):
    raw = (payload or {}).get("fetched_at")
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def satellite_age_seconds(payload):
    dt = _satellite_fetched_dt(payload)
    if dt is None:
        return None
    return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())


def satellite_cache_is_fresh(payload, ttl=SATELLITES_CACHE_TTL) -> bool:
    age = satellite_age_seconds(payload)
    return age is not None and age < ttl


def _satellite_stale_alert_seconds(kind, name) -> int:
    """Starlink GP alerts at 2 hours. Other catalogs stay at 6 hours."""
    if kind == "gp" and name == "starlink":
        return SATELLITES_STARLINK_STALE_ALERT_SEC
    return SATELLITES_STALE_ALERT_SEC


def _note_satellite_staleness(payload, *, kind, name, refresh_failed=False):
    """Structured warning when a served catalog is past its age threshold.

    Starlink GP warns after 2 hours. Other catalogs still warn after 6.
    Repeated hits for the same catalog are throttled. The log line never
    includes Space-Track credentials.
    """
    threshold = _satellite_stale_alert_seconds(kind, name)
    age = satellite_age_seconds(payload)
    if age is None or age < threshold:
        return
    key = f"{kind}:{name}"
    now = time.monotonic()
    with _stale_alert_lock:
        if now < _stale_alert_after.get(key, 0):
            return
        _stale_alert_after[key] = now + SATELLITES_STALE_ALERT_REPEAT_SEC
    count = (payload or {}).get("count")
    if count is None:
        sats = (payload or {}).get("satellites")
        count = len(sats) if isinstance(sats, list) else None
    logger.warning(json.dumps({
        "event": "satellite_catalog_stale",
        "alert": True,
        "threshold_hours": int(threshold // 3600),
        "age_seconds": int(age),
        "fetched_at": (payload or {}).get("fetched_at"),
        "kind": kind,
        "name": name,
        "count": count,
        "source": (payload or {}).get("source"),
        "refresh_failed": bool(refresh_failed),
    }, sort_keys=True, default=str))


def _satellite_stamp_key(group: str) -> str:
    return f"{SATELLITES_STAMP_PREFIX}{group}"


def _satellite_stamp_from_payload(group: str, payload: dict) -> dict:
    count = payload.get("count")
    if count is None:
        count = len(payload.get("satellites") or [])
    return {
        "group": group,
        "fetched_at": payload.get("fetched_at"),
        "count": count,
        "source": payload.get("source") or "celestrak",
    }


def _write_satellite_stamp(group: str, payload: dict):
    if not payload or not payload.get("fetched_at"):
        return False
    return set_cached_data(
        _satellite_stamp_key(group),
        _satellite_stamp_from_payload(group, payload),
        ttl=SATELLITES_STALE_TTL,
    )


def _read_satellite_stamp(group: str):
    """Shared generation for this group, or None when Redis has no stamp."""
    if not r:
        return None
    cached = get_cached_data(_satellite_stamp_key(group))
    if isinstance(cached, dict) and cached.get("fetched_at"):
        return cached
    return None


def _fetched_at_ge(left, right) -> bool:
    """True when ``left`` is present and not older than ``right``.

    A missing ``right`` means there is no shared generation to catch up to,
    so process memory (or a Redis payload) is still the catalog.
    """
    if not left:
        return False
    if not right:
        return True
    left_dt = _satellite_fetched_dt({"fetched_at": left})
    right_dt = _satellite_fetched_dt({"fetched_at": right})
    if left_dt is None or right_dt is None:
        return str(left) == str(right)
    return left_dt >= right_dt


def _read_satellite_cache(group: str):
    """Return the one GP catalog for ``group``.

    Redis is the shared copy. Process memory is a hot cache and is kept only
    while its ``fetched_at`` is at least as new as the shared stamp. A dyno
    that still holds the previous fetch reloads instead of serving it.
    """
    stamp = _read_satellite_stamp(group)
    expected = stamp.get("fetched_at") if stamp else None
    local = _local_satellites.get(group)
    local_ok = isinstance(local, dict) and local.get("satellites") is not None
    if local_ok and _fetched_at_ge(local.get("fetched_at"), expected):
        return local
    cached = get_cached_data(_satellite_cache_key(group))
    if isinstance(cached, dict) and cached.get("satellites") is not None:
        cached_at = cached.get("fetched_at")
        if expected is None or cached_at == expected or _fetched_at_ge(cached_at, expected):
            _local_satellites[group] = cached
            if not stamp or stamp.get("fetched_at") != cached_at:
                _write_satellite_stamp(group, cached)
            http = _local_satellite_http.get(group)
            if isinstance(http, dict) and http.get("fetched_at") != cached_at:
                _local_satellite_http.pop(group, None)
            return cached
    if local_ok:
        return local
    return None


def _satellite_http_cache_key(group: str) -> str:
    return f"{SATELLITES_HTTP_CACHE_PREFIX}{group}"


def _present_satellite_payload(payload: dict, *, stale: bool) -> dict:
    """Shallow copy with an honest stale flag. Satellites are not copied."""
    body = dict(payload)
    body["stale"] = bool(stale)
    body["ttl_seconds"] = SATELLITES_CACHE_TTL
    return body


def _render_satellite_http(payload: dict) -> dict:
    """JSON and gzip bytes for the fresh and stale variants of one catalog."""
    fresh = _present_satellite_payload(payload, stale=False)
    stale = _present_satellite_payload(payload, stale=True)
    json_fresh = json.dumps(fresh, separators=(",", ":")).encode("utf-8")
    json_stale = json.dumps(stale, separators=(",", ":")).encode("utf-8")
    count = payload.get("count")
    if count is None:
        count = len(payload.get("satellites") or [])
    return {
        "fetched_at": payload.get("fetched_at"),
        "count": count,
        "json_fresh": json_fresh,
        "json_stale": json_stale,
        "gzip_fresh": gzip.compress(json_fresh, compresslevel=6),
        "gzip_stale": gzip.compress(json_stale, compresslevel=6),
    }


def _persist_satellite_http(group: str, doc: dict):
    blob = {
        "fetched_at": doc.get("fetched_at"),
        "count": doc.get("count"),
        "gzip_fresh": base64.b64encode(doc["gzip_fresh"]).decode("ascii"),
        "gzip_stale": base64.b64encode(doc["gzip_stale"]).decode("ascii"),
    }
    set_cached_data(_satellite_http_cache_key(group), blob, ttl=SATELLITES_STALE_TTL)


def _remember_satellite_http(group: str, payload: dict, persist: bool = True) -> dict:
    """Keep pre-rendered response bytes so later requests do not re-serialize."""
    with _satellite_refresh_lock:
        existing = _local_satellite_http.get(group)
        if (
            existing
            and existing.get("gzip_fresh")
            and existing.get("fetched_at") == payload.get("fetched_at")
        ):
            return existing
        doc = _render_satellite_http(payload)
        _local_satellite_http[group] = doc
    if not persist:
        return doc
    if _background_enabled:
        threading.Thread(
            target=_persist_satellite_http,
            args=(group, doc),
            daemon=True,
            name=f"sat-http-{group}",
        ).start()
    else:
        _persist_satellite_http(group, doc)
    return doc


def _http_doc_usable(doc) -> bool:
    return isinstance(doc, dict) and doc.get("gzip_fresh") and doc.get("gzip_stale")


def _load_satellite_http(group: str, expected_fetched_at):
    """Load pre-rendered bytes. Reject a blob from a different fetch."""
    cached = get_cached_data(_satellite_http_cache_key(group))
    if not isinstance(cached, dict):
        return None
    if expected_fetched_at is not None and cached.get("fetched_at") != expected_fetched_at:
        return None
    try:
        gzip_fresh = base64.b64decode(cached["gzip_fresh"])
        gzip_stale = base64.b64decode(cached["gzip_stale"])
        doc = {
            "fetched_at": cached.get("fetched_at"),
            "count": cached.get("count"),
            "gzip_fresh": gzip_fresh,
            "gzip_stale": gzip_stale,
            "json_fresh": gzip.decompress(gzip_fresh),
            "json_stale": gzip.decompress(gzip_stale),
        }
    except Exception:
        return None
    _local_satellite_http[group] = doc
    return doc


def _http_doc_matching(group: str, fetched_at):
    doc = _local_satellite_http.get(group)
    if _http_doc_usable(doc) and doc.get("fetched_at") == fetched_at:
        return doc
    return _load_satellite_http(group, fetched_at)


def _http_doc_for_payload(group: str, payload: dict):
    """Bytes for this payload. A mismatched rendering is rebuilt."""
    doc = _http_doc_matching(group, payload.get("fetched_at"))
    if doc is not None:
        return doc
    return _remember_satellite_http(group, payload, persist=True)


def _read_satellite_http(group: str):
    """Pre-rendered bytes for the same fetch the catalog cache describes.

    Without Redis, a missing in-process catalog still serves a stored HTTP
    blob (cold-process fast path). With Redis, bytes are used only when their
    ``fetched_at`` is the shared stamp; otherwise they are rendered from the
    payload catalog so meta and the globe cannot disagree.
    """
    if not r:
        local = _local_satellites.get(group)
        if isinstance(local, dict) and local.get("satellites") is not None:
            return _http_doc_for_payload(group, local)
        return _load_satellite_http(group, None)

    stamp = _read_satellite_stamp(group)
    expected = stamp.get("fetched_at") if stamp else None
    local = _local_satellites.get(group)
    # Same rule as the catalog read: process memory wins only when it is not
    # older than the shared stamp. Otherwise the pre-rendered body has to be
    # that stamp's fetch, which is what /satellites/meta will describe.
    if (
        isinstance(local, dict)
        and local.get("satellites") is not None
        and _fetched_at_ge(local.get("fetched_at"), expected)
    ):
        return _http_doc_for_payload(group, local)
    if expected:
        doc = _http_doc_matching(group, expected)
        if doc is not None:
            return doc
    catalog = _read_satellite_cache(group)
    if catalog is not None:
        return _http_doc_for_payload(group, catalog)
    # No shared generation. A legacy HTTP blob is still the only catalog.
    if expected:
        return None
    return _load_satellite_http(group, None)


# The big list responses are the same bytes for every client until their data changes,
# but each request used to rebuild, JSON-encode and gzip them: about 60 ms of CPU for
# the 170 KB launch list on this dyno, which capped it near 120 requests a second
# while the small routes managed 600. The bytes are now built once per version of the
# data and for at most PREBUILT_JSON_MAX_AGE_SEC, so a change made in place still
# shows up within that time.
PREBUILT_JSON_MAX_AGE_SEC = 15
_prebuilt_json = {}
_prebuilt_json_lock = threading.Lock()


def _prebuilt_json_response(name, version, build, request: Request):
    """The JSON for `build()`, serialized and gzipped once per `(version, time window)`."""
    version = (version, int(time.time() // PREBUILT_JSON_MAX_AGE_SEC))
    entry = _prebuilt_json.get(name)
    if entry is None or entry[0] != version:
        with _prebuilt_json_lock:
            entry = _prebuilt_json.get(name)
            if entry is None or entry[0] != version:
                body = json.dumps(
                    jsonable_encoder(build()),
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                entry = (version, body, gzip.compress(body, compresslevel=6), _weak_etag(body))
                _prebuilt_json[name] = entry
    etag = entry[3]
    if _etag_matches(request, etag):
        return _not_modified_response(etag)
    headers = {"ETag": etag}
    content = entry[1]
    if _client_accepts_gzip(request):
        # The gzip middleware leaves an already encoded response alone, Vary included.
        headers.update({"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        content = entry[2]
    return Response(content=content, media_type="application/json", headers=headers)


def _weak_etag(*parts) -> str:
    """A weak validator: the gzip and plain bodies of one document share it."""
    digest = hashlib.sha1()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else str(part).encode("utf-8"))
        digest.update(b"\0")
    return f'W/"{digest.hexdigest()[:20]}"'


def _etag_matches(request: Request, etag: str) -> bool:
    """True when the client's If-None-Match names this document (weak comparison)."""
    if request is None or not etag:
        return False
    sent = request.headers.get("if-none-match")
    if not sent:
        return False
    if sent.strip() == "*":
        return True
    wanted = etag[2:] if etag.startswith("W/") else etag
    for candidate in sent.split(","):
        candidate = candidate.strip()
        if candidate.startswith("W/"):
            candidate = candidate[2:]
        if candidate == wanted:
            return True
    return False


def _not_modified_response(etag: str, extra_headers=None) -> Response:
    headers = {"ETag": etag, "Vary": "Accept-Encoding"}
    headers.update(extra_headers or {})
    return Response(status_code=304, headers=headers)


def _client_accepts_gzip(request: Request) -> bool:
    if request is None:
        return False
    accept = request.headers.get("accept-encoding") or ""
    return "gzip" in accept.lower()


def _encoded_satellite_response(doc: dict, request: Request, *, stale: bool, cache_state: str):
    # The catalog's bytes change only with `fetched_at` and the stale flag, so those
    # two name the document: a client holding it is spared the ~650 KB Starlink body.
    etag = _weak_etag("satellites", doc.get("fetched_at"), doc.get("count"), bool(stale))
    if doc.get("fetched_at") and _etag_matches(request, etag):
        return _not_modified_response(etag, {"X-Satellite-Cache": cache_state})
    use_gzip = _client_accepts_gzip(request)
    content = doc["gzip_stale" if stale else "gzip_fresh"] if use_gzip else doc[
        "json_stale" if stale else "json_fresh"
    ]
    headers = {
        "Vary": "Accept-Encoding",
        "X-Satellite-Cache": cache_state,
    }
    if doc.get("fetched_at"):
        headers["ETag"] = etag
    if use_gzip:
        headers["Content-Encoding"] = "gzip"
    return Response(content=content, media_type="application/json", headers=headers)


def _schedule_satellite_refresh(group: str):
    """One background CelesTrak refresh per group. Never blocks the request."""
    if not _background_enabled:
        return
    now = time.monotonic()
    with _satellite_refresh_lock:
        if group in _satellite_refresh_inflight:
            return
        if now < _satellite_refresh_after.get(group, 0):
            return
        _satellite_refresh_inflight.add(group)
        _satellite_refresh_after[group] = now + SATELLITES_REFRESH_COOLDOWN_SEC

    def _run():
        try:
            print(f"Background satellite GP refresh starting for {group}")
            refresh_satellites_internal(group)
        except Exception as exc:
            print(f"Background satellite GP refresh failed for {group}: {exc}")
        finally:
            with _satellite_refresh_lock:
                _satellite_refresh_inflight.discard(group)

    threading.Thread(target=_run, daemon=True, name=f"sat-refresh-{group}").start()


def _write_satellite_cache(group: str, payload: dict):
    """Publish one catalog. The stamp moves only after the payload is stored.

    Process memory is updated after Redis so a concurrent reader on this dyno
    reloads the payload that was just written instead of advertising a fetch
    the other dynos cannot see. The pre-rendered HTTP body is that same fetch.
    """
    stored = set_cached_data(_satellite_cache_key(group), payload, ttl=SATELLITES_STALE_TTL)
    if stored:
        _write_satellite_stamp(group, payload)
    _local_satellites[group] = payload
    _remember_satellite_http(group, payload, persist=True)


def _satellite_payload(group: str, satellites: list, stale: bool = False, source: str = "celestrak") -> dict:
    return {
        "group": group,
        "fetched_at": _utc_isoformat(),
        "ttl_seconds": SATELLITES_CACHE_TTL,
        "count": len(satellites),
        "stale": stale,
        "source": source or "celestrak",
        "note": SATELLITE_NOTE,
        "satellites": satellites,
    }


def _run_with_deadline(fn, seconds: float):
    """Run ``fn`` and abandon the wait when the wall clock expires.

    ``requests`` timeouts are per socket read. A slow trickle still completes
    them and can sit on a dyno until Heroku's router kills the HTTP request.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=seconds)
    except FuturesTimeout:
        raise TimeoutError(f"operation exceeded {seconds:.0f}s") from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def normalize_space_track_gp(item):
    """Map a Space-Track GP JSON object onto the OMM fields this app already uses.

    Returns None when the row is not a Starlink with a catalog number and epoch.
    Numeric fields may arrive as strings; they are coerced. Positions are not
    invented: rows that cannot be parsed are dropped.
    """
    if not isinstance(item, dict):
        return None
    name = str(item.get("OBJECT_NAME") or "").strip()
    if not name.upper().startswith("STARLINK"):
        return None
    norad = _norad_int(item.get("NORAD_CAT_ID"))
    epoch = str(item.get("EPOCH") or "").strip()
    if norad is None or not epoch:
        return None
    omm = {
        "OBJECT_NAME": name,
        "NORAD_CAT_ID": norad,
        "EPOCH": epoch.replace(" ", "T"),
    }
    object_id = str(item.get("OBJECT_ID") or "").strip()
    if object_id:
        omm["OBJECT_ID"] = object_id
    classification = str(item.get("CLASSIFICATION_TYPE") or "U").strip() or "U"
    omm["CLASSIFICATION_TYPE"] = classification[:1]
    for key in (
        "MEAN_MOTION",
        "ECCENTRICITY",
        "INCLINATION",
        "RA_OF_ASC_NODE",
        "ARG_OF_PERICENTER",
        "MEAN_ANOMALY",
        "BSTAR",
        "MEAN_MOTION_DOT",
        "MEAN_MOTION_DDOT",
    ):
        if item.get(key) in (None, ""):
            continue
        try:
            omm[key] = float(item.get(key))
        except (TypeError, ValueError):
            continue
    for key in ("EPHEMERIS_TYPE", "ELEMENT_SET_NO", "REV_AT_EPOCH"):
        if item.get(key) in (None, ""):
            continue
        try:
            omm[key] = int(float(item.get(key)))
        except (TypeError, ValueError):
            continue
    for key in ("TLE_LINE1", "TLE_LINE2"):
        line = str(item.get(key) or "").strip()
        if line:
            omm[key] = line
    return omm


def _log_space_track_unconfigured():
    global _space_track_unconfigured_logged
    if _space_track_unconfigured_logged:
        return
    _space_track_unconfigured_logged = True
    print(
        "Space-Track credentials not set "
        "(SPACE_TRACK_IDENTITY / SPACE_TRACK_PASSWORD); Starlink GP uses CelesTrak"
    )


def fetch_space_track_starlink_gp(deadline: float = None) -> list:
    """Download the current Starlink GP catalog from Space-Track as slim records."""
    if not _space_track.configured():
        _log_space_track_unconfigured()
        raise _SpaceTrackSkipped("credentials not configured")
    if not _space_track.gp_allowed():
        raise _SpaceTrackSkipped("hourly GP limit")
    if not _space_track.claim_gp_flight():
        raise _SpaceTrackSkipped("gp in flight")
    seconds = SATELLITES_GP_DEADLINE_SEC if deadline is None else deadline

    def _download():
        _space_track.note_gp_attempt()
        data = _space_track.get_json(SPACE_TRACK_STARLINK_GP_PATH, timeout=seconds)
        if not isinstance(data, list):
            raise _SpaceTrackError("GP JSON was not a list")
        satellites = []
        for item in data:
            omm = normalize_space_track_gp(item)
            if omm is None:
                continue
            satellites.append(slim_gp_record(omm))
        if not satellites:
            raise _SpaceTrackError("GP query returned no Starlink records")
        return satellites

    # The claim stays held until the caller publishes the catalog. Releasing
    # it here would let another dyno fall through to CelesTrak in the gap
    # before Redis has this fetch.
    try:
        try:
            satellites = _run_with_deadline(_download, seconds)
        except TimeoutError:
            print(f"Space-Track GP deadline ({seconds:.0f}s) exceeded for starlink")
            raise
        _space_track.note_gp_success()
        print(f"Space-Track GP starlink records={len(satellites)}")
        return satellites
    except Exception:
        _space_track.release_gp_flight()
        raise


def _fetch_satellite_gp(group: str, deadline: float = None):
    """Return ``(satellites, source)``.

    Starlink tries Space-Track first. Any other allowlisted group stays on
    CelesTrak: Space-Track allows one GP-class download per hour, and that
    budget is the Starlink catalog. A failed Starlink query still falls
    through to CelesTrak with whatever deadline remains.
    """
    started = time.monotonic()
    budget = deadline
    space_error = None
    if group == "starlink":
        try:
            return fetch_space_track_starlink_gp(deadline=budget), "space-track"
        except _SpaceTrackSkipped as exc:
            reason = str(exc)
            # Another dyno is already using this hour's GP query. A backoff
            # or hourly skip must not publish a second catalog via CelesTrak
            # while that download is still in flight.
            if "in flight" in reason or _space_track.gp_flight_in_progress():
                raise _SpaceTrackSkipped("gp in flight")
            if "hourly" in reason:
                print(f"Space-Track GP skipped for starlink: {exc}")
        except Exception as exc:
            space_error = _redact_space_track_secret(exc)
            print(f"Space-Track GP failed for starlink: {space_error}")
        if budget is not None:
            budget = max(0.1, budget - (time.monotonic() - started))
    try:
        return fetch_celestrak_gp(group, deadline=budget), "celestrak"
    except Exception as exc:
        if space_error:
            raise RuntimeError(
                f"Space-Track GP failed ({space_error}); "
                f"CelesTrak GP failed ({_redact_space_track_secret(exc)})"
            ) from None
        raise


def fetch_celestrak_gp(group: str, deadline: float = None) -> list:
    """Fetch GP/OMM JSON for an allowlisted CelesTrak group and slim it."""
    seconds = SATELLITES_GP_DEADLINE_SEC if deadline is None else deadline
    increment_metric("api_calls")

    def _download():
        params = {"GROUP": group, "FORMAT": "JSON"}
        response = requests.get(
            CELESTRAK_GP_URL,
            params=params,
            headers=CELESTRAK_HEADERS,
            timeout=SATELLITES_FETCH_TIMEOUT,
        )
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError as exc:
            raise ValueError("CelesTrak returned non-JSON GP data") from exc
        if not isinstance(data, list):
            raise ValueError("CelesTrak GP JSON was not a list")
        satellites = []
        for item in data:
            if not isinstance(item, dict) or item.get("NORAD_CAT_ID") is None:
                continue
            satellites.append(slim_gp_record(item))
        if not satellites:
            raise ValueError(f"CelesTrak returned no GP records for group={group}")
        return satellites

    try:
        return _run_with_deadline(_download, seconds)
    except TimeoutError:
        print(f"CelesTrak GP deadline ({seconds:.0f}s) exceeded for group={group}")
        raise


def _refresh_satellites_uncached(group: str, force: bool = False, deadline: float = None):
    cached = _read_satellite_cache(group)
    if not force and cached and satellite_cache_is_fresh(cached):
        # Another dyno may already have published this fetch. Keep the
        # pre-rendered body on the same fetched_at and do not pull again.
        _remember_satellite_http(group, cached, persist=False)
        return _present_satellite_payload(cached, stale=False)

    try:
        try:
            satellites, source = _fetch_satellite_gp(group, deadline=deadline)
            payload = _satellite_payload(group, satellites, stale=False, source=source)
            _write_satellite_cache(group, payload)
            return payload
        except Exception as exc:
            print(f"Error fetching satellite GP for {group}: {_redact_space_track_secret(exc)}")
            if cached and cached.get("satellites") is not None:
                _note_satellite_staleness(
                    cached, kind="gp", name=group, refresh_failed=True
                )
                return _present_satellite_payload(cached, stale=True)
            raise
    finally:
        # Cover the success path. Failures release inside the Space-Track
        # fetch so a CelesTrak fallback is not stuck behind the claim.
        _space_track.release_gp_flight()


def refresh_satellites_internal(
    group: str = "starlink",
    force: bool = False,
    wait_timeout: float = None,
    deadline: float = None,
):
    """Load the shared GP catalog or refresh it (single-flight per group).

    The Redis lock is the cross-dyno flight. A waiter that does not run the
    refresh re-reads the shared catalog instead of keeping its own memory.
    """
    group = _normalize_satellite_group(group)

    def _do():
        result = _redis_single_flight(
            f"satellites_{group}",
            lambda: _refresh_satellites_uncached(group, force=force, deadline=deadline),
            wait_timeout=wait_timeout,
        )
        if isinstance(result, dict) and result.get("satellites") is not None:
            return result
        cached = _read_satellite_cache(group)
        if cached and cached.get("satellites") is not None:
            return _present_satellite_payload(
                cached, stale=not satellite_cache_is_fresh(cached)
            )
        if result is None and wait_timeout is not None:
            raise TimeoutError(
                f"Satellite GP refresh for {group} exceeded the request budget"
            )
        return result

    return _get_satellite_flight(group).do(_do, wait_timeout=wait_timeout)


def _resolve_satellite_payload(group: str, force: bool = False):
    """Return ``(payload, cache_state)``.

    A stored catalog is returned immediately, fresh or stale. CelesTrak runs
    on the request only when the cache is empty (bounded) or ``force`` is set.
    """
    if not force:
        cached = _read_satellite_cache(group)
        if cached and cached.get("satellites") is not None:
            fresh = satellite_cache_is_fresh(cached)
            if not fresh:
                _schedule_satellite_refresh(group)
            state = "hit" if fresh else "stale"
            return _present_satellite_payload(cached, stale=not fresh), state
    payload = refresh_satellites_internal(
        group,
        force=force,
        wait_timeout=SATELLITES_REQUEST_BUDGET_SEC,
        deadline=SATELLITES_REQUEST_BUDGET_SEC,
    )
    if not isinstance(payload, dict) or payload.get("satellites") is None:
        raise TimeoutError(f"Satellite GP unavailable for group={group}")
    return payload, "miss"


def _satellite_meta_from_payload(group: str, payload):
    age = satellite_age_seconds(payload) if payload else None
    count = 0
    fetched_at = None
    stale = True
    if payload:
        fetched_at = payload.get("fetched_at")
        count = payload.get("count")
        if count is None:
            count = len(payload.get("satellites") or [])
        stale = not satellite_cache_is_fresh(payload)
    return {
        "group": group,
        "fetched_at": fetched_at,
        "count": count,
        "ttl_seconds": SATELLITES_CACHE_TTL,
        "age_seconds": None if age is None else int(age),
        "stale": stale,
        "source": (payload or {}).get("source") or "celestrak",
        "note": SATELLITE_NOTE,
        "allowed_groups": list(SATELLITE_GROUPS),
    }


@app.get("/launches")
def get_launches(
    force: bool = False,
    include_raw: bool = False,
    full: bool = False,
    slim: bool = False,
    internal: bool = False,
    request: Request = None,
):
    """Launch list. Default payload is slim (no raw LL `all_data`).

    Matches what spacex-dashboard already does client-side (pop all_data).
    Convenience fields stay intact: mission, net, pad, video_url,
    trajectory_data on the next launch, etc.

    `?full=true` / `?include_raw=true` restore the legacy giant payload
    (LaunchBuddy fetchLaunchesFull). Raw blobs are hydrated from a side
    store for that response only — they are not kept in the list cache.
    `?slim=true` is an explicit alias for the default slim shape.
    """
    if not internal:
        increment_metric("total_requests")
    data = _load_launch_payload_or_503(force)
    if data and (data.get("upcoming") or data.get("previous")):
        increment_metric("cache_hits" if not force else "cache_misses")
    else:
        increment_metric("cache_misses")
    if full or include_raw:
        return _hydrate_launch_payload(data)
    if request is not None and not force:
        return _prebuilt_json_response(
            "launches_slim",
            (id(data), data.get("last_updated")),
            lambda: _slim_launch_payload(data, keep_next_trajectory=True),
            request,
        )
    return _slim_launch_payload(data, keep_next_trajectory=True)


@app.get("/launches_slim")
def get_launches_slim(force: bool = False, internal: bool = False, request: Request = None):
    """Dashboard-optimized endpoint that strips 'all_data'."""
    if not internal:
        increment_metric("total_requests")
    data = _load_launch_payload_or_503(force)
    if data and (data.get("upcoming") or data.get("previous")):
        increment_metric("cache_hits" if not force else "cache_misses")
        if request is not None and not force:
            return _prebuilt_json_response(
                "launches_slim",
                (id(data), data.get("last_updated")),
                lambda: _slim_launch_payload(data, keep_next_trajectory=True),
                request,
            )
        return _slim_launch_payload(data, keep_next_trajectory=True)
    increment_metric("cache_misses")
    return {"upcoming": [], "previous": [], "last_updated": None}


@app.get("/launch_raw/{launch_id}")
def get_launch_raw(
    launch_id: str,
    hot: Annotated[
        bool,
        Query(
            description=(
                "If true, refresh the current/next launch from Launch Library on a "
                "short stale-while-revalidate TTL (90s near liftoff, else 180s). Ignored for any other launch id."
            )
        ),
    ] = False,
    internal: bool = False,
):
    """Return the full Launch Library record for one launch.

    Default (no `hot`): leftover side-store / list blob, else one live LL GET.
    `?hot=1` on the current/next launch only: serve the short-lived hot cache, or one
    single-flight LL2 GET when that cache is stale. Other ids ignore `hot`.
    """
    if not internal:
        increment_metric("total_requests")
    if hot and _is_current_or_next_launch(launch_id):
        details, hit = _get_hot_launch_raw(launch_id)
    else:
        details, hit = _serve_cached_or_live_raw(launch_id)
    if hit:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return details if details else {"error": "Launch not found"}


def _canonical_weather_location(location: str):
    """The site key for a name in any letter case, or None for a name that is no site."""
    if location in DASHBOARD_LOCATIONS:
        return location
    folded = (location or "").strip().casefold()
    for name in WEATHER_LOCATIONS:
        if name.casefold() == folded:
            return name
    return None


def _get_weather_cached(location: str, force: bool = False):
    """Internal helper to fetch weather with v2 caching metadata."""
    known = _canonical_weather_location(location)
    if known is None:
        # A name that is no site can never be filled in, so it must not start a
        # refresh of every site (an 11 s request before this check).
        return {"error": f"Weather unavailable for {location}"}, False
    location = known
    if not force:
        data = _read_weather_loc(location)
        if data:
            if not data.get('forecast'):
                data['forecast'] = fetch_forecast(location)
                data = _finalize_weather(data)
                _set_weather_loc(location, data)
            return data, True

    payload = refresh_weather_internal(force=force)
    loc_data = (payload or {}).get("weather", {}).get(location)
    if loc_data:
        return loc_data, False
    return {"error": f"Weather unavailable for {location}"}, False


@app.get("/weather/{location}")
def get_weather(location: str, force: bool = False, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    res, is_hit = _get_weather_cached(location, force)
    if is_hit:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return res


# Nearby weather is cached per cell of this many degrees (0.1 is about 11 km), so
# devices in the same area share one METAR and forecast fetch per USER_WEATHER_TTL.
# Each request used to call both upstream services.
USER_WEATHER_CELL_DECIMALS = 1
USER_WEATHER_TTL = WEATHER_CACHE_TTL
USER_WEATHER_MEM_MAX = 512
_user_weather_mem = {}
_user_weather_lock = threading.Lock()
_user_weather_flights = {}


def _user_weather_key(lat, lon, station_id):
    station = (station_id or "").strip().upper()
    cell_lat = round(float(lat), USER_WEATHER_CELL_DECIMALS) + 0.0
    cell_lon = round(float(lon), USER_WEATHER_CELL_DECIMALS) + 0.0
    return f"user_weather_v1:{cell_lat:.{USER_WEATHER_CELL_DECIMALS}f}:{cell_lon:.{USER_WEATHER_CELL_DECIMALS}f}:{station}"


def _user_weather_held(key, allow_expired=False):
    with _user_weather_lock:
        entry = _user_weather_mem.get(key)
    if entry and (allow_expired or entry[1] > time.time()):
        return entry[0]
    return None


def _remember_user_weather(key, data):
    now = time.time()
    with _user_weather_lock:
        _user_weather_mem.pop(key, None)
        _user_weather_mem[key] = (data, now + USER_WEATHER_TTL)
        if len(_user_weather_mem) > USER_WEATHER_MEM_MAX:
            for stale in [k for k, (_d, expires) in _user_weather_mem.items() if expires <= now]:
                _user_weather_mem.pop(stale, None)
            while len(_user_weather_mem) > USER_WEATHER_MEM_MAX:
                _user_weather_mem.pop(next(iter(_user_weather_mem)))


def _fetch_user_weather(lat, lon, station_id):
    weather_data, forecast = _observation_and_forecast(
        {"station_id": station_id, "lat": lat, "lon": lon}, {"lat": lat, "lon": lon}
    )
    weather_data['forecast'] = forecast
    weather_data['last_updated'] = _utc_isoformat()
    return _finalize_weather(weather_data)


def _load_user_weather(lat, lon, station_id):
    """(weather, cache_hit) for the cell this location falls in."""
    key = _user_weather_key(lat, lon, station_id)
    held = _user_weather_held(key)
    if held is not None:
        return held, True
    shared = get_cached_data(key)
    if isinstance(shared, dict) and shared:
        _remember_user_weather(key, shared)
        return shared, True

    def _do():
        again = _user_weather_held(key)
        if again is not None:
            return again
        data = _fetch_user_weather(lat, lon, station_id)
        if isinstance(data, dict) and not data.get("error"):
            _remember_user_weather(key, data)
            set_cached_data(key, data, ttl=USER_WEATHER_TTL)
        return data

    with _user_weather_lock:
        flight = _user_weather_flights.get(key)
        if flight is None:
            if len(_user_weather_flights) > USER_WEATHER_MEM_MAX:
                _user_weather_flights.clear()
            flight = _SingleFlight()
            _user_weather_flights[key] = flight
    try:
        fresh = flight.do(_do, wait_timeout=20)
    except Exception as exc:
        print(f"User weather fetch error for {key}: {exc}")
        fresh = None
    if fresh is not None:
        return fresh, False
    # An upstream failure or a fetch still running: the last answer for this cell
    # beats an error.
    expired = _user_weather_held(key, allow_expired=True)
    if expired is not None:
        return expired, True
    raise HTTPException(
        status_code=503,
        detail="Weather temporarily unavailable",
        headers={"Retry-After": CACHE_UNAVAILABLE_RETRY_AFTER},
    )


@app.get("/user_weather")
def get_user_weather(lat: float, lon: float, station_id: str = None, internal: bool = False):
    """Retrieve weather (METAR + forecast) for a user-specified location.

    Answers are shared by everyone in the same ~11 km cell for five minutes.
    """
    if not internal:
        increment_metric("total_requests")
    weather_data, hit = _load_user_weather(lat, lon, station_id)
    increment_metric("cache_hits" if hit else "cache_misses")
    return weather_data


@app.get("/weather_all")
def get_all_weather(force: bool = False, internal: bool = False, request: Request = None):
    if not internal:
        increment_metric("total_requests")
    if force:
        increment_metric("cache_misses")
        return refresh_weather_internal(force=True)

    built = []

    def assemble():
        weather_payload = _load_weather_all(force=False)
        locations = list(weather_payload.get("weather", {}).keys())
        hit_count = sum(1 for loc in locations if weather_payload["weather"].get(loc, {}).get("last_updated"))
        if locations and hit_count == len(locations):
            increment_metric("cache_hits")
        else:
            increment_metric("cache_misses")
        built.append(True)
        return weather_payload

    if request is None:
        return assemble()
    # Site weather refreshes every two minutes; assembling it reads Redis once per
    # site, so the response is reused for PREBUILT_JSON_MAX_AGE_SEC.
    response = _prebuilt_json_response("weather_all", None, assemble, request)
    if not built:
        increment_metric("cache_hits")
    return response


@app.get(
    "/satellites/gp",
    tags=["Satellites"],
    summary="Cached CelesTrak GP / TLE for an allowlisted group",
)
def get_satellites_gp(
    group: str = Query("starlink", description="CelesTrak GROUP (allowlisted)"),
    force: bool = False,
    internal: bool = False,
    request: Request = None,
):
    """Return slim GP records for satellite.js / SGP4 (not live telemetry).

    Default `group=starlink`. One catalog is cached ~1 hour in Redis and
    mirrored in process memory; `/satellites/meta` and this route share its
    `fetched_at`. A stale copy is returned immediately and refreshed in the
    background. Starlink is fetched from Space-Track when credentials are
    configured (one GP-class pull per hour across dynos), then CelesTrak if
    that query fails. Other groups use CelesTrak. Upstream is contacted on
    the request only when nothing is cached, and that fetch is capped so
    Heroku's router does not turn it into a 503.
    Clients that send ``Accept-Encoding: gzip`` receive a gzip body.
    """
    if not internal:
        increment_metric("total_requests")
    group = _normalize_satellite_group(group)
    if request is not None and not force:
        doc = _read_satellite_http(group)
        if doc is None:
            cached = _read_satellite_cache(group)
            if cached and cached.get("satellites") is not None:
                doc = _remember_satellite_http(group, cached)
        if doc is not None:
            fresh = satellite_cache_is_fresh(doc)
            if not fresh:
                _schedule_satellite_refresh(group)
            state = "hit" if fresh else "stale"
            _note_satellite_staleness(doc, kind="gp", name=group)
            increment_metric("cache_hits")
            return _encoded_satellite_response(
                doc, request, stale=not fresh, cache_state=state
            )
    try:
        payload, state = _resolve_satellite_payload(group, force=force)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Satellite GP unavailable for group '{group}': {exc}",
        )
    if state == "miss":
        increment_metric("cache_misses")
    else:
        increment_metric("cache_hits")
    _note_satellite_staleness(payload, kind="gp", name=group)
    if request is None:
        return payload
    doc = _local_satellite_http.get(group)
    if (
        not isinstance(doc, dict)
        or not doc.get("gzip_fresh")
        or doc.get("fetched_at") != payload.get("fetched_at")
    ):
        doc = _remember_satellite_http(group, payload)
    return _encoded_satellite_response(
        doc,
        request,
        stale=bool(payload.get("stale")),
        cache_state=state,
    )


@app.get(
    "/satellites/starlink",
    tags=["Satellites"],
    summary="Cached Starlink GP / TLE (alias for /satellites/gp?group=starlink)",
)
def get_satellites_starlink(
    force: bool = False,
    internal: bool = False,
    request: Request = None,
):
    """Convenience alias for the Starlink CelesTrak group."""
    return get_satellites_gp(
        group="starlink", force=force, internal=internal, request=request
    )


@app.get(
    "/satellites/meta",
    tags=["Satellites"],
    summary="Cache metadata for a satellite GP group",
)
def get_satellites_meta(
    group: str = Query("starlink", description="CelesTrak GROUP (allowlisted)"),
    internal: bool = False,
):
    """fetched_at / count / ttl for the same catalog `/satellites/gp` serves."""
    if not internal:
        increment_metric("total_requests")
    group = _normalize_satellite_group(group)
    payload = _read_satellite_cache(group)
    if payload:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    _note_satellite_staleness(payload, kind="gp", name=group)
    return _satellite_meta_from_payload(group, payload)


def deployed_generation(text) -> Optional[str]:
    """`v3` when launch text contains `v3` or `group 31-` (Flight 14 / Group 31-1)."""
    blob = str(text or "").lower()
    if "v3" in blob or "group 31-" in blob:
        return "v3"
    return None


def _launch_blob(launch) -> str:
    if not isinstance(launch, dict):
        return ""
    return " ".join(
        str(launch.get(key) or "")
        for key in ("rocket", "mission", "name", "description")
    ).lower()


def _is_starship_launch_row(launch) -> bool:
    return "starship" in _launch_blob(launch)


def launched_v3_starships(upcoming, previous=None, now=None):
    """V3 / Group 31 Starship flights whose NET is at or before ``now``.

    A flight still in the future is excluded even when it is the closest NET.
    The same flight listed under both upcoming and previous is returned once,
    keyed by UTC launch date; the previous copy wins. Oldest NET first.
    A Starship that is not a V3 / Group 31 deployment is ignored.
    """
    now_utc = now or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    by_date = {}
    for launch in list(previous or []) + list(upcoming or []):
        if not isinstance(launch, dict) or not _is_starship_launch_row(launch):
            continue
        if deployed_generation(_launch_blob(launch)) != "v3":
            continue
        net = _parse_net_dt(launch.get("net"))
        if net is None or net > now_utc:
            continue
        date = net.date().isoformat()
        if date not in by_date:
            by_date[date] = launch
    return sorted(by_date.values(), key=lambda launch: _parse_net_dt(launch.get("net")))


def _parse_launch_date_param(value) -> str:
    text = str(value or "").strip()
    if len(text) >= 10:
        text = text[:10]
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="launch_date must be YYYY-MM-DD",
        )
    return text


def _norad_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _object_intdes(object_id):
    match = _INTDES_RE.match(str(object_id or "").strip())
    return match.group(1) if match else None


def _satcat_decayed(row) -> bool:
    return bool(str((row or {}).get("DECAY_DATE") or "").strip())


def slim_satcat_index(rows, *, now=None, extra_dates=()):
    """Keep non-decayed Starlink payloads, keyed by LAUNCH_DATE.

    Decayed objects, rocket bodies, and debris are dropped. Dates older than
    ``SATCAT_RECENT_DAYS`` are dropped unless listed in ``extra_dates`` (those
    keys are always present, even when empty, so a miss is not refetched).
    """
    if not isinstance(rows, list):
        raise ValueError("CelesTrak SATCAT JSON was not a list")
    now_utc = now or datetime.now(timezone.utc)
    cutoff = (now_utc.date() - timedelta(days=SATCAT_RECENT_DAYS)).isoformat()
    extras = {str(item)[:10] for item in extra_dates if item}
    dates = {extra: [] for extra in extras}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        norad = _norad_int(row.get("NORAD_CAT_ID"))
        if norad is None:
            continue
        launch_date = str(row.get("LAUNCH_DATE") or "")[:10]
        if len(launch_date) != 10:
            continue
        name = str(row.get("OBJECT_NAME") or "").strip()
        # Starship V3 flights stay in the slim index after SATCAT_RECENT_DAYS so
        # a later uncatalogued flight cannot inherit their catalogued MEME files.
        if (
            launch_date < cutoff
            and launch_date not in extras
            and not _post_falcon_starlink_name(name)
        ):
            continue
        if _satcat_decayed(row):
            continue
        obj_type = str(row.get("OBJECT_TYPE") or "").upper()
        if obj_type in ("R/B", "DEB"):
            continue
        if not name.upper().startswith("STARLINK"):
            continue
        key = (launch_date, norad)
        if key in seen:
            continue
        seen.add(key)
        dates.setdefault(launch_date, []).append({
            "name": name,
            "norad_id": norad,
            "object_id": str(row.get("OBJECT_ID") or ""),
        })
    for launch_date, items in dates.items():
        items.sort(key=lambda item: item.get("norad_id") or 0)
    return {"cutoff": cutoff, "dates": dates}


def _satcat_index_covers(index, launch_date) -> bool:
    if not isinstance(index, dict):
        return False
    cutoff = index.get("cutoff")
    dates = index.get("dates")
    if not cutoff or not isinstance(dates, dict):
        return False
    return launch_date >= cutoff or launch_date in dates


def _read_satcat_index():
    global _local_satcat_index
    local = _local_satcat_index
    if isinstance(local, dict) and isinstance(local.get("dates"), dict):
        return local
    cached = get_cached_data(SATCAT_RECENT_CACHE_KEY)
    if isinstance(cached, dict) and isinstance(cached.get("dates"), dict):
        _local_satcat_index = cached
        return cached
    return None


def _write_satcat_index(payload: dict):
    global _local_satcat_index
    _local_satcat_index = payload
    set_cached_data(SATCAT_RECENT_CACHE_KEY, payload, ttl=SATELLITES_STALE_TTL)


def _fetch_celestrak_satcat_rows() -> list:
    """Download CelesTrak SATCAT GROUP=starlink (JSON list)."""
    increment_metric("api_calls")
    # When Space-Track can take over, don't let a dead CelesTrak socket
    # consume the whole request budget before the fallback runs.
    timeout = SATELLITES_FETCH_TIMEOUT
    if _space_track.configured():
        timeout = min(timeout, 15)
    response = requests.get(
        CELESTRAK_SATCAT_URL,
        params={"GROUP": "starlink", "FORMAT": "JSON"},
        headers=CELESTRAK_HEADERS,
        timeout=timeout,
    )
    response.raise_for_status()
    try:
        data = response.json()
    except ValueError as exc:
        raise ValueError("CelesTrak returned non-JSON SATCAT data") from exc
    if not isinstance(data, list):
        raise ValueError("CelesTrak SATCAT JSON was not a list")
    return data


def _normalize_satcat_object_type(value) -> str:
    text = str(value or "").strip().upper()
    if text in ("R/B", "ROCKET BODY", "ROCKET_BODY"):
        return "R/B"
    if text in ("DEB", "DEBRIS"):
        return "DEB"
    if text in ("PAY", "PAYLOAD"):
        return "PAY"
    return text


def normalize_space_track_satcat(item):
    """Map a Space-Track SATCAT row onto the CelesTrak field names already indexed."""
    if not isinstance(item, dict):
        return None
    name = str(item.get("SATNAME") or item.get("OBJECT_NAME") or "").strip()
    norad = _norad_int(item.get("NORAD_CAT_ID"))
    if norad is None or not name.upper().startswith("STARLINK"):
        return None
    launch = item.get("LAUNCH")
    if launch in (None, ""):
        launch = item.get("LAUNCH_DATE") or ""
    decay = item.get("DECAY")
    if decay in (None, ""):
        decay = item.get("DECAY_DATE") or ""
    decay_text = str(decay or "").strip()
    if decay_text.lower() in ("null", "none"):
        decay_text = ""
    return {
        "OBJECT_NAME": name,
        "OBJECT_ID": str(item.get("INTLDES") or item.get("OBJECT_ID") or "").strip(),
        "NORAD_CAT_ID": norad,
        "OBJECT_TYPE": _normalize_satcat_object_type(item.get("OBJECT_TYPE")),
        "LAUNCH_DATE": str(launch)[:10],
        "DECAY_DATE": decay_text[:10] if decay_text else "",
    }


def fetch_space_track_starlink_satcat() -> list:
    """Starlink SATCAT via Space-Track. At most one successful pull per day."""
    if not _space_track.configured():
        raise _SpaceTrackSkipped("credentials not configured")
    if not _space_track.satcat_allowed():
        raise _SpaceTrackSkipped("daily SATCAT limit")
    _space_track.note_satcat_attempt()
    data = _space_track.get_json(
        SPACE_TRACK_STARLINK_SATCAT_PATH,
        timeout=SATELLITES_FETCH_TIMEOUT,
    )
    if not isinstance(data, list):
        raise _SpaceTrackError("SATCAT JSON was not a list")
    rows = []
    for item in data:
        row = normalize_space_track_satcat(item)
        if row is not None:
            rows.append(row)
    if not rows:
        raise _SpaceTrackError("SATCAT query returned no Starlink records")
    _space_track.note_satcat_success()
    print(f"Space-Track SATCAT starlink records={len(rows)}")
    return rows


def fetch_starlink_satcat_rows() -> list:
    """Starlink SATCAT. CelesTrak first; Space-Track only if that request fails.

    Space-Track's SATCAT class is limited to about one download per day, so it
    stays a backup for the deployed-feed catalog when CelesTrak HTTPS is down.
    """
    try:
        return _fetch_celestrak_satcat_rows()
    except Exception as celestrak_exc:
        if not _space_track.configured():
            raise
        try:
            return fetch_space_track_starlink_satcat()
        except Exception as space_exc:
            print(
                "Space-Track SATCAT failed: "
                f"{_redact_space_track_secret(space_exc)}"
            )
            raise RuntimeError(
                "CelesTrak SATCAT failed "
                f"({_redact_space_track_secret(celestrak_exc)}); "
                "Space-Track SATCAT failed "
                f"({_redact_space_track_secret(space_exc)})"
            ) from None


def _load_or_fetch_satcat_index(wanted_date: str, force: bool = False):
    """Return ``(index, index_is_stale)``. Raise if SATCAT is unreachable and uncached."""
    cached = None if force else _read_satcat_index()
    if (
        cached
        and satellite_cache_is_fresh(cached)
        and _satcat_index_covers(cached, wanted_date)
    ):
        return cached, False
    try:
        rows = fetch_starlink_satcat_rows()
        slim = slim_satcat_index(rows, extra_dates=[wanted_date])
        payload = {
            "fetched_at": _utc_isoformat(),
            "cutoff": slim["cutoff"],
            "dates": slim["dates"],
        }
        _write_satcat_index(payload)
        return payload, False
    except Exception as exc:
        print(f"Error fetching Starlink SATCAT: {_redact_space_track_secret(exc)}")
        fallback = cached or _read_satcat_index()
        if fallback and _satcat_index_covers(fallback, wanted_date):
            return fallback, True
        raise


def _get_satcat_index(wanted_date: str, force: bool = False):
    if not force:
        cached = _read_satcat_index()
        if (
            cached
            and satellite_cache_is_fresh(cached)
            and _satcat_index_covers(cached, wanted_date)
        ):
            return cached, False

    def _do():
        result = _redis_single_flight(
            "satellites_satcat_starlink",
            lambda: _load_or_fetch_satcat_index(wanted_date, force=force),
        )
        if result is None:
            fallback = _read_satcat_index()
            if fallback and _satcat_index_covers(fallback, wanted_date):
                return fallback, True
            raise RuntimeError("CelesTrak SATCAT unavailable")
        return result

    return _satcat_flight.do(_do)


def _catalog_rows_for_date(index, launch_date) -> list:
    dates = (index or {}).get("dates") or {}
    rows = list(dates.get(launch_date) or [])
    rows.sort(key=lambda row: _norad_int(row.get("norad_id")) or 0)
    return rows


def _cached_starlink_tle_index() -> dict:
    """NORAD → compact TLE record from the existing Starlink GP cache, if any."""
    payload = _read_satellite_cache("starlink")
    index = {}
    for sat in (payload or {}).get("satellites") or []:
        if not isinstance(sat, dict):
            continue
        norad = _norad_int(sat.get("norad_id"))
        if norad is None or not sat.get("tle_line1") or not sat.get("tle_line2"):
            continue
        index[norad] = {
            "name": sat.get("name") or "",
            "norad_id": norad,
            "tle_line1": sat["tle_line1"],
            "tle_line2": sat["tle_line2"],
        }
    return index


def _fetch_gp_omm_list(url: str, params: dict) -> list:
    increment_metric("api_calls")
    response = requests.get(
        url,
        params=params,
        headers=CELESTRAK_HEADERS,
        timeout=SATELLITES_FETCH_TIMEOUT,
    )
    response.raise_for_status()
    try:
        data = response.json()
    except ValueError as exc:
        raise ValueError("CelesTrak returned non-JSON GP data") from exc
    if not isinstance(data, list):
        raise ValueError("CelesTrak GP JSON was not a list")
    return [item for item in data if isinstance(item, dict)]


def _merge_gp_omm(best: dict, rows) -> dict:
    for omm in rows or []:
        norad = _norad_int((omm or {}).get("NORAD_CAT_ID"))
        if norad is None:
            continue
        prev = best.get(norad)
        if prev is None or str(omm.get("EPOCH") or "") > str(prev.get("EPOCH") or ""):
            best[norad] = omm
    return best


def fetch_gp_by_intdes(intdes: str, needed_norads) -> dict:
    """Best OMM per NORAD for one launch designator.

    Main GP is enough when it already covers ``needed_norads``. Supplemental
    GP is only fetched for catalog numbers the main set does not have.
    Space-Track allows one GP-class download per hour; that query is the
    Starlink catalog. Per-launch gaps stay on CelesTrak.
    """
    needed = {n for n in (_norad_int(item) for item in needed_norads) if n is not None}
    best = {}
    for url in (CELESTRAK_GP_URL, CELESTRAK_SUP_GP_URL):
        if needed and needed <= set(best):
            break
        try:
            rows = _fetch_gp_omm_list(url, {"INTDES": intdes, "FORMAT": "JSON"})
        except Exception as exc:
            print(f"CelesTrak GP INTDES {intdes} failed for {url}: {exc}")
            continue
        _merge_gp_omm(best, rows)
    return best


def fetch_gp_by_catnr(norad) -> dict:
    """Best OMM for one catalog number. Main GP, then supplemental."""
    wanted = _norad_int(norad)
    if wanted is None:
        return None
    best = {}
    for url in (CELESTRAK_GP_URL, CELESTRAK_SUP_GP_URL):
        if wanted in best:
            break
        try:
            rows = _fetch_gp_omm_list(url, {"CATNR": wanted, "FORMAT": "JSON"})
        except Exception as exc:
            print(f"CelesTrak GP CATNR {wanted} failed for {url}: {exc}")
            continue
        _merge_gp_omm(best, rows)
    return best.get(wanted)


def _gp_records_for_intdes(intdes: str) -> dict:
    """Every GP object for one launch, main set plus supplemental.

    SATCAT ``GROUP=starlink`` can omit a still-in-orbit payload that INTDES
    still lists (STARLINK-40096 / NORAD 101358 on 2026-256).
    """
    best = {}
    for url in (CELESTRAK_GP_URL, CELESTRAK_SUP_GP_URL):
        try:
            rows = _fetch_gp_omm_list(url, {"INTDES": intdes, "FORMAT": "JSON"})
        except Exception as exc:
            print(f"CelesTrak GP INTDES {intdes} failed for {url}: {exc}")
            continue
        _merge_gp_omm(best, rows)
    return best


def _join_deployed_tles(catalog_rows, generation) -> list:
    """Real GP TLEs for SATCAT rows only. Catalog misses stay unmatched."""
    index = _cached_starlink_tle_index()
    missing_by_intdes = {}
    for row in catalog_rows:
        norad = _norad_int(row.get("norad_id"))
        if norad is None:
            continue
        if norad in index:
            continue
        intdes = _object_intdes(row.get("object_id"))
        if not intdes:
            continue
        missing_by_intdes.setdefault(intdes, []).append(norad)

    ordered = sorted(missing_by_intdes.items(), key=lambda item: len(item[1]), reverse=True)
    for intdes, norads in ordered[:DEPLOYED_INTDES_CAP]:
        found = fetch_gp_by_intdes(intdes, norads)
        allowed = set(norads)
        for norad, omm in found.items():
            if norad not in allowed or norad in index:
                continue
            slim = slim_gp_record(omm)
            if slim.get("tle_line1") and slim.get("tle_line2"):
                index[norad] = slim

    satellites = []
    for row in catalog_rows:
        norad = _norad_int(row.get("norad_id"))
        sat = index.get(norad) if norad is not None else None
        if not sat or not sat.get("tle_line1") or not sat.get("tle_line2"):
            continue
        record = {
            "name": sat.get("name") or row.get("name") or "",
            "norad_id": norad,
            "tle_line1": sat["tle_line1"],
            "tle_line2": sat["tle_line2"],
        }
        if generation:
            record["generation"] = generation
        satellites.append(record)
        if len(satellites) >= DEPLOYED_SAT_CAP:
            break
    return satellites


def _recover_satcat_omissions(catalog_rows, satellites, generation):
    """Add Starlink payloads that INTDES GP lists and SATCAT GROUP omitted.

    CelesTrak's ``GROUP=starlink`` feed dropped STARLINK-40096 (NORAD 101358)
    while the object stayed in orbit and ``gp.php?INTDES=2026-256`` still
    returned it. Positions come from that catalog TLE, never from a guess.
    """
    have_norad = set()
    have_name = set()
    for sat in satellites or []:
        norad = _norad_int((sat or {}).get("norad_id"))
        if norad:
            have_norad.add(norad)
        name = str((sat or {}).get("name") or "").strip().upper()
        if name:
            have_name.add(name)
    intdes_seen = []
    for row in catalog_rows or []:
        intdes = _object_intdes((row or {}).get("object_id"))
        if intdes and intdes not in intdes_seen:
            intdes_seen.append(intdes)
    extra_rows = []
    extra_sats = []
    for intdes in intdes_seen[:DEPLOYED_INTDES_CAP]:
        found = _gp_records_for_intdes(intdes)
        for norad, omm in sorted(found.items()):
            name = str((omm or {}).get("OBJECT_NAME") or "").strip()
            if not _starlink_payload_name(name):
                continue
            if norad in have_norad or name.upper() in have_name:
                continue
            slim = slim_gp_record(omm)
            if not slim.get("tle_line1") or not slim.get("tle_line2"):
                continue
            record = {
                "name": slim.get("name") or name,
                "norad_id": norad,
                "tle_line1": slim["tle_line1"],
                "tle_line2": slim["tle_line2"],
            }
            if generation:
                record["generation"] = generation
            extra_sats.append(record)
            extra_rows.append({
                "name": record["name"],
                "norad_id": norad,
                "object_id": str(omm.get("OBJECT_ID") or ""),
            })
            have_norad.add(norad)
            have_name.add(record["name"].upper())
            if len(satellites or []) + len(extra_sats) >= DEPLOYED_SAT_CAP:
                break
        if len(satellites or []) + len(extra_sats) >= DEPLOYED_SAT_CAP:
            break
    if not extra_sats:
        return list(catalog_rows or []), list(satellites or [])
    merged_rows = list(catalog_rows or []) + extra_rows
    merged_rows.sort(key=lambda row: _norad_int(row.get("norad_id")) or 0)
    merged_sats = list(satellites or []) + extra_sats
    merged_sats.sort(key=lambda sat: _norad_int(sat.get("norad_id")) or 0)
    return merged_rows, merged_sats


def _gmst_rad(dt: datetime) -> float:
    """Greenwich mean sidereal time, radians. Matches the dashboard's Vallado form."""
    dt = dt.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    day = (
        dt.day
        + (dt.hour + dt.minute / 60.0 + dt.second / 3600.0 + dt.microsecond / 3.6e9) / 24.0
    )
    jd = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + day + b - 1524.5
    tut1 = (jd - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * tut1
        + 0.093104 * tut1 * tut1
        - 6.2e-6 * tut1 * tut1 * tut1
    )
    return math.radians((gmst_sec % 86400.0) / 240.0)


def _teme_to_ecef(r, dt: datetime):
    """Rotate an inertial position into ECEF. z is the Earth axis, so it is unchanged."""
    theta = _gmst_rad(dt)
    c, s = math.cos(theta), math.sin(theta)
    x, y, z = r
    return (c * x + s * y, -s * x + c * y, z)


def _ecef_to_geodetic(x: float, y: float, z: float):
    """WGS84 latitude (deg), longitude (deg), altitude (km)."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - _WGS84_E2))
    alt = 0.0
    for _ in range(6):
        sin_lat = math.sin(lat)
        n = _WGS84_A_KM / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
        cos_lat = math.cos(lat)
        if abs(cos_lat) < 1e-8:
            alt = abs(z) - _WGS84_A_KM * (1.0 - 1.0 / 298.257223563)
        else:
            alt = p / cos_lat - n
        lat = math.atan2(z, p * (1.0 - _WGS84_E2 * n / (n + alt)))
    return (
        math.degrees(lat),
        (math.degrees(lon) + 180.0) % 360.0 - 180.0,
        alt,
    )


def _inertial_to_kepler(r, v) -> Optional[dict]:
    """Osculating Keplerian elements from an inertial state (km, km/s)."""
    rx, ry, rz = r
    vx, vy, vz = v
    rmag = math.sqrt(rx * rx + ry * ry + rz * rz)
    vmag2 = vx * vx + vy * vy + vz * vz
    if rmag < 6000.0 or vmag2 <= 0.0:
        return None
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    hmag = math.sqrt(hx * hx + hy * hy + hz * hz)
    if hmag < 1e-6:
        return None
    nx, ny = -hy, hx
    nmag = math.hypot(nx, ny)
    rdotv = rx * vx + ry * vy + rz * vz
    mu_over_r = _EARTH_MU_KM3_S2 / rmag
    ex = ((vmag2 - mu_over_r) * rx - rdotv * vx) / _EARTH_MU_KM3_S2
    ey = ((vmag2 - mu_over_r) * ry - rdotv * vy) / _EARTH_MU_KM3_S2
    ez = ((vmag2 - mu_over_r) * rz - rdotv * vz) / _EARTH_MU_KM3_S2
    ecc = math.sqrt(ex * ex + ey * ey + ez * ez)
    energy = vmag2 / 2.0 - _EARTH_MU_KM3_S2 / rmag
    if energy >= 0.0 or ecc >= 0.9:
        return None
    sma = -_EARTH_MU_KM3_S2 / (2.0 * energy)
    inc = math.acos(max(-1.0, min(1.0, hz / hmag)))
    if nmag < 1e-8:
        raan = 0.0
    else:
        raan = math.acos(max(-1.0, min(1.0, nx / nmag)))
        if ny < 0.0:
            raan = 2.0 * math.pi - raan
    if nmag < 1e-8 or ecc < 1e-8:
        argp = 0.0
    else:
        argp = math.acos(max(-1.0, min(1.0, (nx * ex + ny * ey) / (nmag * ecc))))
        if ez < 0.0:
            argp = 2.0 * math.pi - argp
    if ecc < 1e-8:
        nu = 0.0
    else:
        nu = math.acos(max(-1.0, min(1.0, (ex * rx + ey * ry + ez * rz) / (ecc * rmag))))
        if rdotv < 0.0:
            nu = 2.0 * math.pi - nu
    cos_e = (ecc + math.cos(nu)) / (1.0 + ecc * math.cos(nu))
    sin_e = (
        math.sqrt(max(0.0, 1.0 - ecc * ecc)) * math.sin(nu)
        / (1.0 + ecc * math.cos(nu))
    )
    ecc_anom = math.atan2(sin_e, cos_e)
    mean_anom = (ecc_anom - ecc * math.sin(ecc_anom)) % (2.0 * math.pi)
    mean_motion = math.sqrt(_EARTH_MU_KM3_S2 / sma ** 3) * 86400.0 / (2.0 * math.pi)
    return {
        "ecc": ecc,
        "inc_deg": math.degrees(inc) % 360.0,
        "raan_deg": math.degrees(raan) % 360.0,
        "argp_deg": math.degrees(argp) % 360.0,
        "mean_anom_deg": math.degrees(mean_anom) % 360.0,
        "mean_motion": mean_motion,
    }


def _parse_meme_stamp(text: str):
    match = _MEME_STAMP_RE.search(text or "")
    if not match:
        return None
    try:
        return datetime.strptime(
            f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H:%M:%S"
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_meme_epoch(token: str):
    """Packed ``YYYYDDDHHMMSS.fff`` epoch from a MEME state row."""
    whole, _, frac = str(token).partition(".")
    if len(whole) < 13:
        return None
    try:
        year = int(whole[0:4])
        doy = int(whole[4:7])
        hh = int(whole[7:9])
        mm = int(whole[9:11])
        ss = int(whole[11:13])
        micro = int((frac + "000000")[:6]) if frac else 0
    except ValueError:
        return None
    if not (1 <= doy <= 366 and 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 60):
        return None
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=doy - 1, hours=hh, minutes=mm, seconds=ss, microseconds=micro
    )


def manifest_starlink_filenames(text: str) -> list:
    """Post-Falcon STARLINK filenames in MANIFEST order, one per id.

    The manifest lists the whole constellation. Only ids at or above
    ``SPACEX_POST_FALCON_STARLINK_ID_MIN`` are candidates; the ephemeris
    window is checked after the file header is read.
    """
    found = {}
    for match in _MANIFEST_NAME_RE.finditer(text or ""):
        filename, sid_text = match.group(1), match.group(2)
        try:
            sid = int(sid_text)
        except ValueError:
            continue
        if sid < SPACEX_POST_FALCON_STARLINK_ID_MIN:
            continue
        found[sid] = filename
    return [(sid, found[sid]) for sid in sorted(found)]


def manifest_filename_norad(filename, starlink_id=None):
    """Catalog NORAD from a MEME filename, or None when the file is still uncatalogued.

    Pre-catalog files repeat the STARLINK serial (``MEME_40075_STARLINK-40075_``)
    or carry a SpaceX internal id above the NORAD range. Catalogued files carry
    the real NORAD (``MEME_100862_STARLINK-40075_``).
    """
    match = _MANIFEST_FILE_RE.match(str(filename or "").rsplit("/", 1)[-1])
    if not match:
        return None
    try:
        catalog_id = int(match.group(1))
        sid = int(starlink_id) if starlink_id is not None else int(match.group(2))
    except (TypeError, ValueError):
        return None
    if catalog_id == sid:
        return None
    if catalog_id < 1 or catalog_id > NORAD_CATALOG_ID_MAX:
        return None
    return catalog_id


def _starlink_payload_name(name) -> bool:
    return bool(_STARLINK_PAYLOAD_RE.match(str(name or "").strip()))


def _post_falcon_starlink_name(name) -> bool:
    match = _STARLINK_PAYLOAD_RE.match(str(name or "").strip())
    if not match:
        return False
    try:
        return int(match.group(1)) >= SPACEX_POST_FALCON_STARLINK_ID_MIN
    except ValueError:
        return False


def _meme_window_covers(header: dict, launch_date: str, when: datetime = None) -> bool:
    """True when this MEME file belongs to the launch.

    The published window must include the launch calendar day, or it must have
    rolled forward (start on or after the launch day) and still cover ``when``.
    Files that start before the launch day are not this deployment.
    """
    try:
        day = datetime.strptime(launch_date, "%Y-%m-%d").date()
    except ValueError:
        return False
    start, stop = header.get("start"), header.get("stop")
    if start is not None and stop is not None:
        if start.date() <= day <= stop.date():
            return True
        moment = None
        if when is not None:
            aware = _as_utc(when)
            if aware is not None:
                moment = aware.date()
        roll_end = day + timedelta(days=MEME_ROLL_FORWARD_DAYS)
        if (
            moment is not None
            and day <= start.date() <= roll_end
            and start.date() <= moment <= stop.date()
        ):
            return True
        return False
    created = header.get("created")
    return bool(created and created.date() == day)


def _lerp_meme_state(prev: dict, nxt: dict, when: datetime) -> dict:
    span = (nxt["t"] - prev["t"]).total_seconds()
    if span <= 0.0:
        return prev
    frac = max(0.0, min(1.0, (when - prev["t"]).total_seconds() / span))
    rv = tuple(prev["rv"][i] + (nxt["rv"][i] - prev["rv"][i]) * frac for i in range(6))
    return {"t": when, "rv": rv}


def _select_meme_state(prev, nxt, when: datetime):
    """Interpolate inside the table. One step outside uses the nearest row."""
    if prev is not None and nxt is not None:
        return _lerp_meme_state(prev, nxt, when)
    if prev is not None and 0.0 <= (when - prev["t"]).total_seconds() <= 90.0:
        return prev
    if nxt is not None and 0.0 <= (nxt["t"] - when).total_seconds() <= 90.0:
        return nxt
    return None


def meme_state_from_lines(lines, launch_date: str, when: datetime):
    """Inertial state at ``when`` from a MEME file, or None if it does not apply.

    State rows are ``YYYYDDDHHMMSS x y z vx vy vz`` in km and km/s, inertial.
    The following three lines are a 6×6 UVW covariance and are ignored.
    Reading stops once a sample is past ``when``.
    """
    header = {"created": None, "start": None, "stop": None}
    prev = None
    nxt = None
    for raw in lines:
        if raw is None:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        line = str(raw).strip()
        if not line:
            continue
        if line.startswith("created:"):
            header["created"] = _parse_meme_stamp(line)
            continue
        if line.startswith("ephemeris_start:"):
            stamps = _MEME_STAMP_RE.findall(line)
            if stamps:
                header["start"] = _parse_meme_stamp(" ".join(stamps[0]))
            if len(stamps) > 1:
                header["stop"] = _parse_meme_stamp(" ".join(stamps[1]))
            # Reject before the state table so a streamed download can close.
            if header["start"] is not None and header["stop"] is not None:
                if not _meme_window_covers(header, launch_date, when):
                    return None
            continue
        match = _MEME_EPOCH_RE.match(line)
        if not match:
            continue
        stamp = _parse_meme_epoch(match.group("epoch"))
        if stamp is None:
            continue
        try:
            rv = tuple(float(match.group(key)) for key in ("x", "y", "z", "vx", "vy", "vz"))
        except ValueError:
            continue
        sample = {"t": stamp, "rv": rv}
        if stamp <= when:
            prev = sample
        else:
            nxt = sample
            break
    if not _meme_window_covers(header, launch_date, when):
        return None
    return _select_meme_state(prev, nxt, when)


def _lines_from_response(response):
    """Yield text lines. A test double may only set ``.text``."""
    iterator = getattr(response, "iter_lines", None)
    if callable(iterator):
        try:
            stream = iterator(decode_unicode=True)
            for line in stream:
                if isinstance(line, bytes):
                    yield line.decode("utf-8", "replace")
                elif isinstance(line, str):
                    yield line
                elif line is None:
                    continue
                else:
                    raise TypeError("non-text ephemeris line")
            return
        except TypeError:
            pass
    text = getattr(response, "text", None)
    if isinstance(text, str):
        yield from text.splitlines()


def _as_utc(value):
    """Aware UTC datetime, or None.

    Duck-typed so a test can replace the ``datetime`` name without dropping
    timestamps that were built from the real class.
    """
    try:
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def _satellite_from_inertial_state(starlink_id: int, state: dict, generation):
    """Geodetic position plus an osculating TLE. No NORAD id is assigned."""
    rv = state.get("rv")
    when = _as_utc(state.get("t"))
    if not rv or len(rv) != 6 or when is None:
        return None
    r = rv[0:3]
    v = rv[3:6]
    elements = _inertial_to_kepler(r, v)
    if not elements:
        return None
    ecef = _teme_to_ecef(r, when)
    lat, lon, alt_km = _ecef_to_geodetic(*ecef)
    if not (100.0 <= alt_km <= 2500.0):
        return None
    # Catalog number 0 is only a TLE-format placeholder. It is not published
    # as norad_id — SpaceX has not been assigned one yet.
    omm = {
        "NORAD_CAT_ID": 0,
        "OBJECT_ID": "",
        "EPOCH": when.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "MEAN_MOTION": elements["mean_motion"],
        "ECCENTRICITY": elements["ecc"],
        "INCLINATION": elements["inc_deg"],
        "RA_OF_ASC_NODE": elements["raan_deg"],
        "ARG_OF_PERICENTER": elements["argp_deg"],
        "MEAN_ANOMALY": elements["mean_anom_deg"],
        "BSTAR": 0.0,
        "MEAN_MOTION_DOT": 0.0,
        "MEAN_MOTION_DDOT": 0.0,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 0,
    }
    line1, line2 = omm_to_tle_lines(omm)
    if not line1 or not line2:
        return None
    name = f"STARLINK-{int(starlink_id)}"
    record = {
        "name": name,
        "id": name,
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "alt_km": round(alt_km, 3),
        "epoch": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tle_line1": line1,
        "tle_line2": line2,
    }
    if generation:
        record["generation"] = generation
    return record


def _download_manifest_text() -> str:
    increment_metric("api_calls")
    response = requests.get(
        SPACEX_MANIFEST_URL,
        headers=SPACEX_EPHEM_HEADERS,
        timeout=SPACEX_EPHEM_FETCH_TIMEOUT,
    )
    response.raise_for_status()
    return response.text or ""


def _download_meme_satellite(filename, starlink_id, launch_date, when, generation):
    increment_metric("api_calls")
    response = requests.get(
        SPACEX_EPHEM_BASE + filename,
        headers=SPACEX_EPHEM_HEADERS,
        timeout=SPACEX_EPHEM_FETCH_TIMEOUT,
        stream=True,
    )
    try:
        response.raise_for_status()
        state = meme_state_from_lines(
            _lines_from_response(response), launch_date, when
        )
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    if not state:
        return None
    return _satellite_from_inertial_state(starlink_id, state, generation)


def _manifest_satellites_for_launch(launch_date: str, generation, when: datetime = None) -> list:
    """Download and parse post-Falcon MEME files whose window covers ``launch_date``."""
    satellites, _candidate_count = _manifest_scan_for_launch(
        launch_date, generation, when
    )
    return satellites


def _claim_starlink(norads, names, intdes_dates, date, norad=None, name=None, object_id=None):
    norad = _norad_int(norad)
    if norad:
        norads.setdefault(norad, date)
    text = str(name or "").strip().upper()
    if text:
        names.setdefault(text, date)
    intdes = _object_intdes(object_id)
    if intdes:
        intdes_dates.setdefault(intdes, date)


def _other_flight_manifest_claims(launch_date: str, satcat_index=None):
    """NORAD / name / INTDES owned by other catalogued post-Falcon flights."""
    norads = {}
    names = {}
    intdes_dates = {}
    dates = (satcat_index or {}).get("dates") or {}
    other_intdes = []
    this_intdes = []
    for date, rows in dates.items():
        for row in rows or []:
            name = (row or {}).get("name")
            if date == launch_date:
                intdes = _object_intdes((row or {}).get("object_id"))
                if intdes and intdes not in this_intdes:
                    this_intdes.append(intdes)
                continue
            if not _post_falcon_starlink_name(name):
                continue
            _claim_starlink(
                norads,
                names,
                intdes_dates,
                date,
                norad=(row or {}).get("norad_id"),
                name=name,
                object_id=(row or {}).get("object_id"),
            )
            intdes = _object_intdes((row or {}).get("object_id"))
            if intdes and intdes not in other_intdes:
                other_intdes.append(intdes)
    for intdes in this_intdes:
        intdes_dates.setdefault(intdes, launch_date)
    # INTDES GP still lists sats that GROUP=starlink SATCAT omitted.
    for intdes in other_intdes[:DEPLOYED_INTDES_CAP * 4]:
        owner = intdes_dates.get(intdes)
        if not owner or owner == launch_date:
            continue
        try:
            found = _gp_records_for_intdes(intdes)
        except Exception as exc:
            print(f"CelesTrak GP INTDES {intdes} claim lookup failed: {exc}")
            continue
        for norad, omm in found.items():
            name = str((omm or {}).get("OBJECT_NAME") or "").strip()
            if not _starlink_payload_name(name):
                continue
            _claim_starlink(
                norads,
                names,
                intdes_dates,
                owner,
                norad=norad,
                name=name,
                object_id=(omm or {}).get("OBJECT_ID"),
            )
    for date, payload in list(_local_deployed.items()):
        if date == launch_date or not isinstance(payload, dict):
            continue
        for sat in payload.get("satellites") or []:
            name = (sat or {}).get("name") or (sat or {}).get("id")
            if not _post_falcon_starlink_name(name):
                continue
            _claim_starlink(
                norads,
                names,
                intdes_dates,
                date,
                norad=(sat or {}).get("norad_id"),
                name=name,
            )
    return norads, names, intdes_dates


def _manifest_claimed_by_other_flight(sid, filename, launch_date, claims, catnr_cache):
    """True when this MEME file belongs to a different catalogued flight."""
    norads, names, intdes_dates = claims
    starlink_name = f"STARLINK-{int(sid)}"
    if names.get(starlink_name.upper()) not in (None, launch_date):
        return True
    norad = manifest_filename_norad(filename, sid)
    if norad and norads.get(norad) not in (None, launch_date):
        return True
    if not norad:
        return False
    if norad not in catnr_cache:
        catnr_cache[norad] = fetch_gp_by_catnr(norad)
    omm = catnr_cache.get(norad)
    if not omm:
        return False
    gp_name = str(omm.get("OBJECT_NAME") or "").strip().upper()
    if gp_name and names.get(gp_name) not in (None, launch_date):
        return True
    owner = intdes_dates.get(_object_intdes(omm.get("OBJECT_ID")))
    return bool(owner and owner != launch_date)


def _manifest_scan_for_launch(
    launch_date: str, generation, when: datetime = None, satcat_index=None
):
    """``(satellites, candidate_count)`` from the SpaceX public manifest.

    ``candidate_count`` is the number of post-Falcon files the manifest listed,
    so a caller can tell "manifest had nothing" from "manifest had files but
    none matched this launch". Files whose NORAD or STARLINK name already
    belongs to another catalogued flight are left off this date.
    """
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    raw_candidates = manifest_starlink_filenames(_download_manifest_text())
    if not raw_candidates:
        return [], 0
    if satcat_index is None:
        satcat_index = _read_satcat_index()
    claims = _other_flight_manifest_claims(launch_date, satcat_index)
    catnr_cache = {}
    candidates = [
        (sid, filename)
        for sid, filename in raw_candidates
        if not _manifest_claimed_by_other_flight(
            sid, filename, launch_date, claims, catnr_cache
        )
    ]
    if not candidates:
        return [], len(raw_candidates)
    satellites = []
    workers = min(SPACEX_EPHEM_CONCURRENCY, len(candidates))
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [
        pool.submit(
            _download_meme_satellite, filename, sid, launch_date, when, generation
        )
        for sid, filename in candidates
    ]
    try:
        for future in as_completed(futures, timeout=SPACEX_EPHEM_BUDGET_SEC):
            try:
                record = future.result()
            except Exception as exc:
                print(f"SpaceX ephemeris file failed: {exc}")
                continue
            if record:
                satellites.append(record)
    except TimeoutError:
        pending = [item for item in futures if not item.done()]
        print(
            f"SpaceX ephemeris budget exceeded with {len(pending)} file(s) still running"
        )
        if not satellites:
            raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    satellites.sort(key=lambda record: record.get("id") or "")
    return satellites, len(candidates)


def _deployed_note_empty(launch_date: str) -> str:
    return (
        f"No Starlink SATCAT objects with LAUNCH_DATE {launch_date} yet. "
        + SATELLITE_NOTE
    )


def _deployed_note_no_tle(launch_date: str, catalog_count: int) -> str:
    return (
        f"SATCAT lists {catalog_count} Starlink objects for LAUNCH_DATE {launch_date} "
        "but no GP TLE is available yet. "
        + SATELLITE_NOTE
    )


def _deployed_note_ready(launch_date: str) -> str:
    return (
        f"Starlink SATCAT objects with LAUNCH_DATE {launch_date}, joined to CelesTrak GP TLEs. "
        + SATELLITE_NOTE
    )


def _deployed_note_unavailable() -> str:
    return "CelesTrak SATCAT unavailable. " + SATELLITE_NOTE


def _deployed_note_manifest(launch_date: str) -> str:
    return (
        f"No Starlink SATCAT objects with LAUNCH_DATE {launch_date} yet. "
        "Positions are interpolated from SpaceX public MEME ephemerides "
        "(api.starlink.com/public-files/ephemerides). "
        "tle_line1/tle_line2 are osculating elements fitted to that inertial "
        "state so the globe can coast them; they are not CelesTrak catalog numbers."
    )


def _deployed_ttl_seconds(payload: dict) -> int:
    source = (payload or {}).get("source")
    sats = (payload or {}).get("satellites") or []
    if source == DEPLOYED_MANIFEST_SOURCE and sats:
        return DEPLOYED_MANIFEST_TTL
    if not sats:
        return DEPLOYED_EMPTY_TTL
    return SATELLITES_CACHE_TTL


def _deployed_cache_is_fresh(payload) -> bool:
    """Freshness by source. An empty SATCAT cache from before the manifest
    check must not block the ephemeris fallback.
    """
    if not isinstance(payload, dict):
        return False
    age = satellite_age_seconds(payload)
    if age is None:
        return False
    sats = payload.get("satellites") or []
    if not sats and not payload.get("manifest_checked"):
        return False
    return age < _deployed_ttl_seconds(payload)


def _no_v3_launch_payload() -> dict:
    return {
        "launch_date": None,
        "generation": None,
        "mission": None,
        "fetched_at": _utc_isoformat(),
        "ttl_seconds": SATELLITES_CACHE_TTL,
        "count": 0,
        "catalog_count": 0,
        "stale": False,
        "empty": True,
        "source": DEPLOYED_SOURCE,
        "note": (
            "No Starship V3 or Group 31 flight has launched "
            "(NET at or before now), so no SATCAT launch date was queried. "
            + SATELLITE_NOTE
        ),
        "satellites": [],
    }


def _deployed_payload(
    target, catalog_rows, satellites, *, stale: bool, note: str, source: str = None
) -> dict:
    sats = list(satellites or [])
    body = {
        "launch_date": target.get("launch_date"),
        "generation": target.get("generation"),
        "mission": target.get("mission"),
        "fetched_at": _utc_isoformat(),
        "ttl_seconds": SATELLITES_CACHE_TTL,
        "count": len(sats),
        "catalog_count": len(catalog_rows or []),
        "stale": bool(stale),
        "empty": len(sats) == 0,
        "source": source or DEPLOYED_SOURCE,
        "note": note,
        "satellites": sats,
    }
    body["ttl_seconds"] = _deployed_ttl_seconds(body)
    return body


def _mark_deployed_cached(payload: dict, *, stale: bool) -> dict:
    body = dict(payload)
    body["stale"] = stale
    body["empty"] = not body.get("satellites")
    body["count"] = len(body.get("satellites") or [])
    if body.get("catalog_count") is None:
        body["catalog_count"] = body["count"]
    body["source"] = body.get("source") or DEPLOYED_SOURCE
    body["ttl_seconds"] = _deployed_ttl_seconds(body)
    return body


def _deployed_cache_key(launch_date: str) -> str:
    return f"{DEPLOYED_CACHE_PREFIX}{launch_date}"


def _mark_deployed_redis_failed(launch_date: str):
    with _deployed_flights_lock:
        _deployed_redis_failed.add(launch_date)


def _clear_deployed_redis_failed(launch_date: str):
    with _deployed_flights_lock:
        _deployed_redis_failed.discard(launch_date)


def _deployed_redis_read_failed(launch_date: str) -> bool:
    with _deployed_flights_lock:
        return launch_date in _deployed_redis_failed


def _remember_deployed_local(launch_date: str, payload: dict) -> bool:
    """Keep a payload in-process.

    An empty fetch must not replace satellites already stored for this date,
    and must not occupy the local slot when Redis could not be read (that
    would hide another dyno's good copy for the rest of the process).
    """
    new_sats = (payload or {}).get("satellites") or []
    existing = _local_deployed.get(launch_date)
    if (
        not new_sats
        and isinstance(existing, dict)
        and (existing.get("satellites") or [])
    ):
        return False
    if not new_sats and _deployed_redis_read_failed(launch_date):
        return False
    _local_deployed[launch_date] = payload
    return True


def _read_deployed_cache(launch_date: str):
    local = _local_deployed.get(launch_date)
    if isinstance(local, dict) and local.get("satellites") is not None:
        return local
    key = _deployed_cache_key(launch_date)
    try:
        cached = get_cached_data(key, strict=True)
    except Exception:
        # get_cached_data already logged the Redis error.
        _mark_deployed_redis_failed(launch_date)
        return None
    _clear_deployed_redis_failed(launch_date)
    if isinstance(cached, dict) and cached.get("satellites") is not None:
        _local_deployed[launch_date] = cached
        return cached
    return None


def _write_deployed_cache(launch_date: str, payload: dict) -> bool:
    if not _remember_deployed_local(launch_date, payload):
        return False
    if set_cached_data(_deployed_cache_key(launch_date), payload, ttl=SATELLITES_STALE_TTL):
        _clear_deployed_redis_failed(launch_date)
    return True


def _get_deployed_flight(launch_date: str) -> _SingleFlight:
    with _deployed_flights_lock:
        flight = _deployed_flights.get(launch_date)
        if flight is None:
            flight = _SingleFlight()
            _deployed_flights[launch_date] = flight
        return flight


def _resolve_deployed_target(launch_date_param):
    """Date, generation, and mission for an explicit ``launch_date``.

    The default union does not use this. ``query`` is false when no date was
    given. An explicit date is still queried when the launch cache has no
    matching Starship; generation and mission are filled when it does.
    """
    if not launch_date_param:
        return {
            "launch_date": None,
            "generation": None,
            "mission": None,
            "query": False,
        }
    explicit = _parse_launch_date_param(launch_date_param)
    data = _load_launch_payload(False) or {}
    upcoming = data.get("upcoming") or []
    previous = data.get("previous") or []
    mission = None
    generation = None
    for launch in list(upcoming) + list(previous):
        if not isinstance(launch, dict) or not _is_starship_launch_row(launch):
            continue
        net = _parse_net_dt(launch.get("net"))
        if net is None or net.date().isoformat() != explicit:
            continue
        gen = deployed_generation(_launch_blob(launch))
        mission = launch.get("mission") or launch.get("name")
        generation = gen
        if gen == "v3":
            break
    return {
        "launch_date": explicit,
        "generation": generation,
        "mission": mission,
        "query": True,
    }


def _merge_deployed_tles(catalog_rows, fresh, previous, generation) -> list:
    """Prefer newly joined TLEs. Keep a prior TLE only for the same catalog id.

    Nothing is synthesized. A NORAD that is in neither set is left unmatched.
    """
    fresh_by_norad = {}
    for sat in fresh or []:
        norad = _norad_int((sat or {}).get("norad_id"))
        if norad is None or not sat.get("tle_line1") or not sat.get("tle_line2"):
            continue
        fresh_by_norad[norad] = sat
    previous_by_norad = {}
    for sat in (previous or {}).get("satellites") or []:
        norad = _norad_int((sat or {}).get("norad_id"))
        if norad is None or not sat.get("tle_line1") or not sat.get("tle_line2"):
            continue
        previous_by_norad[norad] = sat
    ordered = []
    for row in catalog_rows or []:
        norad = _norad_int((row or {}).get("norad_id"))
        if norad is None:
            continue
        sat = fresh_by_norad.get(norad) or previous_by_norad.get(norad)
        if not sat:
            continue
        record = {
            "name": sat.get("name") or row.get("name") or "",
            "norad_id": norad,
            "tle_line1": sat["tle_line1"],
            "tle_line2": sat["tle_line2"],
        }
        if generation:
            record["generation"] = generation
        ordered.append(record)
        if len(ordered) >= DEPLOYED_SAT_CAP:
            break
    return ordered


def _rejoin_stale_deployed(target, index, cached):
    """Rebuild deployed TLEs from a stale SATCAT index plus current GP.

    Returns None when the rebuild would be empty so the caller can keep the
    last good copy unchanged.
    """
    launch_date = target["launch_date"]
    catalog_rows = _catalog_rows_for_date(index, launch_date)
    if not catalog_rows:
        return None
    fresh = _join_deployed_tles(catalog_rows, target.get("generation"))
    catalog_rows, fresh = _recover_satcat_omissions(
        catalog_rows, fresh, target.get("generation")
    )
    satellites = _merge_deployed_tles(
        catalog_rows, fresh, cached, target.get("generation")
    )
    if not satellites:
        return None
    payload = _deployed_payload(
        target,
        catalog_rows,
        satellites,
        stale=False,
        note=_deployed_note_ready(launch_date),
    )
    _write_deployed_cache(launch_date, payload)
    return payload


def _refresh_deployed_uncached(target: dict, force: bool = False):
    launch_date = target["launch_date"]
    # ``previous`` is the last stored copy, including when ``force`` skips the
    # fresh-cache short circuit. A failed or empty fetch must not replace it.
    previous = _read_deployed_cache(launch_date)
    cached = None if force else previous
    if cached and _deployed_cache_is_fresh(cached):
        # A cached manifest filter miss stays stale for its whole TTL.
        return _mark_deployed_cached(
            cached, stale=bool(cached.get("manifest_rejected"))
        )

    def _keep_previous_good():
        if not previous or not (previous.get("satellites") or []):
            return None
        _note_satellite_staleness(
            previous, kind="deployed", name=launch_date, refresh_failed=True
        )
        return _mark_deployed_cached(previous, stale=True)

    satcat_failed = False
    index = None
    index_stale = False
    try:
        index, index_stale = _get_satcat_index(launch_date, force=force)
    except Exception as exc:
        print(
            f"Deployed SATCAT refresh failed for {launch_date}: "
            f"{_redact_space_track_secret(exc)}"
        )
        satcat_failed = True

    # A stale SATCAT index can still name the flight. Re-join those NORADs to
    # the current GP cache (Space-Track when that is the Starlink source) and
    # keep any prior TLE the new join did not replace. An empty rebuild must
    # not drop the last good copy.
    if (
        not satcat_failed
        and index_stale
        and previous
        and (previous.get("satellites") or [])
    ):
        rebuilt = _rejoin_stale_deployed(target, index, previous)
        if rebuilt is not None:
            return rebuilt
        kept = _keep_previous_good()
        if kept is not None:
            return kept

    catalog_rows = [] if satcat_failed else _catalog_rows_for_date(index, launch_date)
    satellites = []
    if catalog_rows:
        satellites = _join_deployed_tles(catalog_rows, target.get("generation"))
        catalog_rows, satellites = _recover_satcat_omissions(
            catalog_rows, satellites, target.get("generation")
        )
    if satellites:
        payload = _deployed_payload(
            target,
            catalog_rows,
            satellites,
            stale=index_stale,
            note=_deployed_note_ready(launch_date),
        )
        if index_stale:
            payload["fetched_at"] = index.get("fetched_at") or payload["fetched_at"]
            payload["stale"] = True
            _remember_deployed_local(launch_date, payload)
            return payload
        _write_deployed_cache(launch_date, payload)
        return payload

    if satcat_failed:
        kept = _keep_previous_good()
        if kept is not None:
            return kept

    # SATCAT has nothing plottable yet. SpaceX public ephemerides cover the
    # gap until the catalog lists this launch date.
    manifest_failed = False
    manifest_sats = []
    manifest_candidates = 0
    try:
        manifest_sats, manifest_candidates = _manifest_scan_for_launch(
            launch_date,
            target.get("generation"),
            satcat_index=index if not satcat_failed else _read_satcat_index(),
        )
    except Exception as exc:
        print(f"Deployed SpaceX MANIFEST refresh failed for {launch_date}: {exc}")
        manifest_failed = True
    # The manifest listed post-Falcon files but none matched this launch. That
    # is a filter miss, not an honest empty catalog, so it must not be
    # reported as fresh (stale:false) data.
    manifest_rejected_all = bool(manifest_candidates) and not manifest_sats
    if manifest_rejected_all:
        print(
            f"Deployed SpaceX MANIFEST had {manifest_candidates} post-Falcon "
            f"file(s) but none matched {launch_date}"
        )
    if manifest_sats:
        payload = _deployed_payload(
            target,
            manifest_sats,
            manifest_sats,
            stale=False,
            note=_deployed_note_manifest(launch_date),
            source=DEPLOYED_MANIFEST_SOURCE,
        )
        payload["manifest_checked"] = True
        _write_deployed_cache(launch_date, payload)
        return payload

    kept = _keep_previous_good()
    if kept is not None:
        return kept

    if satcat_failed:
        payload = _deployed_payload(
            target,
            [],
            [],
            stale=True,
            note=_deployed_note_unavailable(),
        )
        payload["manifest_checked"] = True
        _write_deployed_cache(launch_date, payload)
        return payload

    if not catalog_rows:
        note = _deployed_note_empty(launch_date)
    else:
        note = _deployed_note_no_tle(launch_date, len(catalog_rows))
    payload = _deployed_payload(
        target,
        catalog_rows,
        [],
        stale=bool(index_stale or manifest_failed or manifest_rejected_all),
        note=note,
    )
    payload["manifest_checked"] = True
    if manifest_rejected_all:
        payload["manifest_rejected"] = True
    if index_stale:
        payload["fetched_at"] = (index or {}).get("fetched_at") or payload["fetched_at"]
        payload["stale"] = True
        # Refuses to shadow a good copy or a Redis value this process could not read.
        _remember_deployed_local(launch_date, payload)
        return payload
    _write_deployed_cache(launch_date, payload)
    return payload


def refresh_deployed_satellites_internal(launch_date: str = None, force: bool = False):
    """Load one launch date, or every launched V3 flight when the date is omitted.

    The no-date form is the background worker. It walks flights one at a time
    so a manifest scan cannot fan out across the Redis pool.
    """
    if not launch_date:
        return _refresh_launched_v3_flights(force=force)
    target = _resolve_deployed_target(launch_date)
    if not target.get("query") or not target.get("launch_date"):
        return _no_v3_launch_payload()
    date = target["launch_date"]

    def _do():
        result = _redis_single_flight(
            f"satellites_deployed_{date}",
            lambda: _refresh_deployed_uncached(target, force=force),
        )
        if result is None:
            cached = _read_deployed_cache(date)
            if cached:
                return _mark_deployed_cached(cached, stale=not satellite_cache_is_fresh(cached))
            return _deployed_payload(target, [], [], stale=True, note=_deployed_note_unavailable())
        return result

    return _get_deployed_flight(date).do(_do)


def _deployed_last_good(payload) -> bool:
    """True only when a previous fetch actually stored satellites."""
    if not isinstance(payload, dict) or not payload.get("fetched_at"):
        return False
    return bool(payload.get("satellites"))


def _deployed_sat_key(sat):
    """NORAD when cataloged, otherwise the SpaceX name (manifest-only objects)."""
    keys = _deployed_sat_keys(sat)
    return keys[0] if keys else None


def _deployed_sat_keys(sat):
    """Identity keys for union dedupe: NORAD when present, plus the Starlink name.

    Catalog rows carry a NORAD id. Manifest rows only have ``STARLINK-40075``.
    Matching on both lets a catalog copy replace a name-only copy of the same
    satellite.
    """
    if not isinstance(sat, dict):
        return []
    keys = []
    norad = _norad_int(sat.get("norad_id"))
    if norad:
        keys.append(("norad", norad))
    name = str(sat.get("name") or sat.get("id") or "").strip().upper()
    if name:
        keys.append(("name", name))
    return keys


def _deployed_sat_is_catalog(sat) -> bool:
    return bool(_norad_int((sat or {}).get("norad_id")))


def _launched_v3_targets(now=None):
    """Newest-last list of launched V3 flights from the launch cache."""
    data = _load_launch_payload(False) or {}
    targets = []
    for launch in launched_v3_starships(
        data.get("upcoming"), data.get("previous"), now=now
    ):
        net = _parse_net_dt(launch.get("net"))
        if net is None:
            continue
        targets.append({
            "launch_date": net.date().isoformat(),
            "generation": "v3",
            "mission": launch.get("mission") or launch.get("name"),
            "query": True,
        })
    return targets


def _flight_public_summary(target, payload, deferred=False):
    sats = [] if deferred else list((payload or {}).get("satellites") or [])
    catalog = 0 if deferred else (payload or {}).get("catalog_count")
    if catalog is None:
        catalog = len(sats)
    summary = {
        "launch_date": (payload or {}).get("launch_date") or target.get("launch_date"),
        "mission": (
            (payload or {}).get("mission")
            if isinstance(payload, dict) and payload.get("mission") is not None
            else target.get("mission")
        ),
        "count": len(sats),
        "catalog_count": catalog,
        "source": None if deferred else (payload or {}).get("source") or DEPLOYED_SOURCE,
        "stale": True if deferred else bool((payload or {}).get("stale")),
        "empty": len(sats) == 0,
    }
    if deferred:
        summary["deferred"] = True
    return summary


def _deferred_flight_payload(target):
    """Placeholder for a launched flight this request did not have time to fetch."""
    return _deployed_payload(
        target,
        [],
        [],
        stale=True,
        note=(
            f"Launch date {target.get('launch_date')} was not fetched on this "
            "request (time budget). "
            + SATELLITE_NOTE
        ),
    )


def _assemble_deployed_union(entries):
    """Merge per-flight payloads. ``entries`` are newest flight first.

    One flight keeps that flight's payload (plus ``flights``) so a single
    launched V3 still looks like the historical single-date response.
    Across flights, ``launch_date`` / ``mission`` are the newest launched
    flight. ``source`` is that shared source, or ``mixed`` when flights that
    contributed satellites disagree. ``stale`` is true when any flight is
    stale or was deferred. ``count`` is after NORAD/name dedupe, preferring
    a catalog row over a name-only manifest copy of the same satellite.
    ``catalog_count`` is the sum of the per-flight catalog counts before
    dedupe. ``fetched_at`` is the oldest component timestamp.
    """
    if (
        len(entries) == 1
        and not entries[0].get("deferred")
        and isinstance(entries[0].get("payload"), dict)
    ):
        payload = entries[0]["payload"]
        body = dict(payload)
        body.pop("manifest_checked", None)
        body.pop("manifest_rejected", None)
        body.pop("deferred", None)
        body["flights"] = [_flight_public_summary(entries[0]["target"], payload)]
        return body

    satellites = []
    key_index = {}
    catalog_count = 0
    stale = False
    sources = []
    fetched = []
    ttls = []
    flights = []

    def _remember_sat(sat, pos):
        for key in _deployed_sat_keys(sat):
            key_index[key] = pos

    for entry in entries:
        target = entry["target"]
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        deferred = bool(entry.get("deferred"))
        flights.append(_flight_public_summary(target, payload, deferred=deferred))
        if deferred:
            stale = True
            continue
        catalog_count += int(payload.get("catalog_count") or 0)
        if payload.get("stale"):
            stale = True
        if payload.get("fetched_at"):
            fetched.append(str(payload["fetched_at"]))
        ttls.append(int(payload.get("ttl_seconds") or _deployed_ttl_seconds(payload)))
        if payload.get("satellites"):
            sources.append(payload.get("source") or DEPLOYED_SOURCE)
        for sat in payload.get("satellites") or []:
            keys = _deployed_sat_keys(sat)
            if not keys:
                continue
            existing_pos = None
            for key in keys:
                if key in key_index:
                    existing_pos = key_index[key]
                    break
            if existing_pos is None:
                satellites.append(sat)
                _remember_sat(sat, len(satellites) - 1)
                continue
            existing = satellites[existing_pos]
            if _deployed_sat_is_catalog(sat) and not _deployed_sat_is_catalog(existing):
                satellites[existing_pos] = sat
                _remember_sat(sat, existing_pos)

    latest = entries[0]
    latest_target = latest["target"]
    latest_payload = latest.get("payload") if isinstance(latest.get("payload"), dict) else {}
    if sources and all(src == sources[0] for src in sources):
        source = sources[0]
    elif sources:
        source = DEPLOYED_UNION_SOURCE_MIXED
    else:
        source = latest_payload.get("source") or DEPLOYED_SOURCE
    dates = [
        entry["target"]["launch_date"]
        for entry in entries
        if entry["target"].get("launch_date")
    ]
    real = [entry for entry in entries if not entry.get("deferred")]
    notes = [
        str((entry.get("payload") or {}).get("note") or "")
        for entry in real
        if isinstance(entry.get("payload"), dict)
    ]
    if (
        not satellites
        and notes
        and all("unavailable" in note.lower() for note in notes)
    ):
        note = _deployed_note_unavailable()
    else:
        note = (
            "Starlink objects from launched Starship V3 flights ("
            + ", ".join(dates)
            + "), deduped by NORAD id and Starlink name, preferring catalog rows. "
            + SATELLITE_NOTE
        )
    return {
        "launch_date": latest_target.get("launch_date"),
        "generation": "v3",
        "mission": latest_payload.get("mission") or latest_target.get("mission"),
        "fetched_at": min(fetched) if fetched else _utc_isoformat(),
        "ttl_seconds": min(ttls) if ttls else DEPLOYED_EMPTY_TTL,
        "count": len(satellites),
        "catalog_count": catalog_count,
        "stale": stale,
        "empty": len(satellites) == 0,
        "source": source,
        "note": note,
        "satellites": satellites,
        "flights": flights,
    }


def _refresh_deployed_flight_safely(target, force=False):
    """One flight. A raised fetch or an empty result keeps that flight's last good copy."""
    date = target["launch_date"]
    try:
        payload = refresh_deployed_satellites_internal(date, force=force)
    except Exception as exc:
        print(
            f"Deployed refresh failed for {date}: {_redact_space_track_secret(exc)}"
        )
        payload = None
    if isinstance(payload, dict) and (payload.get("satellites") or []):
        return payload
    cached = _read_deployed_cache(date)
    if _deployed_last_good(cached):
        _note_satellite_staleness(
            cached, kind="deployed", name=date, refresh_failed=True
        )
        return _mark_deployed_cached(cached, stale=True)
    if isinstance(payload, dict):
        return payload
    return _deployed_payload(
        target, [], [], stale=True, note=_deployed_note_unavailable()
    )


def _refresh_launched_v3_flights(force=False):
    """Background refresh of every launched V3 flight, sequentially."""
    targets = list(reversed(_launched_v3_targets()))
    if not targets:
        body = _no_v3_launch_payload()
        body["flights"] = []
        return body
    entries = []
    for target in targets:
        payload = _refresh_deployed_flight_safely(target, force=force)
        entries.append({"target": target, "payload": payload, "deferred": False})
    return _assemble_deployed_union(entries)


def _serve_launched_v3_union(force=False):
    """Default ``/satellites/deployed``: union of launched V3 flights.

    Cached flights are served immediately. At most the time budget is spent
    on blocking refreshes, newest flight first, and only one cold flight is
    started once the budget is already gone. Further dates refresh in the
    background. Returns ``(payload, cache_hit)``.
    """
    targets = list(reversed(_launched_v3_targets()))
    if not targets:
        body = _no_v3_launch_payload()
        body["flights"] = []
        return body, False

    deadline = time.monotonic() + SATELLITES_REQUEST_BUDGET_SEC
    entries = []
    background_dates = []
    blocking = 0
    cache_hit = True
    for target in targets:
        date = target["launch_date"]
        cached = None if force else _read_deployed_cache(date)
        if cached and not force and (
            _deployed_cache_is_fresh(cached) or _deployed_last_good(cached)
        ):
            fresh = _deployed_cache_is_fresh(cached)
            rejected = bool(cached.get("manifest_rejected"))
            if not fresh:
                cache_hit = False
                background_dates.append(date)
            entries.append({
                "target": target,
                "payload": _mark_deployed_cached(
                    cached, stale=(not fresh) or rejected
                ),
                "deferred": False,
            })
            continue
        if blocking > 0 and time.monotonic() >= deadline:
            cache_hit = False
            background_dates.append(date)
            entries.append({
                "target": target,
                "payload": _deferred_flight_payload(target),
                "deferred": True,
            })
            continue
        blocking += 1
        cache_hit = False
        payload = _refresh_deployed_flight_safely(target, force=force)
        entries.append({"target": target, "payload": payload, "deferred": False})
    if background_dates:
        _schedule_deployed_refresh_many(background_dates)
    return _assemble_deployed_union(entries), cache_hit


def _schedule_deployed_refresh(launch_date: str):
    """One background deployed refresh per date. Never blocks the request."""
    if not _background_enabled or not launch_date:
        return
    now = time.monotonic()
    with _deployed_refresh_lock:
        if launch_date in _deployed_refresh_inflight:
            return
        if now < _deployed_refresh_after.get(launch_date, 0):
            return
        _deployed_refresh_inflight.add(launch_date)
        _deployed_refresh_after[launch_date] = now + SATELLITES_REFRESH_COOLDOWN_SEC

    def _run():
        try:
            print(f"Background deployed satellite refresh starting for {launch_date}")
            refresh_deployed_satellites_internal(launch_date)
        except Exception as exc:
            print(
                "Background deployed satellite refresh failed for "
                f"{launch_date}: {_redact_space_track_secret(exc)}"
            )
        finally:
            with _deployed_refresh_lock:
                _deployed_refresh_inflight.discard(launch_date)

    threading.Thread(
        target=_run, daemon=True, name=f"deployed-refresh-{launch_date}"
    ).start()


def _schedule_deployed_refresh_many(launch_dates):
    """Refresh several dates on one background thread. Never on the request."""
    if not _background_enabled:
        return
    now = time.monotonic()
    pending = []
    with _deployed_refresh_lock:
        for launch_date in launch_dates:
            if not launch_date or launch_date in _deployed_refresh_inflight:
                continue
            if now < _deployed_refresh_after.get(launch_date, 0):
                continue
            _deployed_refresh_inflight.add(launch_date)
            _deployed_refresh_after[launch_date] = now + SATELLITES_REFRESH_COOLDOWN_SEC
            pending.append(launch_date)
    if not pending:
        return

    def _run():
        for launch_date in pending:
            try:
                print(f"Background deployed satellite refresh starting for {launch_date}")
                refresh_deployed_satellites_internal(launch_date)
            except Exception as exc:
                print(
                    "Background deployed satellite refresh failed for "
                    f"{launch_date}: {_redact_space_track_secret(exc)}"
                )
            finally:
                with _deployed_refresh_lock:
                    _deployed_refresh_inflight.discard(launch_date)

    threading.Thread(
        target=_run, daemon=True, name="deployed-refresh-union"
    ).start()


def _finish_deployed_response(payload, *, cache_hit: bool):
    if cache_hit:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.pop("manifest_checked", None)
        payload.pop("manifest_rejected", None)
        _note_satellite_staleness(
            payload,
            kind="deployed",
            name=str(payload.get("launch_date") or ""),
        )
    return payload


@app.get(
    "/satellites/deployed",
    tags=["Satellites"],
    summary="Starlink sats from every launched Starship V3 flight",
)
def get_satellites_deployed(
    launch_date: Optional[str] = Query(
        None,
        description=(
            "UTC calendar date YYYY-MM-DD. Omit to union every launched "
            "Starship V3 / Group 31 flight (NET at or before now)."
        ),
    ),
    force: bool = False,
    internal: bool = False,
):
    """Deployed Starlink TLEs for the globe's red V3 vertices.

    spacex-dashboard ``ingestDeployedPayload`` reads:

    - ``satellites[]``: ``name``, ``tle_line1``, ``tle_line2`` (satellite.js).
      Rows without both TLE lines are ignored. SATCAT rows also include
      ``norad_id``. Manifest rows use the SpaceX ``STARLINK-`` id and do not
      invent a NORAD catalog number; they add ``lat``, ``lon``, ``alt_km``.
    - ``catalog_count``: non-decayed Starlink SATCAT rows for ``launch_date``
      before the GP join, or the ephemeris count when SATCAT is empty.
      Greater than zero with an empty ``satellites`` list means the catalog
      matched and no TLE was available.
    - ``note``: contains ``unavailable`` only when SATCAT could not
      be fetched and no cached catalog exists.
    A stored catalog with satellites is returned immediately, fresh or stale.
    Refresh runs in the background and does not hold the request. An empty
    failed fetch is not treated as a catalog.
    - ``source``: ``celestrak-satcat`` when SATCAT has TLEs, otherwise
      ``spacex-manifest-ephemeris`` when public MEME files cover the date.
    - ``empty`` / ``stale``: honest empty catalog vs. a stale cached copy.

    With no ``launch_date``, the body is the union of every Starship flight
    whose text contains ``v3`` or ``group 31-`` and whose NET is at or before
    now. Upcoming flights are omitted until that NET. Satellites are deduped
    by NORAD id and Starlink name, preferring a catalog row over a name-only
    manifest copy of the same satellite. Each flight
    keeps its own cache: a bad, empty, or failed fetch for one date does not
    replace that date's last good satellites or any other flight's.

    Top-level ``launch_date`` and ``mission`` are the newest launched flight
    in the union (a headline, not a filter). ``source`` is the shared source
    of flights that contributed satellites, or ``mixed`` when those sources
    differ. ``stale`` is true when any included flight is stale or a flight
    was deferred past the request budget. ``count`` is after dedupe;
    ``catalog_count`` is the sum of per-flight catalog counts before dedupe.
    ``fetched_at`` is the oldest component. ``flights`` lists each flight
    (newest first) with ``launch_date``, ``mission``, ``count``,
    ``catalog_count``, ``source``, ``stale``, and ``empty``. A deferred
    flight has ``deferred: true`` and ``source: null`` and contributed no
    satellites. ``?launch_date=`` is still one flight and does not add
    ``flights``.

    Same-day Starlink SATCAT rows are included. Decayed objects are not.
    Positions are never invented: if SATCAT and the SpaceX manifest are both
    empty for a flight, that flight contributes ``[]`` unless it still has a
    last good copy.
    """
    if not internal:
        increment_metric("total_requests")
    # Direct calls (tests, the background worker) pass None. A FastAPI Query
    # default object is not a date string.
    if not isinstance(launch_date, str) or not launch_date.strip():
        launch_date = None
    if launch_date is None:
        try:
            payload, cache_hit = _serve_launched_v3_union(force=force)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Deployed satellite feed failed: {exc}",
            )
        return _finish_deployed_response(payload, cache_hit=cache_hit)
    cached_before = None
    try:
        target = _resolve_deployed_target(launch_date)
        if target.get("query") and target.get("launch_date") and not force:
            cached_before = _read_deployed_cache(target["launch_date"])
            if _deployed_last_good(cached_before):
                fresh = _deployed_cache_is_fresh(cached_before)
                if not fresh:
                    _schedule_deployed_refresh(target["launch_date"])
                body = _mark_deployed_cached(cached_before, stale=not fresh)
                return _finish_deployed_response(body, cache_hit=fresh)
        payload = refresh_deployed_satellites_internal(launch_date, force=force)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Deployed satellite feed failed: {exc}",
        )
    serving_fresh = bool(
        cached_before and _deployed_cache_is_fresh(cached_before) and not force
    )
    return _finish_deployed_response(payload, cache_hit=serving_fresh)


def _parse_net_dt(net_str):
    """Parse a launch NET string into an aware UTC datetime."""
    if not net_str:
        return None
    try:
        text = str(net_str).strip()
        if text.endswith('Z'):
            text = text[:-1] + '+00:00'
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _resolve_tz(tz_name: str = None, location: str = None):
    """Resolve a pytz timezone from an IANA name or dashboard location."""
    if not tz_name and location and location in DASHBOARD_LOCATIONS:
        tz_name = DASHBOARD_LOCATIONS[location]['timezone']
    if tz_name:
        try:
            return pytz.timezone(tz_name)
        except Exception:
            pass
    return pytz.UTC


def is_launch_finished(status):
    """True when a launch status indicates success/failure/complete."""
    if not status:
        return False
    s = str(status).lower()
    return any(keyword in s for keyword in ('success', 'failure', 'successful', 'complete'))


def _slim_launch(launch, keep_trajectory=False):
    if not isinstance(launch, dict):
        return launch
    skip = {'all_data'}
    if not keep_trajectory:
        skip.add('trajectory_data')
    return {k: v for k, v in launch.items() if k not in skip}


def _repair_mismatched_trajectory(data):
    """Regenerate a cached trajectory that is on the wrong pad or an old model.

    Flight 14 was stored with an LC-39A launch site while its pad is OLP-2.
    Tracks from before the along-track booster leg omit ``booster_ground_track``
    or still carry a pad-to-pad stub. Slim responses serve that blob until the
    next launch refresh, so correct it on read.
    """
    if not isinstance(data, dict):
        return False
    upcoming = data.get('upcoming') if isinstance(data.get('upcoming'), list) else []
    previous = data.get('previous') if isinstance(data.get('previous'), list) else []
    bucket = upcoming or previous
    if not bucket or not isinstance(bucket[0], dict):
        return False
    launch = bucket[0]
    traj = launch.get('trajectory_data')
    if not isinstance(traj, dict):
        return False
    pad, lat, lon, loc = _pad_fields_from_launch(launch)
    expected, _key = resolve_launch_site(
        pad, latitude=lat, longitude=lon, location_name=loc
    )
    if not expected:
        return False
    current = traj.get('launch_site') if isinstance(traj.get('launch_site'), dict) else None
    origin = None
    points = traj.get('trajectory')
    if isinstance(points, list) and points and isinstance(points[0], dict):
        origin = points[0]
    stale_model = traj.get("booster_ground_track", "missing") not in _BOOSTER_TRACK_KINDS
    if (
        not stale_model
        and not _coords_far(current, expected)
        and not _coords_far(origin, expected)
    ):
        return False
    new_traj = get_launch_trajectory_data(launch, previous)
    if not new_traj:
        return False
    launch['trajectory_data'] = new_traj
    logger.info(
        f"Regenerated trajectory for {launch.get('mission') or launch.get('id')} "
        f"at {new_traj.get('launch_site')}"
    )
    return True


def _load_launch_payload(force=False, strict=False):
    """The launch list: this process's copy while it is fresh, else Redis.

    A copy in memory outlives its TTL when Redis cannot be read or no longer has the
    key: an old list is right far more often than an empty one, which clients show as
    "no upcoming launches". With nothing in memory either, the result is an empty
    payload, or `CacheUnavailable` when `strict` and the read itself failed, so a
    public route can answer 503 and not claim that nothing is scheduled.
    """
    now = time.time()
    held = _launches_mem["data"]
    if not force and held is not None:
        if (now - _launches_mem["at"]) < LAUNCHES_MEM_TTL or now < _launches_mem["retry_at"]:
            return held
    read_failed = False
    if force:
        data = refresh_launches_internal()
    else:
        try:
            data = get_cached_data(LAUNCHES_CACHE_KEY, strict=True)
        except Exception:
            data = None
            read_failed = True
        if data:
            _sanitize_launch_list_cache(data, persist=True)
    if not data:
        if held is not None:
            _launches_mem["retry_at"] = now + CACHE_READ_BACKOFF_SEC
            return held
        if strict and read_failed:
            raise CacheUnavailable("launches")
        return {"upcoming": [], "previous": [], "last_updated": None}
    if _repair_mismatched_trajectory(data):
        set_cached_data(LAUNCHES_CACHE_KEY, data)
    return _remember_launches(data)


def _load_launch_payload_or_503(force=False):
    try:
        return _load_launch_payload(force, strict=True)
    except CacheUnavailable:
        raise _cache_unavailable_response("Launch list")


def _slim_launch_payload(data, keep_next_trajectory=True):
    upcoming = data.get("upcoming", []) or []
    previous = data.get("previous", []) or []
    return {
        "upcoming": [
            _slim_launch(launch, keep_trajectory=(keep_next_trajectory and i == 0))
            for i, launch in enumerate(upcoming)
        ],
        "previous": [
            _slim_launch(
                launch,
                keep_trajectory=(keep_next_trajectory and not upcoming and i == 0),
            )
            for i, launch in enumerate(previous)
        ],
        "last_updated": data.get("last_updated"),
    }


def _load_narratives(force=False):
    if force:
        descriptions = refresh_narratives_internal() or []
        return descriptions, _utc_isoformat()
    data = get_cached_data(CACHE_KEY)
    time_str = get_cached_data(CACHE_TIME_KEY)
    if data:
        return data, _utc_isoformat(time_str) if time_str else None
    cached_narratives = _local_cache.get("launch_narratives")
    last_updated = _local_cache.get("last_updated")
    if cached_narratives and last_updated:
        stamp = _utc_isoformat(last_updated)
        return cached_narratives, stamp
    return [], None


def _load_weather_all(force=False):
    if force:
        return refresh_weather_internal(force=True)
    assembled = _assemble_weather_all()
    if assembled and len(assembled.get("weather", {})) == len(WEATHER_LOCATIONS):
        return assembled
    return refresh_weather_internal(force=False)


def get_next_launch_info(upcoming_launches, tz_obj):
    """Find and format the next upcoming (or in-window T+) launch."""
    current_time = datetime.now(timezone.utc)
    future_launches = []
    active_launches = []
    for launch in upcoming_launches or []:
        if launch.get("time") == "TBD":
            continue
        lt_utc = _parse_net_dt(launch.get("net"))
        if not lt_utc:
            continue
        if lt_utc > current_time:
            future_launches.append(launch)
        elif not is_launch_finished(launch.get("status")):
            elapsed = (current_time - lt_utc).total_seconds()
            if elapsed <= T_PLUS_ACTIVE_WINDOW_SECONDS:
                active_launches.append(launch)

    valid_launches = future_launches if future_launches else active_launches
    if not valid_launches:
        return None

    next_l = min(
        valid_launches,
        key=lambda x: _parse_net_dt(x.get("net")) or datetime.max.replace(tzinfo=timezone.utc),
    )
    launch = _slim_launch(next_l, keep_trajectory=True)
    dt_utc = _parse_net_dt(next_l.get("net"))
    if dt_utc:
        local_dt = dt_utc.astimezone(tz_obj)
        launch["local_date"] = local_dt.strftime("%Y-%m-%d")
        launch["local_time"] = local_dt.strftime("%H:%M:%S")
        launch["timezone"] = getattr(tz_obj, "zone", str(tz_obj))
    return launch


def get_upcoming_launches_list(upcoming_launches, tz_obj, limit=10):
    """Sort and format upcoming launches for the dashboard list."""
    current_time = datetime.now(timezone.utc)
    valid_launches = []
    for launch in upcoming_launches or []:
        if launch.get("time") == "TBD":
            continue
        lt_utc = _parse_net_dt(launch.get("net"))
        if not lt_utc:
            continue
        if lt_utc > current_time or not is_launch_finished(launch.get("status")):
            valid_launches.append(launch)

    launches = []
    for launch in sorted(
        valid_launches,
        key=lambda x: _parse_net_dt(x.get("net")) or datetime.max.replace(tzinfo=timezone.utc),
    )[:limit]:
        item = _slim_launch(launch, keep_trajectory=False)
        dt_utc = _parse_net_dt(launch.get("net"))
        if dt_utc:
            local_dt = dt_utc.astimezone(tz_obj)
            item["local_date"] = local_dt.strftime("%Y-%m-%d")
            item["local_time"] = local_dt.strftime("%H:%M:%S")
        launches.append(item)
    return launches


def get_calendar_mapping(launch_data, tz_obj=None):
    """Map YYYY-MM-DD (in tz_obj) to slim launch objects for the calendar view."""
    mapping = {}
    if not launch_data:
        return mapping

    def _append(launch, launch_type):
        date_str = launch.get("date")
        time_str = launch.get("time")
        if tz_obj and launch.get("net"):
            dt_utc = _parse_net_dt(launch.get("net"))
            if dt_utc:
                local_dt = dt_utc.astimezone(tz_obj)
                date_str = local_dt.strftime("%Y-%m-%d")
                time_str = local_dt.strftime("%H:%M:%S")
        if not date_str:
            return
        typed = _slim_launch(launch, keep_trajectory=False)
        typed["type"] = launch_type
        typed["localDate"] = date_str
        typed["localTime"] = f"{date_str} {time_str}" if time_str else date_str
        mapping.setdefault(date_str, []).append(typed)

    for launch in launch_data.get("previous", []) or []:
        _append(launch, "past")
    for launch in launch_data.get("upcoming", []) or []:
        _append(launch, "upcoming")
    return mapping


def get_launch_trends_series(launches, chart_view_mode, current_year, current_month):
    """Bucket launches by rocket family for the dashboard trends chart."""
    rocket_types = ["Starship", "Falcon 9", "Falcon Heavy"]
    if chart_view_mode == "cumulative":
        all_months = [f"{current_year}-{m:02d}" for m in range(1, current_month + 1)]
    else:
        all_months = []
        for i in range(11, -1, -1):
            month = current_month - i
            year = current_year
            while month <= 0:
                month += 12
                year -= 1
            all_months.append(f"{year}-{month:02d}")

    counts = {month: {rocket: 0 for rocket in rocket_types} for month in all_months}
    for launch in launches or []:
        date_str = launch.get("date")
        if not date_str or date_str == "TBD":
            continue
        try:
            month_key = f"{int(date_str[:4]):04d}-{int(date_str[5:7]):02d}"
        except (ValueError, IndexError):
            continue
        if month_key not in counts:
            continue
        rocket = launch.get("rocket", "Unknown")
        matched = next((rt for rt in rocket_types if rt.lower() in str(rocket).lower()), None)
        if matched:
            counts[month_key][matched] += 1

    series = []
    for rocket in rocket_types:
        values = []
        cumulative = 0
        for month in all_months:
            val = counts[month][rocket]
            if chart_view_mode == "cumulative":
                cumulative += val
                values.append(cumulative)
            else:
                values.append(val)
        series.append({"label": rocket, "values": values})
    return all_months, series


def _parse_narratives(raw_list):
    parsed = []
    for item in raw_list or []:
        if isinstance(item, dict):
            narr = dict(item)
            narr.setdefault("source_date", narr.get("date", ""))
            narr.setdefault("source_text", narr.get("text", ""))
            narr.setdefault(
                "source_full",
                narr.get("full")
                or (
                    f"{narr.get('source_date', '')}: {narr.get('source_text', '')}".strip(": ")
                    if narr.get("source_date") or narr.get("source_text")
                    else ""
                ),
            )
            parsed.append(narr)
            continue
        if not isinstance(item, str):
            continue
        match = re.match(r"^(\d{1,2}/\d{1,2}\s+\d{4}):\s*(.*)", item)
        if match:
            parsed.append({
                "date": match.group(1),
                "text": match.group(2),
                "full": item,
                "source_date": match.group(1),
                "source_text": match.group(2),
                "source_full": item,
            })
        else:
            parsed.append({
                "date": "",
                "text": item,
                "full": item,
                "source_date": "",
                "source_text": item,
                "source_full": item,
            })
    return parsed


def prepare_narratives_for_display(narratives_list, launches=None, tz_obj=None):
    """Attach launch metadata and rewrite narrative dates for the requested timezone."""
    if not narratives_list:
        return []
    all_launches = []
    if launches:
        all_launches = (launches.get("upcoming", []) or []) + (launches.get("previous", []) or [])

    prepared = []
    for raw_narr in _parse_narratives(narratives_list):
        narr = dict(raw_narr)
        source_date = narr.get("source_date", "") or narr.get("date", "") or ""
        source_text = narr.get("source_text", "") or narr.get("text", "") or ""
        source_full = narr.get("source_full") or narr.get("full") or (f"{source_date}: {source_text}").strip(": ")
        narr["source_date"] = source_date
        narr["source_text"] = source_text
        narr["source_full"] = source_full
        narr["date"] = source_date
        narr["text"] = source_text
        narr["full"] = source_full
        if not all_launches or not source_date:
            prepared.append(narr)
            continue
        try:
            parts = source_date.split(" ")
            md = parts[0].split("/")
            month = int(md[0])
            day = int(md[1])
            hour = -1
            minute = -1
            if len(parts) > 1 and len(parts[1]) == 4 and parts[1].isdigit():
                hour = int(parts[1][:2])
                minute = int(parts[1][2:])
            best_match = None
            best_match_dt = None
            for launch in all_launches:
                l_dt = _parse_net_dt(launch.get("net"))
                if not l_dt:
                    continue
                if l_dt.month == month and l_dt.day == day:
                    if hour != -1:
                        if l_dt.hour == hour and abs(l_dt.minute - minute) <= 5:
                            best_match = launch
                            best_match_dt = l_dt
                            break
                    elif best_match is None:
                        best_match = launch
                        best_match_dt = l_dt
            if best_match:
                narr["status"] = best_match.get("status")
                narr["landing_location"] = best_match.get("landing_location")
                narr["landing_type"] = best_match.get("landing_type")
                narr["orbit"] = best_match.get("orbit")
                narr["rocket"] = best_match.get("rocket")
                narr["pad"] = best_match.get("pad")
                narr["mission"] = best_match.get("mission")
                display_dt = best_match_dt.astimezone(tz_obj) if tz_obj else best_match_dt
                display_date = f"{display_dt.month}/{display_dt.day} {display_dt.hour:02d}{display_dt.minute:02d}"
                narr["date"] = f"{display_date} {display_dt.strftime('%Z')}".strip()
                narr["day_of_week"] = display_dt.strftime("%a")
                narr["timezone_abbrev"] = display_dt.strftime("%Z")
                narr["full"] = f"{display_date}: {source_text}".strip() if source_text else display_date
        except Exception:
            pass
        prepared.append(narr)
    return prepared


def get_closest_x_video_url(launch_data):
    if not launch_data:
        return ""
    current_time = datetime.now(timezone.utc)
    closest_url = ""
    min_diff = float("inf")
    for launch in (launch_data.get("previous", []) or []) + (launch_data.get("upcoming", []) or []):
        x_url = launch.get("x_video_url")
        if not x_url:
            v_url = launch.get("video_url", "") or ""
            if "x.com" in v_url.lower() or "twitter.com" in v_url.lower():
                x_url = v_url
        if not x_url:
            continue
        launch_net = _parse_net_dt(launch.get("net"))
        if not launch_net:
            continue
        diff = abs((current_time - launch_net).total_seconds())
        if diff < min_diff:
            min_diff = diff
            closest_url = x_url
    return closest_url


def _find_launch_by_id(launch_data, launch_id):
    if not launch_data or not launch_id:
        return None
    for launch in (launch_data.get("upcoming", []) or []) + (launch_data.get("previous", []) or []):
        if launch.get("id") == launch_id:
            return launch
    return None


def _build_trends(launch_data, mode=None):
    now = datetime.now(timezone.utc)
    launches = (launch_data.get("previous", []) or []) + (launch_data.get("upcoming", []) or [])
    if mode:
        months, series = get_launch_trends_series(launches, mode, now.year, now.month)
        return {"year": now.year, "month": now.month, "mode": mode, "months": months, "series": series}
    cumulative_months, cumulative_series = get_launch_trends_series(
        launches, "cumulative", now.year, now.month
    )
    rolling_months, rolling_series = get_launch_trends_series(
        launches, "rolling", now.year, now.month
    )
    return {
        "year": now.year,
        "month": now.month,
        "cumulative": {"months": cumulative_months, "series": cumulative_series},
        "rolling": {"months": rolling_months, "series": rolling_series},
    }


@app.get("/locations")
def get_dashboard_locations(internal: bool = False):
    """Site metadata used by the kiosk (weather, Windy, timezone)."""
    if not internal:
        increment_metric("total_requests")
        increment_metric("cache_hits")
    return {"locations": DASHBOARD_LOCATIONS}


@app.get("/next_launch")
def get_next_launch(tz: str = None, location: str = None, force: bool = False, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    tz_obj = _resolve_tz(tz, location)
    data = _load_launch_payload(force)
    if data.get("upcoming") or data.get("previous"):
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return {
        "next_launch": get_next_launch_info(data.get("upcoming", []), tz_obj),
        "timezone": getattr(tz_obj, "zone", str(tz_obj)),
        "last_updated": data.get("last_updated"),
    }


@app.get("/upcoming_launches")
def get_upcoming_launches(
    tz: str = None,
    location: str = None,
    limit: int = 10,
    force: bool = False,
    internal: bool = False,
):
    if not internal:
        increment_metric("total_requests")
    tz_obj = _resolve_tz(tz, location)
    data = _load_launch_payload(force)
    if data.get("upcoming") or data.get("previous"):
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return {
        "upcoming": get_upcoming_launches_list(data.get("upcoming", []), tz_obj, limit=max(1, min(limit, 50))),
        "timezone": getattr(tz_obj, "zone", str(tz_obj)),
        "last_updated": data.get("last_updated"),
    }


@app.get("/calendar")
def get_calendar(tz: str = None, location: str = None, force: bool = False, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    tz_obj = _resolve_tz(tz, location)
    data = _load_launch_payload(force)
    if data.get("upcoming") or data.get("previous"):
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return {
        "calendar": get_calendar_mapping(data, tz_obj),
        "timezone": getattr(tz_obj, "zone", str(tz_obj)),
        "last_updated": data.get("last_updated"),
    }


@app.get("/launch_trends")
def get_launch_trends(mode: str = None, force: bool = False, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    data = _load_launch_payload(force)
    if data.get("upcoming") or data.get("previous"):
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    normalized = None
    if mode:
        mode_key = mode.strip().lower()
        if mode_key in ("cumulative", "rolling", "monthly"):
            normalized = "cumulative" if mode_key == "cumulative" else "rolling"
    return {
        "trends": _build_trends(data, normalized),
        "last_updated": data.get("last_updated"),
    }


@app.get("/trajectory")
@app.get("/trajectory/{launch_id}")
def get_trajectory(launch_id: str = None, force: bool = False, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    data = _load_launch_payload(force)
    upcoming = data.get("upcoming", []) or []
    previous = data.get("previous", []) or []
    target = _find_launch_by_id(data, launch_id) if launch_id else (upcoming[0] if upcoming else (previous[0] if previous else None))
    if not target:
        increment_metric("cache_misses")
        return {"trajectory": None, "error": "Launch not found"}
    existing = target.get("trajectory_data")
    if existing and isinstance(existing, dict) and not launch_id:
        increment_metric("cache_hits")
        return {"trajectory": existing, "launch_id": target.get("id"), "mission": target.get("mission")}
    traj = get_launch_trajectory_data(target, previous)
    if traj:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")
    return {"trajectory": traj, "launch_id": target.get("id"), "mission": target.get("mission")}


@app.get("/dashboard")
def get_dashboard(
    tz: str = None,
    location: str = None,
    include_calendar: bool = True,
    force: bool = False,
    internal: bool = False,
):
    """Combined snapshot of all dashboard app data (not hardware/settings)."""
    if not internal:
        increment_metric("total_requests")
    tz_obj = _resolve_tz(tz, location)
    launch_data = _load_launch_payload(force)
    weather_payload = _load_weather_all(force)
    descriptions, narratives_updated = _load_narratives(force)
    slim = _slim_launch_payload(launch_data, keep_next_trajectory=True)
    next_launch = get_next_launch_info(launch_data.get("upcoming", []), tz_obj)
    upcoming_list = get_upcoming_launches_list(launch_data.get("upcoming", []), tz_obj, limit=10)
    if slim.get("upcoming") or slim.get("previous") or weather_payload.get("weather") or descriptions:
        increment_metric("cache_hits")
    else:
        increment_metric("cache_misses")

    payload = {
        "locations": DASHBOARD_LOCATIONS,
        "launches": slim,
        "weather": weather_payload.get("weather", {}),
        "narratives": {
            "descriptions": descriptions,
            "prepared": prepare_narratives_for_display(descriptions, launch_data, tz_obj),
            "last_updated": narratives_updated,
        },
        "next_launch": next_launch,
        "upcoming": upcoming_list,
        "trends": _build_trends(launch_data),
        "trajectory": (next_launch or {}).get("trajectory_data")
        or (slim.get("upcoming") or [{}])[0].get("trajectory_data"),
        "closest_x_video_url": get_closest_x_video_url(launch_data),
        "timezone": getattr(tz_obj, "zone", str(tz_obj)),
        "location": location if location in DASHBOARD_LOCATIONS else None,
        "last_updated": {
            "launches": slim.get("last_updated"),
            "weather": weather_payload.get("last_updated"),
            "narratives": narratives_updated,
        },
    }
    if include_calendar:
        payload["calendar"] = get_calendar_mapping(launch_data, tz_obj)
    return payload


@app.get("/launch_details/{launch_id}")
def get_launch_details(launch_id: str, internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    increment_metric("cache_misses")  # Detailed fetch is always a direct API call/miss in this impl
    return fetch_launch_details(launch_id)


@app.get("/external_narratives")
def get_all_narratives(internal: bool = False):
    if not internal:
        increment_metric("total_requests")
    increment_metric("cache_misses")  # This endpoint always fetches from external source
    return {"descriptions": fetch_external_narratives()}


@app.get("/recent_launches_narratives")
def get_narratives(force: bool = False, internal: bool = False):
    """Serve from cache only (timer-based refresh)."""
    if not internal:
        increment_metric("total_requests")

    if force:
        increment_metric("cache_misses")
        descriptions = refresh_narratives_internal()
        return {"descriptions": descriptions, "last_updated": _utc_isoformat()}

    try:
        payload = _load_narratives_payload()
    except CacheUnavailable:
        increment_metric("cache_misses")
        raise _cache_unavailable_response("Narratives")
    increment_metric("cache_hits" if payload["descriptions"] else "cache_misses")
    return payload


def _load_narratives_payload():
    """Narratives: this process's copy while it is fresh, else Redis.

    Old narratives beat an empty list: the copy in memory outlives its TTL when Redis
    cannot be read or no longer has the key. `CacheUnavailable` when the read failed
    and nothing is held.
    """
    # This process's copy while it is fresh, or while Redis is being left alone
    # after a failed read.
    now = time.time()
    held = _narratives_mem["payload"]
    if held is not None and (
        (now - _narratives_mem["at"]) < LAUNCHES_MEM_TTL or now < _narratives_mem["retry_at"]
    ):
        return held

    read_failed = False
    try:
        data = get_cached_data(CACHE_KEY, strict=True)
        time_str = get_cached_data(CACHE_TIME_KEY, strict=True)
    except Exception:
        data = time_str = None
        read_failed = True

    if data and time_str:
        payload = {"descriptions": data, "last_updated": _utc_isoformat(time_str)}
        _narratives_mem.update({"payload": payload, "at": now, "retry_at": 0.0})
        return payload

    # What this process generated itself, then whatever it last served.
    cached_narratives = _local_cache["launch_narratives"]
    last_updated = _local_cache["last_updated"]

    if cached_narratives and last_updated:
        return {"descriptions": cached_narratives, "last_updated": _utc_isoformat(last_updated)}

    if held is not None:
        _narratives_mem["retry_at"] = now + CACHE_READ_BACKOFF_SEC
        return held

    if read_failed:
        raise CacheUnavailable("narratives")
    return {"descriptions": [], "last_updated": None}


def _notify_copy_from_params(
    launch_id: str,
    event: NotifyEvent,
    mission: Optional[str] = None,
    net: Optional[str] = None,
    status: Optional[str] = None,
    pad: Optional[str] = None,
    rocket: Optional[str] = None,
    orbit: Optional[str] = None,
    probability: Optional[float] = None,
    previous_status: Optional[str] = None,
):
    increment_metric("total_requests")
    payload = NotifyCopyRequest(
        launch_id=launch_id,
        event=event,
        mission=mission,
        net=net,
        status=status,
        pad=pad,
        rocket=rocket,
        orbit=orbit,
        probability=probability,
        previous_status=previous_status,
    )
    return generate_notify_copy(payload, increment_metrics=True)


@app.post(
    "/notify/copy",
    response_model=NotifyCopyResponse,
    tags=["Notifications"],
    summary="Generate Grok notification copy",
    response_description="Short title+body for a Launch Buddy push/local notification",
)
def post_notify_copy(payload: NotifyCopyRequest, response: Response):
    """Generate short push/local-notification title+body for an upcoming launch.

    Uses the same xAI Grok model as past-launch narratives
    (`grok-4-1-fast-reasoning` via `XAI_API_KEY`). Cached for ~1 hour
    keyed by launch id, event, NET, status, previous status, probability,
    and the other copy fields. Cache hits return immediately.

    The request waits at most ~1.5s. If Grok does not finish, or the upstream
    call fails, the response is template copy (HTTP 200, same JSON shape) and
    the rich call fills the cache in the background. Invalid input is still 422.
    No Launch Library fetch is made on this path.

    Supported `event` values:
    - **t24h** — 24 hours before NET
    - **t1h** — one hour before NET
    - **t5m** — five minutes before NET
    - **scrub** — launch scrubbed / delayed / hold (status change)

    Always mentions `probability` when provided (e.g. `70% go` or `weather 40%`).
    """
    increment_metric("total_requests")
    response.headers["X-Notify-Copy-Budget"] = str(NOTIFY_COPY_BUDGET_SEC)
    return generate_notify_copy(payload, increment_metrics=True)


@app.get(
    "/notify/copy",
    response_model=NotifyCopyResponse,
    tags=["Notifications"],
    summary="Generate Grok notification copy (query params)",
    response_description="Short title+body for a Launch Buddy push/local notification",
)
def get_notify_copy(
    launch_id: str = Query(..., examples=["a7e1c2d4-1111-4b2a-9c33-0f1e2d3c4b5a"], description="Launch Library / Launch Buddy launch id"),
    event: NotifyEvent = Query(..., examples=["t24h"], description="t24h | t1h | scrub"),
    mission: Optional[str] = Query(default=None, examples=["Starlink Group 10-20"]),
    net: Optional[str] = Query(default=None, examples=["2026-09-07T02:15:00Z"], description="Launch NET as ISO8601"),
    status: Optional[str] = Query(default=None, examples=["Go"]),
    pad: Optional[str] = Query(default=None, examples=["SLC-40"]),
    rocket: Optional[str] = Query(default=None, examples=["Falcon 9"]),
    orbit: Optional[str] = Query(default=None, examples=["LEO"]),
    probability: Optional[float] = Query(default=None, ge=0, le=100, examples=[80], description="Launch probability 0-100"),
    previous_status: Optional[str] = Query(default=None, examples=["Go"], description="Prior status for scrub context"),
    response: Response = None,
):
    if response is None:
        response = Response()
    """GET variant of `/notify/copy` for easy client testing. Same shape as POST."""
    response.headers["X-Notify-Copy-Budget"] = str(NOTIFY_COPY_BUDGET_SEC)
    return _notify_copy_from_params(
        launch_id=launch_id,
        event=event,
        mission=mission,
        net=net,
        status=status,
        pad=pad,
        rocket=rocket,
        orbit=orbit,
        probability=probability,
        previous_status=previous_status,
    )


@app.get("/health")
def get_health(response: Response):
    """Whether this process can serve the app's core data, for uptime checks.

    Answers from memory only (no Redis or upstream call), so it stays cheap and
    still answers when a dependency is down. 503 when this process holds no launch
    list at all, which is the state clients show as "no upcoming launches".
    """
    now = time.time()
    held = _launches_mem["data"]
    launches_held = bool(isinstance(held, dict) and (held.get("upcoming") or held.get("previous")))
    redis_state = "none"
    if r:
        is_open = getattr(r, "is_open", None)
        redis_state = "down" if callable(is_open) and is_open() else "ok"
    status = "ok"
    if redis_state == "down":
        status = "degraded"
    if not launches_held:
        status = "unavailable"
        response.status_code = 503
    return {
        "status": status,
        "redis": redis_state,
        "launches_held": launches_held,
        "launches_age_sec": round(now - _launches_mem["at"], 1) if launches_held else None,
        "launches_last_updated": held.get("last_updated") if launches_held else None,
    }


@app.get("/metrics")
def get_app_metrics(range: str = "1h", internal: bool = False):
    """Endpoint to fetch application metrics."""
    if not internal:
        record_snapshot()
    return get_metrics(range_type=range)


@app.post("/reset_metrics")
def reset_app_metrics():
    """Endpoint to reset all metrics and history."""
    global _local_metrics, _local_metrics_history, _last_snapshot_time

    # Reset in-memory
    _local_metrics = {
        "total_requests": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "api_calls": 0
    }
    _local_metrics_history = []
    _last_snapshot_time = 0

    # Reset Redis
    if r:
        try:
            r.delete(METRICS_KEY)
            r.delete(METRICS_HISTORY_KEY)
        except Exception as e:
            print(f"Redis error in reset_app_metrics: {e}")
            return {"status": "Error", "message": str(e)}

    return {"status": "Success", "message": "All metrics and history have been reset."}


@app.get("/seed_status")
def get_seed_status():
    """Endpoint to check the status of historical seeding."""
    if r:
        try:
            data = r.get(SEEDING_STATUS_KEY)
            if data:
                return json.loads(data)
        except Exception as e:
            print(f"Redis error in get_seed_status: {e}")
    return _local_seeding_status


@app.post("/seed_history")
def trigger_seed_history():
    """Endpoint to manually trigger historical launch seeding."""
    status = get_seed_status()
    if status.get("is_running"):
        return {"status": "Seeding already in progress"}

    # Clear stop signal if it exists
    global _stop_seeding_requested
    _stop_seeding_requested = False
    if r:
        try:
            r.delete(SEEDING_STOP_SIGNAL_KEY)
        except:
            pass

    # Start seeding in a background thread
    seeding_thread = threading.Thread(target=seed_historical_launches, daemon=True)
    seeding_thread.start()
    return {"status": "Historical seeding started"}


@app.post("/stop_seeding")
def stop_seeding():
    """Endpoint to stop the historical launch seeding."""
    global _stop_seeding_requested
    _stop_seeding_requested = True
    if r:
        try:
            r.set(SEEDING_STOP_SIGNAL_KEY, "true")
        except:
            pass
    return {"status": "Stop signal sent"}


import starship_http
import launch_insights

starship_http.install(app)
launch_insights.install(app)

_background_enabled = True

# How often a process that is not the background leader checks whether the leader is
# gone, and re-reads the shared lists so it holds a copy if Redis later fails.
BACKGROUND_FOLLOWER_INTERVAL_SEC = 30.0
_background_leader_lock = threading.Lock()
_background_leader_handle = None


def _background_leader_lock_path():
    import tempfile

    return os.getenv("BACKGROUND_LEADER_LOCK") or os.path.join(
        tempfile.gettempdir(), "launch-api-background.lock"
    )


def is_background_leader():
    """True in the one process on this dyno that runs the scheduled jobs.

    uvicorn starts several worker processes (four on this dyno size) and each used to
    run every job: four copies of each Launch Library, weather, Grok and Space-Track
    call, and four push senders acting on the same tokens. The first process to take
    an exclusive lock on a file in the dyno's temp directory is the leader. The OS
    drops the lock when that process exits, and another process takes it at its next
    check. The lock is local to the dyno, so it does not depend on Redis; across
    dynos the Redis single-flight locks still apply.
    """
    global _background_leader_handle
    with _background_leader_lock:
        if _background_leader_handle is not None:
            return True
        try:
            import fcntl
        except ImportError:
            return True
        handle = None
        try:
            handle = open(_background_leader_lock_path(), "a+")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if handle is not None:
                handle.close()
            return False
        _background_leader_handle = handle
        print(f"Background leader: pid {os.getpid()}")
        return True


def _release_background_leadership_for_tests():
    global _background_leader_handle
    with _background_leader_lock:
        if _background_leader_handle is not None:
            _background_leader_handle.close()
            _background_leader_handle = None


def warm_shared_lists():
    """Read the launch list and narratives from Redis into this process's memory.

    A process that does not run the scheduled jobs still has to hold a copy of each:
    it is what the list routes serve when Redis cannot be read. No upstream calls.
    """
    try:
        _load_launch_payload(force=False)
    except Exception as e:
        print(f"Launch list warm error: {e}")
    try:
        _load_narratives_payload()
    except Exception as e:
        print(f"Narratives warm error: {e}")


def start_background_worker():
    def run():
        # Wait a bit for the app to start
        time.sleep(5)
        if not _background_enabled:
            return

        # Every process: the Starship poller elects its own leader through Redis and
        # the others pull what the leader publishes.
        try:
            starship_http.start_starship_poller()
        except Exception as e:
            print(f"Starship poller start error: {e}")

        while _background_enabled and not is_background_leader():
            warm_shared_lists()
            time.sleep(BACKGROUND_FOLLOWER_INTERVAL_SEC)
        if not _background_enabled:
            return

        # Initial bootstrap (populate empty caches)
        print("Starting background worker bootstrap...")
        try:
            reset_stuck_seeding()
            refresh_narratives_internal()
            refresh_launches_internal()
            refresh_weather_internal()
            launch_insights.warm_upcoming_insights()

        except Exception as e:
            print(f"Bootstrap error: {e}")

        try:
            refresh_satellites_internal("starlink")
            refresh_satellites_internal("stations")
        except Exception as e:
            print(f"Satellite GP bootstrap error: {e}")
        try:
            refresh_deployed_satellites_internal()
        except Exception as e:
            print(f"Deployed satellite bootstrap error: {e}")

        last_run = {
            "narratives": time.time(),
            "launches": time.time(),
            "weather": time.time(),
            "satellites": time.time(),
        }

        while _background_enabled:
            try:
                now = time.time()

                # Metrics (every 30s)
                record_snapshot()

                # Narratives (every 15m)
                if now - last_run["narratives"] >= 900:
                    refresh_narratives_internal()
                    last_run["narratives"] = now

                # Launches (every 10m). Insights warming uses only the surplus
                # left after this list refresh and skips launches still cached.
                if now - last_run["launches"] >= 600:
                    refresh_launches_internal()
                    last_run["launches"] = now
                    try:
                        launch_insights.warm_upcoming_insights()
                    except Exception as e:
                        print(f"Insights warm error: {e}")

                # Next launch inside 24h: one read per hot TTL (a cache hit otherwise).
                try:
                    poll_next_launch_hot()
                except Exception as e:
                    print(f"Next-launch poll error: {e}")

                # Weather (every 2m for higher frequency wind updates)
                if now - last_run["weather"] >= 120:
                    refresh_weather_internal()
                    last_run["weather"] = now

                # Starlink GP hourly from Space-Track (1/hour class limit), then
                # CelesTrak if that query fails. Stations stay on CelesTrak.
                # Request handlers serve the cached catalog immediately; this
                # refresh stays off the Heroku request path. Every launched V3
                # flight is refreshed one date at a time; a manifest-backed
                # copy expires sooner.
                if now - last_run["satellites"] >= SATELLITES_CACHE_TTL:
                    try:
                        refresh_satellites_internal("starlink")
                        refresh_satellites_internal("stations")
                    except Exception as e:
                        print(f"Satellite GP refresh error: {_redact_space_track_secret(e)}")
                    try:
                        refresh_deployed_satellites_internal()
                    except Exception as e:
                        print(f"Deployed satellite refresh error: {e}")
                    last_run["satellites"] = now

            except Exception as e:
                print(f"Background worker error: {e}")

            time.sleep(30)  # Loop interval

    thread = threading.Thread(target=run, daemon=True)
    thread.start()


start_background_worker()


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    """Serve the dashboard UI."""
    return r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SpaceX Launch Narratives Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://unpkg.com/lucide@latest"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        body { font-family: 'Inter', sans-serif; }
        .ticker-item { border-left: 4px solid #3b82f6; }
        .chart-container { height: 60px; width: 100%; margin-top: 1rem; }
        .tab-active { border-bottom: 2px solid #3b82f6; color: #3b82f6; }
        .range-active { background-color: #2563eb !important; color: white !important; }
        .hidden { display: none; }
        .launch-card:hover { transform: translateY(-1px); }
        pre::-webkit-scrollbar { width: 6px; height: 6px; }
        pre::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
        .forecast-day:hover { background-color: rgba(30, 41, 59, 0.5); }
    </style>
</head>
<body class="bg-slate-950 text-slate-200 min-h-screen">
    <nav class="border-b border-slate-800 bg-slate-900/50 backdrop-blur-md sticky top-0 z-50">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div class="flex items-center justify-between h-16">
                <div class="flex items-center gap-2">
                    <i data-lucide="rocket" class="text-blue-500 w-8 h-8"></i>
                    <span class="text-xl font-bold tracking-tight">SpaceX Narratives</span>
                </div>
                <div class="flex items-center gap-4">
                    <div class="flex items-center gap-2 px-3 py-1 bg-slate-950 border border-slate-800 rounded-lg">
                        <i data-lucide="globe" class="text-slate-500 w-4 h-4"></i>
                        <span id="utc-clock" class="text-xs font-mono font-bold text-slate-400">00:00:00 UTC</span>
                    </div>
                </div>
            </div>
        </div>
    </nav>

    <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <!-- Metrics Header & Time Range -->
        <div class="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6">
            <div>
                <h2 class="text-2xl font-bold tracking-tight">System Metrics</h2>
                <p class="text-slate-400 text-sm">Real-time performance and absolute API usage tracking.</p>
            </div>
            <div class="flex flex-col sm:flex-row gap-3">
                <div class="flex bg-slate-900 border border-slate-800 p-1 rounded-xl">
                    <button onclick="changeRange('1h')" id="range-1h" class="px-4 py-1.5 rounded-lg text-sm font-medium transition-all range-active">1h</button>
                    <button onclick="changeRange('24h')" id="range-24h" class="px-4 py-1.5 rounded-lg text-sm font-medium transition-all text-slate-400 hover:text-slate-200">24h</button>
                    <button onclick="changeRange('7d')" id="range-7d" class="px-4 py-1.5 rounded-lg text-sm font-medium transition-all text-slate-400 hover:text-slate-200">7d</button>
                    <button onclick="changeRange('30d')" id="range-30d" class="px-4 py-1.5 rounded-lg text-sm font-medium transition-all text-slate-400 hover:text-slate-200">30d</button>
                </div>
                <button onclick="resetMetrics()" class="flex items-center justify-center gap-2 px-4 py-1.5 bg-red-500/10 hover:bg-red-500/20 border border-red-500/20 rounded-xl text-red-400 text-sm font-bold transition-all" title="Reset all metrics and history">
                    <i data-lucide="trash-2" class="w-4 h-4"></i>
                    Reset
                </button>
            </div>
        </div>

        <!-- Key Stats Row -->
        <div class="grid grid-cols-1 md:grid-cols-3 gap-6 mb-6">
             <div class="bg-slate-900/50 border border-slate-800 p-4 rounded-2xl flex items-center gap-4">
                <div class="p-3 bg-blue-500/10 rounded-xl">
                    <i data-lucide="trending-up" class="text-blue-500 w-6 h-6"></i>
                </div>
                <div>
                    <p class="text-slate-500 text-[10px] font-bold uppercase tracking-wider">Live Hits / Day</p>
                    <p class="text-xl font-bold" id="stat-hits-day">0</p>
                </div>
             </div>
             <div class="bg-slate-900/50 border border-slate-800 p-4 rounded-2xl flex items-center gap-4">
                <div class="p-3 bg-emerald-500/10 rounded-xl">
                    <i data-lucide="clock" class="text-emerald-500 w-6 h-6"></i>
                </div>
                <div>
                    <p class="text-slate-500 text-[10px] font-bold uppercase tracking-wider">Uptime</p>
                    <p class="text-xl font-bold" id="stat-uptime">Nominal</p>
                </div>
             </div>
             <div class="bg-slate-900/50 border border-slate-800 p-4 rounded-2xl flex items-center gap-4">
                <div class="p-3 bg-purple-500/10 rounded-xl">
                    <i data-lucide="server" class="text-purple-500 w-6 h-6"></i>
                </div>
                <div>
                    <p class="text-slate-500 text-[10px] font-bold uppercase tracking-wider">Storage</p>
                    <p class="text-xl font-bold">Redis Cloud</p>
                </div>
             </div>
        </div>

        <!-- Refresh Schedule Row -->
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4 mb-8">
             <div class="bg-slate-900/30 border border-slate-800/50 p-3 rounded-xl flex items-center justify-between">
                <div class="flex flex-col">
                    <div class="flex items-center gap-2">
                        <i data-lucide="list" class="text-blue-500 w-4 h-4"></i>
                        <span class="text-[10px] font-bold uppercase tracking-wider text-slate-500">Narrative Refresh</span>
                    </div>
                    <span class="text-[9px] text-slate-600 mt-1 font-medium">Last: <span id="last-ref-narratives" class="text-slate-400">--:--:--</span></span>
                </div>
                <span id="timer-narratives" class="text-sm font-mono font-bold text-blue-400">00:00</span>
             </div>
             <div class="bg-slate-900/30 border border-slate-800/50 p-3 rounded-xl flex items-center justify-between">
                <div class="flex flex-col">
                    <div class="flex items-center gap-2">
                        <i data-lucide="rocket" class="text-emerald-500 w-4 h-4"></i>
                        <span class="text-[10px] font-bold uppercase tracking-wider text-slate-500">Launch Refresh</span>
                    </div>
                    <span class="text-[9px] text-slate-600 mt-1 font-medium">Last: <span id="last-ref-launches" class="text-slate-400">--:--:--</span></span>
                </div>
                <span id="timer-launches" class="text-sm font-mono font-bold text-emerald-400">00:00</span>
             </div>
             <div class="bg-slate-900/30 border border-slate-800/50 p-3 rounded-xl flex items-center justify-between">
                <div class="flex flex-col">
                    <div class="flex items-center gap-2">
                        <i data-lucide="cloud-sun" class="text-blue-400 w-4 h-4"></i>
                        <span class="text-[10px] font-bold uppercase tracking-wider text-slate-500">Weather Refresh</span>
                    </div>
                    <span class="text-[9px] text-slate-600 mt-1 font-medium">Last: <span id="last-ref-weather" class="text-slate-400">--:--:--</span></span>
                </div>
                <span id="timer-weather" class="text-sm font-mono font-bold text-blue-400">00:00</span>
             </div>
        </div>

        <!-- Metrics Grid -->
        <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-10">
            <!-- Total Requests Card -->
            <div class="bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col justify-between">
                <div>
                    <div class="flex items-center justify-between mb-4">
                        <span class="text-slate-400 text-sm font-medium">Total Requests</span>
                        <i data-lucide="activity" class="text-blue-400 w-5 h-5"></i>
                    </div>
                    <div class="text-3xl font-bold" id="metric-total-requests">0</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-requests"></canvas>
                </div>
            </div>

            <!-- Cache Hits Card -->
            <div class="bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col justify-between">
                <div>
                    <div class="flex items-center justify-between mb-4">
                        <span class="text-slate-400 text-sm font-medium">Cache Hits</span>
                        <i data-lucide="database" class="text-emerald-400 w-5 h-5"></i>
                    </div>
                    <div class="text-3xl font-bold text-emerald-400" id="metric-cache-hits">0</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-hits"></canvas>
                </div>
            </div>

            <!-- API Calls Card -->
            <div class="bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col justify-between">
                <div>
                    <div class="flex items-center justify-between mb-4">
                        <span class="text-slate-400 text-sm font-medium">Grok API Calls</span>
                        <i data-lucide="brain-circuit" class="text-purple-400 w-5 h-5"></i>
                    </div>
                    <div class="text-3xl font-bold text-purple-400" id="metric-api-calls">0</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-api"></canvas>
                </div>
            </div>

            <!-- Efficiency Card -->
            <div class="bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col justify-between">
                <div>
                    <div class="flex items-center justify-between mb-4">
                        <span class="text-slate-400 text-sm font-medium">Cache Efficiency</span>
                        <i data-lucide="zap" class="text-yellow-400 w-5 h-5"></i>
                    </div>
                    <div class="text-3xl font-bold text-yellow-400" id="metric-efficiency">0%</div>
                </div>
                <div class="chart-container">
                    <canvas id="chart-efficiency"></canvas>
                </div>
            </div>
        </div>

        <!-- Tabs -->
        <div class="flex gap-8 mb-6 border-b border-slate-800">
            <button onclick="showTab('narratives')" id="tab-narratives" class="pb-2 font-semibold transition-colors tab-active">Narratives</button>
            <button onclick="showTab('launches')" id="tab-launches" class="pb-2 font-semibold text-slate-400 hover:text-slate-200 transition-colors">Launches</button>
            <button onclick="showTab('weather')" id="tab-weather" class="pb-2 font-semibold text-slate-400 hover:text-slate-200 transition-colors">Weather</button>
        </div>

        <!-- Narratives Section -->
        <div id="content-narratives" class="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden">
            <div class="px-6 py-4 border-b border-slate-800 bg-slate-800/30 flex items-center justify-between">
                <h2 class="text-lg font-semibold flex items-center gap-2">
                    <i data-lucide="list" class="w-5 h-5 text-blue-500"></i>
                    Current Narratives
                </h2>
                <div class="flex items-center gap-4">
                    <span class="text-xs text-slate-500 uppercase tracking-widest font-bold" id="last-updated">Updating...</span>
                    <button onclick="refreshTab('narratives')" class="p-1.5 hover:bg-slate-700/50 rounded-lg transition-colors text-slate-400 hover:text-blue-400" title="Force Refresh Narratives">
                        <i data-lucide="refresh-cw" class="w-4 h-4" id="refresh-icon-narratives"></i>
                    </button>
                </div>
            </div>
            <div class="p-6">
                <div id="narratives-list" class="space-y-4">
                    <!-- Loaded dynamically -->
                    <div class="animate-pulse flex space-x-4">
                        <div class="flex-1 space-y-4 py-1">
                            <div class="h-4 bg-slate-800 rounded w-3/4"></div>
                            <div class="h-4 bg-slate-800 rounded"></div>
                            <div class="h-4 bg-slate-800 rounded w-5/6"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Launches Section -->
        <div id="content-launches" class="hidden space-y-8">
            <!-- Historical Seeding Control -->
            <div class="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden p-6 mb-8">
                <div class="flex flex-col md:flex-row items-center justify-between gap-6">
                    <div class="flex items-start gap-4">
                        <div class="p-3 bg-purple-500/10 rounded-xl">
                            <i data-lucide="history" class="w-6 h-6 text-purple-400"></i>
                        </div>
                        <div>
                            <h3 class="text-lg font-semibold flex items-center gap-2 mb-1">
                                Historical Data Seeding
                            </h3>
                            <p class="text-sm text-slate-400 max-w-md">Pull increasingly older launches from SpaceX history to populate the cache. This operation respects API rate limits and runs in the background.</p>
                        </div>
                    </div>
                    <div class="flex flex-col sm:flex-row items-center gap-6 w-full md:w-auto">
                        <div id="seeding-stats" class="bg-slate-800/50 px-4 py-2 rounded-xl border border-slate-700/50 min-w-[200px]">
                            <div class="flex items-center justify-between mb-1">
                                <span class="text-[10px] font-bold uppercase tracking-wider text-slate-500">Seeding Stats</span>
                                <span id="seed-status-tag" class="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-slate-700 text-slate-400">Idle</span>
                            </div>
                            <div class="text-sm font-mono flex flex-col">
                                <span class="flex justify-between gap-4">Pulled: <span id="seed-count" class="text-white font-bold">0</span></span>
                                <span class="flex justify-between gap-4">Oldest: <span id="seed-oldest" class="text-white font-bold text-xs">--</span></span>
                            </div>
                        </div>
                        <div class="flex flex-col sm:flex-row gap-3 w-full sm:w-auto">
                            <button id="btn-seed-history" onclick="triggerSeeding()" class="w-full sm:w-auto px-6 py-3 bg-purple-600 hover:bg-purple-500 disabled:opacity-50 disabled:cursor-not-allowed text-white rounded-xl font-bold transition-all shadow-lg shadow-purple-900/20 flex items-center justify-center gap-2 whitespace-nowrap">
                                <i data-lucide="database-zap" class="w-5 h-5"></i>
                                Seed History
                            </button>
                            <button id="btn-stop-seeding" onclick="stopSeeding()" class="hidden w-full sm:w-auto px-6 py-3 bg-red-600 hover:bg-red-500 text-white rounded-xl font-bold transition-all shadow-lg shadow-red-900/20 flex items-center justify-center gap-2 whitespace-nowrap">
                                <i data-lucide="square" class="w-5 h-5"></i>
                                Stop Seeding
                            </button>
                        </div>
                    </div>
                </div>
            </div>

            <div class="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden">
                <div class="px-6 py-4 border-b border-slate-800 bg-slate-800/30 flex items-center justify-between">
                    <h2 class="text-lg font-semibold flex items-center gap-2">
                        <i data-lucide="rocket" class="w-5 h-5 text-emerald-500"></i>
                        Upcoming Launches
                    </h2>
                    <button onclick="refreshTab('launches')" class="p-1.5 hover:bg-slate-700/50 rounded-lg transition-colors text-slate-400 hover:text-emerald-400" title="Force Refresh Launches">
                        <i data-lucide="refresh-cw" class="w-4 h-4" id="refresh-icon-launches"></i>
                    </button>
                </div>
                <div class="p-6" id="upcoming-launches-list">
                    <div class="animate-pulse space-y-4">
                        <div class="h-12 bg-slate-800 rounded w-full"></div>
                        <div class="h-12 bg-slate-800 rounded w-full"></div>
                    </div>
                </div>
            </div>

            <div class="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden">
                <div class="px-6 py-4 border-b border-slate-800 bg-slate-800/30">
                    <h2 class="text-lg font-semibold flex items-center gap-2">
                        <i data-lucide="history" class="w-5 h-5 text-blue-500"></i>
                        Previous Launches
                    </h2>
                </div>
                <div class="p-6" id="previous-launches-list">
                    <div class="animate-pulse space-y-4">
                        <div class="h-12 bg-slate-800 rounded w-full"></div>
                        <div class="h-12 bg-slate-800 rounded w-full"></div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Weather Section -->
        <div id="content-weather" class="hidden space-y-6">
            <div class="flex items-center justify-between">
                <h2 class="text-2xl font-bold tracking-tight">Weather Conditions</h2>
                <button onclick="refreshTab('weather')" class="flex items-center gap-2 px-3 py-1.5 bg-slate-900 hover:bg-slate-800 border border-slate-800 transition-colors rounded-lg font-semibold text-xs text-slate-300">
                    <i data-lucide="refresh-cw" class="w-3.5 h-3.5" id="refresh-icon-weather"></i>
                    Refresh Weather
                </button>
            </div>
            <div id="weather-grid" class="grid grid-cols-1 md:grid-cols-2 gap-6">
                <!-- Weather cards will be loaded here -->
            </div>
        </div>
    </main>

    <!-- Weather Hourly Modal -->
    <div id="weather-modal" class="fixed inset-0 z-[60] hidden bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
        <div class="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-2xl max-h-[80vh] flex flex-col shadow-2xl">
            <div class="p-6 border-b border-slate-800 flex items-center justify-between">
                <div>
                    <h3 id="modal-title" class="text-xl font-bold text-white">Hourly Forecast</h3>
                    <p id="modal-subtitle" class="text-sm text-slate-400">Loading...</p>
                </div>
                <button onclick="closeWeatherModal()" class="p-2 hover:bg-slate-800 rounded-lg transition-colors">
                    <i data-lucide="x" class="w-6 h-6 text-slate-400"></i>
                </button>
            </div>
            <div id="modal-content" class="p-6 overflow-y-auto grid grid-cols-4 sm:grid-cols-6 gap-4">
                <!-- Hourly data will be injected here -->
            </div>
        </div>
    </div>

    <script>
        lucide.createIcons();

        // Chart instances
        const charts = {};
        let currentRange = '1h';

        // Launch data management for lazy loading and pagination
        let allPreviousLaunches = [];
        let displayedPreviousCount = 20;

        async function toggleLaunch(id) {
            const detailsEl = document.getElementById('details-' + id);
            if (!detailsEl) return;

            const isExpanding = detailsEl.classList.contains('hidden');

            // Toggle visibility
            detailsEl.classList.toggle('hidden');

            if (isExpanding) {
                const contentEl = document.getElementById('details-content-' + id);
                if (contentEl && contentEl.getAttribute('data-loaded') !== 'true') {
                    await fetchLaunchDetailsOnDemand(id);
                }
                lucide.createIcons();
            }
        }

        async function fetchLaunchDetailsOnDemand(id) {
            const contentEl = document.getElementById('details-content-' + id);
            const rawEl = document.getElementById('raw-content-' + id);

            if (!contentEl) return;

            try {
                const response = await fetch('/launch_raw/' + id + '?internal=true');
                const rawData = await response.json();

                if (rawData.error) throw new Error(rawData.error);

                contentEl.innerHTML = renderDataCards(rawData);
                contentEl.setAttribute('data-loaded', 'true');
                if (rawEl) rawEl.textContent = JSON.stringify(rawData, null, 2);
            } catch (error) {
                console.error('Error fetching launch raw data:', error);
                contentEl.innerHTML = `<div class="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-red-400 text-xs flex items-center gap-2">
                    <i data-lucide="alert-circle" class="w-4 h-4"></i>
                    Failed to load detailed mission data: ${error.message}
                </div>`;
                lucide.createIcons();
            }
        }

        function initChart(id, color) {
            const ctx = document.getElementById(id).getContext('2d');
            return new Chart(ctx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        data: [],
                        borderColor: color,
                        borderWidth: 2,
                        pointRadius: 0,
                        tension: 0.4,
                        fill: true,
                        backgroundColor: color + '20'
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false }, tooltip: { enabled: true } },
                    scales: {
                        x: { display: false },
                        y: { display: false, beginAtZero: true }
                    }
                }
            });
        }

        charts.requests = initChart('chart-requests', '#3b82f6');
        charts.hits = initChart('chart-hits', '#10b981');
        charts.api = initChart('chart-api', '#a855f7');
        charts.efficiency = initChart('chart-efficiency', '#eab308');

        // Timer management
        const refreshIntervals = {
            metrics: 30,
            narratives: 900, // 15m
            launches: 600,   // 10m
            weather: 300     // 5m
        };

        // Initialize next refresh targets
        const nextRefresh = {
            metrics: Date.now() + refreshIntervals.metrics * 1000,
            narratives: Date.now() + refreshIntervals.narratives * 1000,
            launches: Date.now() + refreshIntervals.launches * 1000,
            weather: Date.now() + refreshIntervals.weather * 1000
        };

        function syncTimer(category, lastUpdatedIso) {
            if (!lastUpdatedIso) return;
            const lastUpdatedDate = new Date(lastUpdatedIso);
            const lastUpdated = lastUpdatedDate.getTime();
            const interval = refreshIntervals[category] * 1000;

            // Update the next refresh target based on when the backend last updated
            // Robustness: Ensure we don't set a target in the past, which causes infinite refresh loops
            const target = lastUpdated + interval;
            const now = Date.now();

            if (target <= now + 5000) { // If expired or expiring in next 5s
                // Backend is lagging. Set next refresh to 30s from now to avoid spamming
                nextRefresh[category] = now + 30000;
            } else {
                nextRefresh[category] = target;
            }

            // Update the "Last Refreshed" display in the timer cards (in UTC to match clock)
            const lastRefEl = document.getElementById(`last-ref-${category}`);
            if (lastRefEl) {
                const utcStr = lastUpdatedDate.getUTCHours().toString().padStart(2, '0') + ':' + 
                               lastUpdatedDate.getUTCMinutes().toString().padStart(2, '0') + ':' + 
                               lastUpdatedDate.getUTCSeconds().toString().padStart(2, '0');
                lastRefEl.textContent = utcStr + ' UTC';
            }
        }

        function updateTimers() {
            const now = Date.now();

            // Update UTC Clock
            const nowDate = new Date();
            const utcString = nowDate.getUTCHours().toString().padStart(2, '0') + ':' + 
                             nowDate.getUTCMinutes().toString().padStart(2, '0') + ':' + 
                             nowDate.getUTCSeconds().toString().padStart(2, '0');
            const utcClockEl = document.getElementById('utc-clock');
            if (utcClockEl) {
                utcClockEl.textContent = utcString + ' UTC';
            }

            const formatTime = (ms) => {
                const totalSeconds = Math.max(0, Math.floor(ms / 1000));
                const minutes = Math.floor(totalSeconds / 60);
                const seconds = totalSeconds % 60;
                return `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
            };

            if (document.getElementById('timer-narratives')) {
                document.getElementById('timer-narratives').textContent = formatTime(nextRefresh.narratives - now);
            }
            if (document.getElementById('timer-launches')) {
                document.getElementById('timer-launches').textContent = formatTime(nextRefresh.launches - now);
            }
            if (document.getElementById('timer-weather')) {
                document.getElementById('timer-weather').textContent = formatTime(nextRefresh.weather - now);
            }

            // Check if any timer expired
            if (now >= nextRefresh.metrics) {
                fetchMetrics();
                nextRefresh.metrics = now + refreshIntervals.metrics * 1000;
            }
            if (now >= nextRefresh.narratives) {
                fetchNarratives();
                nextRefresh.narratives = now + refreshIntervals.narratives * 1000;
            }
            if (now >= nextRefresh.launches) {
                fetchLaunches();
                nextRefresh.launches = now + refreshIntervals.launches * 1000;
            }
            if (now >= nextRefresh.weather) {
                fetchWeatherAll();
                nextRefresh.weather = now + refreshIntervals.weather * 1000;
            }
        }

        function changeRange(range) {
            currentRange = range;
            ['1h', '24h', '7d', '30d'].forEach(r => {
                const btn = document.getElementById(`range-${r}`);
                if (btn) {
                    if (r === range) {
                        btn.classList.add('range-active');
                        btn.classList.remove('text-slate-400', 'hover:text-slate-200');
                        btn.classList.add('text-white');
                    } else {
                        btn.classList.remove('range-active', 'text-white');
                        btn.classList.add('text-slate-400', 'hover:text-slate-200');
                    }
                }
            });
            fetchMetrics();
            // Reset metrics timer
            nextRefresh.metrics = Date.now() + refreshIntervals.metrics * 1000;
        }

        async function resetMetrics() {
            if (!confirm('Are you sure you want to reset all metrics and history? This cannot be undone.')) {
                return;
            }

            try {
                const response = await fetch('/reset_metrics', { method: 'POST' });
                const result = await response.json();
                if (result.status === 'Success') {
                    // Force refresh metrics immediately
                    fetchMetrics();
                    alert('Metrics have been reset successfully.');
                } else {
                    alert('Error: ' + result.message);
                }
            } catch (error) {
                console.error('Error resetting metrics:', error);
                alert('Failed to reset metrics. See console for details.');
            }
        }

        function showTab(tab) {
            ['narratives', 'launches', 'weather'].forEach(t => {
                document.getElementById(`tab-${t}`).classList.remove('tab-active');
                document.getElementById(`tab-${t}`).classList.add('text-slate-400');
                document.getElementById(`content-${t}`).classList.add('hidden');
            });

            document.getElementById(`tab-${tab}`).classList.add('tab-active');
            document.getElementById(`tab-${tab}`).classList.remove('text-slate-400');
            document.getElementById(`content-${tab}`).classList.remove('hidden');

            // Note: Automatic fetches removed from here to make it strictly timer-based
            // and prevent unnecessary API calls/loading states when switching tabs.
        }

        async function fetchMetrics() {
            try {
                const response = await fetch(`/metrics?range=${currentRange}&internal=true`);
                const data = await response.json();

                const current = data.current || {};
                const rangeStats = data.range_stats || {};
                const history = data.history || [];

                // Use live absolute totals for the main metrics
                const total = current.total_requests || 0;
                const hits = current.cache_hits || 0;
                const apiCalls = current.api_calls || 0;

                document.getElementById('metric-total-requests').textContent = total.toLocaleString();
                document.getElementById('metric-cache-hits').textContent = hits.toLocaleString();
                document.getElementById('metric-api-calls').textContent = apiCalls.toLocaleString();

                const efficiency = total > 0 ? Math.round((hits / total) * 100) : 0;
                document.getElementById('metric-efficiency').textContent = efficiency + '%';

                document.getElementById('stat-hits-day').textContent = (data.hits_per_day || 0).toLocaleString();

                // Update charts
                if (history.length > 0) {
                    const updateChart = (chart, key, isEfficiency = false) => {
                        const values = [];
                        for (let i = 0; i < history.length; i++) {
                            if (isEfficiency) {
                                const t = history[i].data.total_requests || 0;
                                values.push(t > 0 ? (history[i].data.cache_hits / t) * 100 : 0);
                            } else {
                                if (i === 0) {
                                    values.push(0);
                                } else {
                                    const diff = (history[i].data[key] || 0) - (history[i-1].data[key] || 0);
                                    values.push(Math.max(0, diff));
                                }
                            }
                        }

                        chart.data.labels = history.map(h => '');
                        chart.data.datasets[0].data = values;
                        chart.update('none');
                    };

                    updateChart(charts.requests, 'total_requests');
                    updateChart(charts.hits, 'cache_hits');
                    updateChart(charts.api, 'api_calls');
                    updateChart(charts.efficiency, '', true);
                }
            } catch (error) {
                console.error('Error fetching metrics:', error);
            }
        }

        function formatValue(val) {
            if (val === null || val === undefined) return '<span class="text-slate-600 italic text-[10px]">null</span>';
            if (val === '') return '<span class="text-slate-600 italic text-[10px]">empty</span>';
            if (typeof val === 'boolean') return `<span class="${val ? 'text-emerald-400' : 'text-red-400'} font-bold text-[10px]">${val}</span>`;
            if (typeof val === 'string' && (val.startsWith('http://') || val.startsWith('https://'))) {
                const isImage = /\.(jpg|jpeg|png|gif|webp|bmp|svg)($|\?)/i.test(val);
                if (isImage) {
                    return `
                        <div class="flex flex-col gap-2">
                            <a href="${val}" target="_blank" class="text-blue-400 hover:underline truncate block max-w-full text-[10px]">${val}</a>
                            <img src="${val}" class="max-w-full h-auto rounded-lg border border-slate-800 shadow-sm mt-1" onerror="this.style.display='none'">
                        </div>
                    `;
                }
                return `<a href="${val}" target="_blank" class="text-blue-400 hover:underline truncate block max-w-full text-[10px]">${val}</a>`;
            }
            return `<span class="text-slate-300 break-words text-[10px]">${val}</span>`;
        }

        function renderSubData(val, depth = 0) {
            if (val === null || val === undefined || val === '') return formatValue(val);
            if (depth > 3) {
                const str = JSON.stringify(val);
                return `<span class="text-[9px] text-slate-500 italic font-mono" title='${str.replace(/'/g, "&apos;")}'>${str.length > 40 ? str.substring(0, 40) + '...' : str}</span>`;
            }

            if (Array.isArray(val)) {
                if (val.length === 0) return formatValue('');
                return val.map(v => `
                    <div class="pl-2 border-l border-slate-800/30 my-1">
                        ${(typeof v === 'object' && v !== null) ? renderSubData(v, depth + 1) : formatValue(v)}
                    </div>
                `).join('');
            }

            if (typeof val === 'object') {
                return Object.entries(val).map(([k, v]) => {
                    return `
                        <div class="flex flex-col mt-1">
                            <p class="text-[9px] text-slate-600 uppercase font-medium tracking-tight">${k.replace(/_/g, ' ')}</p>
                            ${(typeof v === 'object' && v !== null) ? renderSubData(v, depth + 1) : formatValue(v)}
                        </div>
                    `;
                }).join('');
            }

            return formatValue(val);
        }

        function renderDataCards(data) {
            if (!data || typeof data !== 'object') return '';

            let html = '<div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">';

            // Prioritize these fields to appear first
            const priority = ['status', 'net', 'window_start', 'window_end', 'probability', 'holdreason', 'failreason', 'rocket', 'mission', 'pad'];

            const keys = Object.keys(data).sort((a, b) => {
                const aPrio = priority.indexOf(a);
                const bPrio = priority.indexOf(b);
                if (aPrio !== -1 && bPrio !== -1) return aPrio - bPrio;
                if (aPrio !== -1) return -1;
                if (bPrio !== -1) return 1;

                const aIsObj = typeof data[a] === 'object' && data[a] !== null;
                const bIsObj = typeof data[b] === 'object' && data[b] !== null;
                return aIsObj - bIsObj;
            });

            for (const key of keys) {
                const value = data[key];

                html += `
                    <div class="bg-slate-950/40 p-3 rounded-xl border border-slate-800/50 space-y-1.5 flex flex-col">
                        <p class="text-[10px] text-slate-500 uppercase font-bold tracking-wider border-b border-slate-800/50 pb-1">${key.replace(/_/g, ' ')}</p>
                        <div class="flex-1">
                            ${(typeof value === 'object' && value !== null) ? renderSubData(value) : formatValue(value)}
                        </div>
                    </div>
                `;
            }

            html += '</div>';
            return html;
        }

        async function fetchNarratives(force = false) {
            try {
                const url = force ? '/recent_launches_narratives?force=true&internal=true' : '/recent_launches_narratives?internal=true';
                const response = await fetch(url);
                const data = await response.json();
                const list = document.getElementById('narratives-list');
                list.innerHTML = '';

                if (data.descriptions && data.descriptions.length > 0) {
                    data.descriptions.forEach(desc => {
                        const parts = desc.split(': ', 2);
                        const date = parts[0];
                        const text = parts[1] || '';

                        const div = document.createElement('div');
                        div.className = 'ticker-item bg-slate-800/40 p-4 rounded-r-lg border-l-4 border-blue-500 hover:bg-slate-800/60 transition-colors';
                        div.innerHTML = `
                            <div class="flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-4">
                                <span class="text-blue-400 font-mono font-bold whitespace-nowrap">${date}</span>
                                <p class="text-slate-200 leading-relaxed">${text}</p>
                            </div>
                        `;
                        list.appendChild(div);
                    });
                } else {
                    list.innerHTML = '<p class="text-slate-500 text-center py-8">No narratives available.</p>';
                }

                if (data.last_updated) {
                    syncTimer('narratives', data.last_updated);
                    const luDate = new Date(data.last_updated);
                    const luUtc = luDate.getUTCHours().toString().padStart(2, '0') + ':' + 
                                 luDate.getUTCMinutes().toString().padStart(2, '0') + ':' + 
                                 luDate.getUTCSeconds().toString().padStart(2, '0') + ' UTC';
                    document.getElementById('last-updated').textContent = 'Last updated: ' + luUtc;
                }
            } catch (error) {
                console.error('Error fetching narratives:', error);
            }
        }

        async function fetchLaunches(force = false) {
            const upList = document.getElementById('upcoming-launches-list');

            try {
                const url = force ? '/launches_slim?force=true&internal=true' : '/launches_slim?internal=true';
                const response = await fetch(url);
                const data = await response.json();

                allPreviousLaunches = data.previous || [];

                renderList(upList, data.upcoming);
                renderPreviousList(false);

                if (data.last_updated) {
                    syncTimer('launches', data.last_updated);
                }
            } catch (error) {
                console.error('Error fetching launches:', error);
                const upList = document.getElementById('upcoming-launches-list');
                const prevList = document.getElementById('previous-launches-list');
                if (upList) upList.innerHTML = '<p class="text-red-400 text-center py-4">Error loading upcoming launches.</p>';
                if (prevList) prevList.innerHTML = '<p class="text-red-400 text-center py-4">Error loading previous launches.</p>';
            }
        }

        function renderList(el, launches, isHistorical = false) {
            if (!isHistorical) el.innerHTML = '';
            if (!launches || launches.length === 0) {
                if (!isHistorical) el.innerHTML = '<p class="text-slate-500 text-center py-4">No launches found.</p>';
                return;
            }
            launches.forEach(l => {
                const div = document.createElement('div');
                div.className = 'launch-card border-b border-slate-800 last:border-0 hover:bg-slate-800/10 transition-all';

                const id = 'details-' + l.id;
                const rawId = 'raw-' + l.id;

                div.innerHTML = `
                    <div class="p-4 cursor-pointer" onclick="toggleLaunch('${l.id}')">
                        <div class="flex items-center justify-between">
                            <div class="flex flex-col">
                                <span class="font-bold text-slate-100">${l.mission}</span>
                                <span class="text-xs text-slate-400">${l.rocket} • ${l.pad}</span>
                            </div>
                            <div class="flex flex-col items-end text-right">
                                <div class="flex items-center gap-2 mb-1">
                                    <span class="text-sm font-mono text-blue-400">${l.date} ${l.time}</span>
                                    <i data-lucide="chevron-down" class="w-4 h-4 text-slate-500"></i>
                                </div>
                                <span class="text-[10px] px-2 py-0.5 rounded bg-slate-800 uppercase tracking-tighter ${l.status === 'Success' ? 'text-emerald-400' : 'text-yellow-400'}">${l.status}</span>
                            </div>
                        </div>
                    </div>

                    <div id="${id}" class="hidden px-4 pb-6 space-y-4 border-t border-slate-800/50 pt-4 bg-slate-900/30">
                        ${(l.image && typeof l.image === 'string') ? `<img src="${l.image}" class="w-full h-48 object-cover rounded-xl border border-slate-700 shadow-lg" onerror="this.style.display='none'">` : ''}

                        ${l.description ? `<p class="text-sm text-slate-300 leading-relaxed bg-slate-950/50 p-4 rounded-xl border border-slate-800">${l.description}</p>` : ''}

                        <div class="space-y-4">
                            <h3 class="text-[10px] font-bold uppercase tracking-widest text-slate-500 mb-2 border-b border-slate-800 pb-1">Detailed Mission Data</h3>
                            <div id="details-content-${l.id}" class="min-h-[50px] flex flex-col justify-center">
                                <div class="animate-pulse flex space-x-2">
                                    <div class="h-4 bg-slate-800 rounded w-full"></div>
                                </div>
                                <span class="text-[10px] text-slate-600 italic mt-2 text-center">Loading detailed mission data...</span>
                            </div>
                        </div>

                        <div class="flex flex-wrap gap-3">
                            ${(l.video_url && typeof l.video_url === 'string') ? `
                            <a href="${l.video_url}" target="_blank" class="flex items-center gap-2 px-3 py-1.5 bg-red-500/10 hover:bg-red-500/20 text-red-400 rounded-lg transition-colors border border-red-500/20 text-xs font-semibold">
                                <i data-lucide="play-circle" class="w-4 h-4"></i> Webcast
                            </a>` : ''}
                            ${(l.x_video_url && typeof l.x_video_url === 'string') ? `
                            <a href="${l.x_video_url}" target="_blank" class="flex items-center gap-2 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg transition-colors border border-slate-700 text-xs font-semibold">
                                <i data-lucide="twitter" class="w-4 h-4"></i> X Update
                            </a>` : ''}
                            <button onclick="document.getElementById('${rawId}').classList.toggle('hidden')" class="flex items-center gap-2 px-3 py-1.5 bg-blue-500/10 hover:bg-blue-500/20 text-blue-400 rounded-lg transition-colors border border-blue-500/20 text-xs font-semibold ml-auto">
                                <i data-lucide="code" class="w-4 h-4"></i> View Raw Data
                            </button>
                        </div>

                        <div id="${rawId}" class="hidden mt-4">
                            <div class="flex items-center justify-between mb-2">
                                <span class="text-[10px] text-slate-500 uppercase font-bold">API Response Object</span>
                                <button onclick="navigator.clipboard.writeText(this.parentElement.nextElementSibling.textContent)" class="text-[10px] text-blue-400 hover:text-blue-300 uppercase font-bold">Copy JSON</button>
                            </div>
                            <pre id="raw-content-${l.id}" class="bg-slate-950 p-4 rounded-xl border border-slate-800 text-[10px] text-slate-400 overflow-x-auto font-mono max-h-60">Loading JSON...</pre>
                        </div>
                    </div>
                `;
                el.appendChild(div);
            });
            lucide.createIcons();
        }

        function renderPreviousList(append = false) {
            const el = document.getElementById('previous-launches-list');
            if (!append) {
                el.innerHTML = '';
                displayedPreviousCount = 0;
            }

            const existingBtn = document.getElementById('btn-load-more');
            if (existingBtn) existingBtn.remove();

            const start = displayedPreviousCount;
            const end = Math.min(start + (append ? 50 : 20), allPreviousLaunches.length);
            const launches = allPreviousLaunches.slice(start, end);

            renderList(el, launches, true);
            displayedPreviousCount = end;

            if (displayedPreviousCount < allPreviousLaunches.length) {
                const btn = document.createElement('button');
                btn.id = 'btn-load-more';
                btn.className = 'w-full py-8 text-slate-400 hover:text-white font-bold transition-all border-t border-slate-800 bg-slate-900/10 hover:bg-slate-900/30 flex items-center justify-center gap-2';
                btn.innerHTML = `<i data-lucide="plus-circle" class="w-5 h-5"></i> Load More (${allPreviousLaunches.length - displayedPreviousCount} remaining)`;
                btn.onclick = () => {
                    renderPreviousList(true);
                };
                el.appendChild(btn);
                lucide.createIcons();
            }
        }

        function renderWeatherCard(card, loc, data) {
            const getFlightCategoryColor = (cat) => {
                switch(cat) {
                    case 'VFR': return 'text-emerald-400';
                    case 'MVFR': return 'text-blue-400';
                    case 'IFR': return 'text-yellow-400';
                    case 'LIFR': return 'text-red-400';
                    default: return 'text-slate-400';
                }
            };

            const getWeatherIcon = (code) => {
                // WMO Weather interpretation codes (WW)
                if (code === 0) return 'sun';
                if (code <= 3) return 'cloud-sun';
                if (code <= 48) return 'cloud';
                if (code <= 67) return 'cloud-rain';
                if (code <= 77) return 'cloud-snow';
                if (code <= 82) return 'cloud-rain';
                if (code <= 86) return 'cloud-snow';
                if (code <= 99) return 'cloud-lightning';
                return 'cloud-sun';
            };

            let forecastHtml = '';
            if (data.forecast && data.forecast.daily) {
                forecastHtml = `
                    <div class="mt-4 pt-4 border-t border-slate-800">
                        <p class="text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-3">7-Day Forecast</p>
                        <div class="grid grid-cols-7 gap-1">
                            ${data.forecast.daily.time.map((time, i) => {
                                const date = new Date(time + 'T00:00:00');
                                const dayName = date.toLocaleDateString('en-US', { weekday: 'short' });
                                const maxTemp = Math.round(data.forecast.daily.temperature_2m_max[i]);
                                const minTemp = Math.round(data.forecast.daily.temperature_2m_min[i]);
                                const code = data.forecast.daily.weathercode[i];
                                return `
                                    <div class="flex flex-col items-center p-1.5 rounded-lg forecast-day cursor-pointer transition-colors" 
                                         onclick="showHourly('${loc}', '${time}', ${i})">
                                        <span class="text-[9px] text-slate-500 font-bold uppercase">${dayName}</span>
                                        <i data-lucide="${getWeatherIcon(code)}" class="w-4 h-4 my-1 text-blue-400"></i>
                                        <span class="text-[10px] font-bold">${maxTemp}°</span>
                                        <span class="text-[9px] text-slate-500">${minTemp}°</span>
                                    </div>
                                `;
                            }).join('')}
                        </div>
                    </div>
                `;
            }

            card.innerHTML = `
                <div class="flex items-center justify-between mb-4">
                    <div class="flex flex-col">
                        <h3 class="text-xl font-bold">${loc}</h3>
                        <span class="text-[10px] font-bold uppercase tracking-widest ${getFlightCategoryColor(data.flight_category)}">${data.flight_category || 'Unknown'}</span>
                    </div>
                    <i data-lucide="cloud-sun" class="text-blue-400 w-6 h-6"></i>
                </div>
                <div class="grid grid-cols-3 gap-y-4 gap-x-4">
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Temp</p>
                        <p class="text-lg font-semibold">${Math.round(data.temperature_f)}°F <span class="text-[10px] text-slate-400 font-normal">/ ${Math.round(data.temperature_c)}°C</span></p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Dewpoint</p>
                        <p class="text-lg font-semibold">${Math.round(data.dewpoint_f)}°F <span class="text-[10px] text-slate-400 font-normal">/ ${Math.round(data.dewpoint_c)}°C</span></p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Humidity</p>
                        <p class="text-lg font-semibold">${data.humidity}%</p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Wind</p>
                        <p class="text-lg font-semibold">${Math.round(data.live_wind && data.live_wind.speed_kts !== undefined ? data.live_wind.speed_kts : data.wind_speed_kts)}${ (data.live_wind && data.live_wind.gust_kts) ? `<span class="text-red-400 text-sm ml-1">G${Math.round(data.live_wind.gust_kts)}</span>` : (data.wind_gust_kts ? `<span class="text-red-400 text-sm ml-1">G${data.wind_gust_kts}</span>` : '')} <span class="text-[10px] text-slate-400 font-normal">kts</span></p>
                        ${data.live_wind ? `<p class="text-[8px] text-blue-500 font-bold mt-0.5"><i data-lucide="zap" class="w-2 h-2 inline-block"></i> LIVE</p>` : ''}
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Direction</p>
                        <p class="text-lg font-semibold">${data.live_wind && data.live_wind.direction !== undefined ? data.live_wind.direction : data.wind_direction}°</p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Visibility</p>
                        <p class="text-lg font-semibold">${data.visibility_sm} <span class="text-[10px] text-slate-400 font-normal">sm</span></p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Pressure</p>
                        <p class="text-lg font-semibold">${data.altimeter_inhg ? data.altimeter_inhg.toFixed(2) : '29.92'} <span class="text-[10px] text-slate-400 font-normal">inHg</span></p>
                    </div>
                    <div>
                        <p class="text-[9px] text-slate-500 uppercase font-bold tracking-wider mb-1">Clouds</p>
                        <p class="text-lg font-semibold">${data.cloud_cover}%</p>
                    </div>
                </div>
                ${forecastHtml}
                <div class="mt-4 pt-3 border-t border-slate-800">
                    <p class="text-[9px] font-mono text-slate-600 truncate uppercase" title="${data.raw || ''}">${data.raw || 'No raw METAR data'}</p>
                </div>
            `;
        }

        let lastWeatherData = null;

        function showHourly(loc, dateStr, dayIndex) {
            if (!lastWeatherData || !lastWeatherData[loc] || !lastWeatherData[loc].forecast) return;
            const forecast = lastWeatherData[loc].forecast;
            const modal = document.getElementById('weather-modal');
            const content = document.getElementById('modal-content');
            const title = document.getElementById('modal-title');
            const subtitle = document.getElementById('modal-subtitle');

            const date = new Date(dateStr + 'T00:00:00');
            title.textContent = `${loc} - ${date.toLocaleDateString('en-US', { weekday: 'long', month: 'short', day: 'numeric' })}`;
            subtitle.textContent = "Hourly Temperature (°C)";

            content.innerHTML = '';

            // Hourly data starts from index (dayIndex * 24)
            const startIndex = dayIndex * 24;
            for (let i = 0; i < 24; i++) {
                const idx = startIndex + i;
                if (idx >= forecast.hourly.time.length) break;

                const timeStr = forecast.hourly.time[idx];
                const hour = new Date(timeStr).getHours();
                const temp = Math.round(forecast.hourly.temperature_2m[idx]);
                const windSpeed = Math.round(forecast.hourly.windspeed_10m[idx]);
                const windDir = forecast.hourly.winddirection_10m[idx];

                const item = document.createElement('div');
                item.className = 'flex flex-col items-center p-3 bg-slate-800/50 rounded-xl border border-slate-700/50';
                item.innerHTML = `
                    <span class="text-[10px] font-bold text-slate-400 mb-1">${hour}:00</span>
                    <span class="text-sm font-bold text-white">${temp}°C</span>
                    <span class="text-[9px] text-slate-500 mt-1">${Math.round(temp * 9/5 + 32)}°F</span>
                    <div class="mt-2 pt-2 border-t border-slate-700/50 w-full flex flex-col items-center">
                         <span class="text-[10px] font-bold text-blue-400">${windSpeed} km/h</span>
                         <span class="text-[8px] text-slate-500 uppercase">${windDir}°</span>
                    </div>
                `;
                content.appendChild(item);
            }

            modal.classList.remove('hidden');
            document.body.style.overflow = 'hidden';
            lucide.createIcons();
        }

        function closeWeatherModal() {
            const modal = document.getElementById('weather-modal');
            modal.classList.add('hidden');
            document.body.style.overflow = 'auto';
        }

        async function fetchWeatherAll(force = false) {
            const container = document.getElementById('weather-grid');

            // Show loaders
            container.innerHTML = '';
            ['Starbase', 'Vandy', 'Cape', 'Hawthorne', 'Bastrop'].forEach(loc => {
                const card = document.createElement('div');
                card.className = 'bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col gap-4';
                card.innerHTML = `<div class="animate-pulse h-32 bg-slate-800 rounded"></div>`;
                container.appendChild(card);
            });

            try {
                const url = force ? `/weather_all?force=true&internal=true` : `/weather_all?internal=true`;
                const response = await fetch(url);
                const data = await response.json();
                lastWeatherData = data.weather;

                container.innerHTML = '';
                if (data.weather) {
                    Object.entries(data.weather).forEach(([loc, weatherData]) => {
                        const card = document.createElement('div');
                        card.className = 'bg-slate-900 border border-slate-800 p-6 rounded-2xl flex flex-col gap-4';
                        renderWeatherCard(card, loc, weatherData);
                        container.appendChild(card);
                    });
                    lucide.createIcons();
                }

                if (data.last_updated) {
                    syncTimer('weather', data.last_updated);
                }
            } catch (error) {
                container.innerHTML = '<p class="text-red-400 text-center py-4">Error loading weather.</p>';
            }
        }

        async function refreshTab(tab) {
            const icon = document.getElementById(`refresh-icon-${tab}`);
            if (icon) icon.classList.add('animate-spin');

            try {
                if (tab === 'narratives') await fetchNarratives(true);
                if (tab === 'launches') await fetchLaunches(true);
                if (tab === 'weather') await fetchWeatherAll(true);

                // Reset timer for this specific tab after manual refresh
                nextRefresh[tab] = Date.now() + refreshIntervals[tab] * 1000;

                // Also update metrics as a force refresh counts as API calls
                fetchMetrics();
                nextRefresh.metrics = Date.now() + refreshIntervals.metrics * 1000;
            } catch (error) {
                console.error(`Error refreshing ${tab}:`, error);
            } finally {
                if (icon) {
                    setTimeout(() => icon.classList.remove('animate-spin'), 500);
                }
            }
        }

        // --- Seeding Logic ---
        let seedingPollInterval = null;

        async function triggerSeeding() {
            const btn = document.getElementById('btn-seed-history');
            btn.disabled = true;
            btn.innerHTML = '<i data-lucide="loader-2" class="w-5 h-5 animate-spin"></i> Triggering...';
            lucide.createIcons();

            try {
                const response = await fetch('/seed_history', { method: 'POST' });
                const data = await response.json();
                console.log('Seeding response:', data);

                // Small delay to let the background thread start and update status
                setTimeout(startSeedingPoll, 1000);
            } catch (error) {
                console.error('Error triggering seeding:', error);
                btn.disabled = false;
                btn.innerHTML = '<i data-lucide="database-zap" class="w-5 h-5"></i> Seed History';
                lucide.createIcons();
            }
        }

        async function stopSeeding() {
            const btn = document.getElementById('btn-stop-seeding');
            btn.disabled = true;
            btn.innerHTML = '<i data-lucide="loader-2" class="w-5 h-5 animate-spin"></i> Stopping...';
            lucide.createIcons();

            try {
                const response = await fetch('/stop_seeding', { method: 'POST' });
                const data = await response.json();
                console.log('Stop response:', data);
            } catch (error) {
                console.error('Error stopping seeding:', error);
                btn.disabled = false;
                btn.innerHTML = '<i data-lucide="square" class="w-5 h-5"></i> Stop Seeding';
                lucide.createIcons();
            }
        }

        function startSeedingPoll() {
            if (seedingPollInterval) clearInterval(seedingPollInterval);
            pollSeedingStatus();
            seedingPollInterval = setInterval(pollSeedingStatus, 3000);
        }

        async function pollSeedingStatus() {
            try {
                const response = await fetch('/seed_status');
                const data = await response.json();

                const btn = document.getElementById('btn-seed-history');
                const stopBtn = document.getElementById('btn-stop-seeding');
                const tag = document.getElementById('seed-status-tag');
                const count = document.getElementById('seed-count');
                const oldest = document.getElementById('seed-oldest');

                count.textContent = (data.total_pulled || 0).toLocaleString();
                oldest.textContent = data.oldest_launch ? data.oldest_launch.split('T')[0] : '--';

                if (data.is_running) {
                    btn.disabled = true;
                    btn.innerHTML = '<i data-lucide="loader-2" class="w-5 h-5 animate-spin"></i> Seeding...';
                    stopBtn.classList.remove('hidden');
                    // Only reset stop button text if not already in "Stopping..." state
                    if (!stopBtn.disabled) {
                        stopBtn.innerHTML = '<i data-lucide="square" class="w-5 h-5"></i> Stop Seeding';
                    }
                    tag.textContent = 'Active';
                    tag.className = 'text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-400 animate-pulse';
                } else {
                    btn.disabled = false;
                    btn.innerHTML = '<i data-lucide="database-zap" class="w-5 h-5"></i> Seed History';
                    stopBtn.classList.add('hidden');
                    tag.textContent = data.last_status || 'Idle';
                    tag.className = 'text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-slate-700 text-slate-400';

                    // If it stopped and we are polling, we can stop if it's completed or hit limit
                    if (!data.is_running && seedingPollInterval && data.last_status !== 'Starting batch fetch...') {
                        // We keep it polling just in case, or stop it to save resources?
                        // Let's keep it but at a much slower rate? No, let's just stop if it's Idle.
                    }
                }
                lucide.createIcons();
            } catch (error) {
                console.error('Error polling seeding status:', error);
            }
        }

        // Initial load - Fetch all data once to bootstrap the UI
        fetchMetrics();
        fetchNarratives();
        fetchLaunches();
        fetchWeatherAll();
        startSeedingPoll();

        // Start the master timer loop (updates UI countdowns and triggers refreshes)
        setInterval(updateTimers, 1000);
    </script>
</body>
</html>
    """


@app.post("/refresh")
def refresh_cache():
    """Force refresh the cache (call this via scheduler)."""
    print("Manual cache refresh triggered via POST /refresh.")
    descriptions = refresh_narratives_internal()
    count = len(descriptions) if descriptions else 0
    return {
        "status": "Cache refreshed",
        "count": count,
        "timestamp": _utc_isoformat()
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 5000)))