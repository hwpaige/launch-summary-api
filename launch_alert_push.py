"""Countdown alerts (T-24h, T-1h, T-5m) sent from here as APNs alert pushes.

Launch Buddy used to schedule these on the phone, from the NET it last saw.
A NET that moved while the app was closed still rang at the old time: on
2026-12-05 a T-1h alert arrived with liftoff 2h11m away, the NET having
slipped 28 minutes before. Only this process sees a late change, so the
alert is decided here, against the NET at the moment it is due.

The app POSTs its APNs device token and the three toggles. Every 15 seconds
the leader process walks the upcoming list; an alert is due from its time
(NET minus the lead) for a short grace period. Before anything is sent the
launch is re-read from the short single-flight copy, as the Live Activity
end is, and the decision is run again on that NET. One send per launch and
alert: a claim that lasts half the lead stops a repeat, and lets the alert
ring again when a later NET comes round.

A launch with no announced time, on hold, scrubbed or already flown gets no
alert. An alert the phone could not take before the grace period ends is
dropped by APNs instead of arriving late.

Uses the APNs key the Live Activity pushes use. The topic is the bundle id:
``APNS_ALERT_TOPIC`` when set, else ``APNS_LIVE_ACTIVITY_TOPIC`` without its
``.push-type.liveactivity`` suffix. With no APNs config the routes still
store devices, answer ``"push": "disabled"`` (the app then keeps its own
alerts), and nothing is sent.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import live_activity_push as base
import t0_accuracy

# event -> (seconds before NET, seconds the alert stays due)
EVENTS = {
    "t24h": (24 * 3600, 20 * 60),
    "t1h": (3600, 10 * 60),
    "t5m": (5 * 60, 3 * 60),
}
DEVICES_KEY = "launch_alert_devices_v1"
DEVICES_TABLE = "launch_alert_devices"
CLAIM_PREFIX = "launch_alert_sent_v1"
LIVE_ACTIVITY_TOPIC_SUFFIX = ".push-type.liveactivity"
# The app posts again at least daily; a device silent this long has gone.
DEVICE_LIFETIME_SEC = 60 * 86400
MAX_DEVICES = 100000
SEND_WORKERS = 8
# A re-read that says "not due after all" is kept this long, so a list copy
# that still shows the old NET does not ask again every pass.
RECHECK_HOLD_SEC = 60

_lock = threading.Lock()
_memory: dict = {}
_claims: dict = {}
_rechecked: dict = {}
_sql_store = None
_sql_store_checked = False
_logged_disabled = False


class AlertDeviceIn(BaseModel):
    token: str = Field(min_length=16)
    t24h: bool = True
    t1h: bool = True
    t5m: bool = True
    # "Launch time changed" alerts. An app build from before they existed does not
    # send this, and gets none: it has no switch to turn them off.
    changes: Optional[bool] = None
    # IANA zone name, so a changed time can be written as the phone shows it.
    tz: Optional[str] = Field(default=None, max_length=64)


def install(fastapi_app: FastAPI) -> None:
    @fastapi_app.post("/alerts/device", tags=["Alerts"])
    def register_alert_device(body: AlertDeviceIn):
        token = base._normalize_token(body.token)
        if token is None:
            raise HTTPException(status_code=400, detail="token must be hex")
        stored = upsert_device(
            token, t24h=body.t24h, t1h=body.t1h, t5m=body.t5m,
            changes=bool(body.changes), tz=body.tz,
        )
        return {"stored": stored, "push": "enabled" if apns_configured() else "disabled"}

    @fastapi_app.delete("/alerts/device/{token}", tags=["Alerts"])
    def delete_alert_device(token: str):
        normalized = base._normalize_token(token)
        return {"removed": delete_device(normalized) if normalized else False}


def start_worker() -> None:
    def run():
        time.sleep(7)
        app_module = base._app()
        if app_module is None or not getattr(app_module, "_background_enabled", False):
            return
        while getattr(app_module, "_background_enabled", False):
            try:
                if app_module.is_background_leader():
                    tick()
            except Exception as exc:
                print(f"Launch alert push tick error: {exc}")
            time.sleep(15)

    threading.Thread(target=run, daemon=True, name="launch-alert-push").start()


def alert_topic() -> str:
    explicit = base._env("APNS_ALERT_TOPIC")
    if explicit:
        return explicit
    topic = base._env("APNS_LIVE_ACTIVITY_TOPIC")
    if topic.endswith(LIVE_ACTIVITY_TOPIC_SUFFIX):
        return topic[: -len(LIVE_ACTIVITY_TOPIC_SUFFIX)]
    return ""


def apns_configured() -> bool:
    return bool(
        alert_topic()
        and all(base._env(name) for name in ("APNS_AUTH_KEY", "APNS_KEY_ID", "APNS_TEAM_ID"))
    )


def upsert_device(
    token: str, *, t24h: bool, t1h: bool, t5m: bool, changes: bool = False, tz: Optional[str] = None
) -> bool:
    """Store the device and its toggles. All of them off removes it."""
    if not (t24h or t1h or t5m or changes):
        delete_device(token)
        return False
    now = time.time()
    with _lock:
        previous = _get(token) or {}
        _put(token, {
            "token": token,
            "t24h": bool(t24h),
            "t1h": bool(t1h),
            "t5m": bool(t5m),
            "changes": bool(changes),
            "tz": tz.strip() if isinstance(tz, str) and tz.strip() else None,
            "registered_at": previous.get("registered_at") or now,
            "updated_at": now,
        })
    return True


def delete_device(token: str) -> bool:
    with _lock:
        return _remove(token)


def is_time_announced(launch: Optional[dict], raw: Optional[dict]) -> bool:
    """The liftoff time is known, not only the day. Same rule as the app."""
    name = None
    if isinstance(raw, dict):
        precision = raw.get("net_precision")
        if isinstance(precision, dict):
            name = precision.get("name")
        elif isinstance(precision, str):
            name = precision
    if not name and isinstance(launch, dict) and isinstance(launch.get("net_precision"), str):
        name = launch.get("net_precision")
    if name:
        text = name.lower()
        return any(word in text for word in ("second", "minute", "hour"))
    status, status_id = base._status(launch, raw)
    try:
        if int(status_id) == 2:
            return False
    except (TypeError, ValueError):
        pass
    text = (status or "").strip().lower()
    return not (text == "tbd" or "to be determined" in text)


def due_event(event: str, launch: Optional[dict], raw: Optional[dict], now: datetime) -> Optional[dict]:
    """Pure decision: is this alert due for this launch right now. None means no."""
    lead, grace = EVENTS[event]
    net = base._launch_net(launch, raw, {})
    if net is None or not is_time_announced(launch, raw):
        return None
    status, status_id = base._status(launch, raw)
    if base._is_hold(status) or base._is_scrub(status) or base._has_flown(status, status_id):
        return None
    fire = net.timestamp() - lead
    if not fire <= now.timestamp() < fire + grace:
        return None
    return {"event": event, "net_unix": net.timestamp(), "fire_unix": fire, "expires_unix": fire + grace}


def claim_seconds(event: str) -> int:
    """How long one send blocks a repeat for the same launch and alert.

    Half the lead, so the alert can ring again when a later NET comes round, but
    never less than the time the alert stays due. T-5m is due for three minutes and
    half its lead is two and a half: the claim ran out inside the window and every
    T-5m alert was sent twice, 151 seconds apart.
    """
    lead, grace = EVENTS[event]
    return max(lead // 2, grace + 60)


def alert_copy(event: str, launch: dict) -> dict:
    """Built-in template text for this alert. Does not call xAI."""
    app_module = base._app()
    if app_module is not None and launch.get("id"):
        try:
            payload = app_module._list_notify_request(launch, event)
            title, body = app_module.fallback_notify_copy(payload)
            return {"title": title, "body": body}
        except Exception:
            pass
    copies = launch.get("notify_copy")
    copy = copies.get(event) if isinstance(copies, dict) else None
    if isinstance(copy, dict) and copy.get("title") and copy.get("body"):
        return {"title": str(copy["title"]), "body": str(copy["body"])}
    mission = str(launch.get("mission") or launch.get("name") or "Upcoming launch")
    mission = mission.split("|")[-1].strip() or "Upcoming launch"
    label = {"t24h": "T-24h", "t1h": "T-1h", "t5m": "T-5m"}[event]
    when = {"t24h": "T-24 hours", "t1h": "T-1 hour", "t5m": "lifts off in 5 minutes"}[event]
    return {"title": f"{label}: {mission}", "body": f"{mission} {when}."}


def alert_payload(event: str, launch: dict) -> dict:
    """Same keys the app's own alert carried, so a tap opens the launch."""
    launch_id = str(launch.get("id"))
    return {
        "aps": {
            "alert": alert_copy(event, launch),
            "sound": "default",
            "thread-id": launch_id,
            "interruption-level": "active",
        },
        "launch_id": launch_id,
        "event": event,
        "deeplink": f"launchbuddy://launch/{launch_id}",
    }


def send_alert(
    client, token: str, payload: dict, collapse_id: str, expires_unix: float,
    push_type: str = "alert", priority: int = 10,
) -> dict:
    try:
        response = client.post(
            f"https://{base._apns_host()}/3/device/{token}",
            headers={
                "authorization": f"bearer {base._apns_jwt()}",
                "apns-topic": alert_topic(),
                "apns-push-type": push_type,
                "apns-priority": str(priority),
                "apns-expiration": str(int(expires_unix)),
                "apns-collapse-id": collapse_id[:64],
            },
            json=payload,
        )
    except Exception as exc:
        print(f"Launch alert APNs transport error: {exc}")
        return {"sent": False, "reason": "transport"}
    if response.status_code == 200:
        return {"sent": True}
    reason = base._apns_reason((response.text or "")[:300])
    if response.status_code == 410 or reason in base.DEAD_TOKEN_REASONS:
        return {"sent": False, "unregistered": True, "reason": reason}
    print(f"Launch alert APNs {response.status_code}: {reason}")
    return {"sent": False, "status": response.status_code, "reason": reason}


def tick(
    now: Optional[datetime] = None,
    launches: Optional[list] = None,
    refresh: Optional[Callable] = None,
    sender: Optional[Callable] = None,
) -> dict:
    """Send every alert that is due. No-ops when APNs is not configured.

    ``launches`` is the upcoming list, ``refresh(launch_id)`` returns a fresh
    ``(launch, raw)`` and ``sender(token, payload, collapse_id, expires_unix)``
    posts one alert; each defaults to the live source.
    """
    global _logged_disabled
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    if not apns_configured():
        if not _logged_disabled:
            print("Launch alert push disabled; APNs is not configured")
            _logged_disabled = True
        return {"push": "disabled", "sent": 0}

    upcoming = launches if launches is not None else _default_upcoming()
    fresh = refresh or (base._default_refresh if launches is None else None)
    sent = 0
    alerts = []
    for launch in upcoming:
        if not isinstance(launch, dict) or not launch.get("id"):
            continue
        launch_id = str(launch["id"])
        if launch_id.startswith("debug-sim-"):
            continue
        for event in EVENTS:
            if due_event(event, launch, None, moment) is None:
                continue
            row, due = launch, None
            if fresh is not None:
                held = _rechecked.get((launch_id, event))
                if held is not None and moment.timestamp() - held < RECHECK_HOLD_SEC:
                    continue
                try:
                    fresh_launch, raw = fresh(launch_id)
                except Exception as exc:
                    print(f"Launch alert re-read failed ({launch_id}): {exc}")
                    fresh_launch, raw = None, None
                row = fresh_launch if isinstance(fresh_launch, dict) else launch
                due = due_event(event, row, raw, moment)
                if due is None:
                    # The list copy is behind: the NET moved, or the count stopped.
                    _rechecked[(launch_id, event)] = moment.timestamp()
                    continue
            else:
                due = due_event(event, launch, None, moment)
            if not _claim(launch_id, event, claim_seconds(event), moment.timestamp()):
                continue
            alerts.append((event, row if row.get("id") else launch, due))

    if not alerts:
        return {"push": "enabled", "sent": 0}

    with _lock:
        devices = {key: dict(value) for key, value in _load().items() if isinstance(value, dict)}
    _prune(devices, moment.timestamp())
    for event, launch, due in alerts:
        payload = alert_payload(event, launch)
        collapse_id = f"{event}_{launch.get('id')}"
        tokens = [token for token, device in devices.items() if device.get(event)]
        results = _send_all(tokens, payload, collapse_id, due["expires_unix"], sender)
        delivered = 0
        for token, result in results:
            if result.get("sent"):
                delivered += 1
            elif result.get("unregistered"):
                devices.pop(token, None)
                delete_device(token)
        sent += delivered
        t0_accuracy.record_push(event, launch, due, len(tokens), delivered, moment.timestamp())
        print(f"Launch alert {event} for {launch.get('id')}: {delivered} of {len(tokens)} sent")
    return {"push": "enabled", "sent": sent}


def _send_all(
    tokens: list, payload: dict, collapse_id: str, expires_unix: float, sender: Optional[Callable],
    push_type: str = "alert", priority: int = 10,
) -> list:
    if not tokens:
        return []
    if sender is not None:
        return [(token, sender(token, payload, collapse_id, expires_unix)) for token in tokens]
    try:
        import httpx
    except ImportError:
        print("Launch alert push skipped; httpx is not installed")
        return []
    try:
        base._apns_jwt()
    except Exception as exc:
        print(f"Launch alert APNs token error: {exc}")
        return []
    # One HTTP/2 connection for every device, a few requests in flight at once.
    with httpx.Client(http2=True, timeout=10.0) as client:
        with ThreadPoolExecutor(max_workers=SEND_WORKERS, thread_name_prefix="launch-alert") as pool:
            results = pool.map(
                lambda token: send_alert(client, token, payload, collapse_id, expires_unix, push_type, priority),
                tokens,
            )
            return list(zip(tokens, results))


def _default_upcoming() -> list:
    app_module = base._app()
    if app_module is None:
        return []
    try:
        data = app_module._load_launch_payload(force=False)
    except Exception:
        return []
    rows = data.get("upcoming") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else []


def _claim(launch_id: str, event: str, ttl: int, now_unix: float) -> bool:
    """True for the one caller that may send this alert. Lasts ``ttl`` seconds."""
    key = f"{CLAIM_PREFIX}:{launch_id}:{event}"
    client = _redis_client()
    if client:
        try:
            return bool(client.set(key, str(int(now_unix)), nx=True, ex=max(int(ttl), 1)))
        except Exception as exc:
            print(f"Launch alert claim error: {exc}")
    with _lock:
        for stale in [name for name, until in _claims.items() if until <= now_unix]:
            _claims.pop(stale, None)
        if key in _claims:
            return False
        _claims[key] = now_unix + ttl
        return True


def _redis_client():
    app_module = base._app()
    return getattr(app_module, "r", None) if app_module is not None else None


def _store():
    """SQL when a database is configured (devices survive a Redis restart), else Redis."""
    global _sql_store, _sql_store_checked
    if not _sql_store_checked:
        _sql_store_checked = True
        url = base._database_url()
        if url:
            try:
                import psycopg
            except ImportError:
                psycopg = None
            if psycopg is not None:
                _sql_store = base.SqlTokenStore(
                    lambda: psycopg.connect(url, connect_timeout=5), table=DEVICES_TABLE
                )
    if _sql_store is not None:
        return _sql_store
    client = _redis_client()
    return base._RedisHashStore(client, DEVICES_KEY) if client else None


def _load() -> dict:
    store = _store()
    if store is not None:
        try:
            records = store.all()
        except Exception as exc:
            print(f"Launch alert device read error: {exc}")
            return _memory
        _memory.clear()
        _memory.update(records)
    return _memory


def _get(token: str) -> Optional[dict]:
    store = _store()
    if store is not None:
        try:
            return store.get(token)
        except Exception as exc:
            print(f"Launch alert device read error: {exc}")
    return _memory.get(token)


def _put(token: str, record: dict) -> None:
    _memory[token] = dict(record)
    store = _store()
    if store is None:
        return
    try:
        store.put(token, record)
    except Exception as exc:
        print(f"Launch alert device store error: {exc}")


def _remove(token: str) -> bool:
    removed = _memory.pop(token, None) is not None
    store = _store()
    if store is None:
        return removed
    try:
        return store.delete(token) or removed
    except Exception as exc:
        print(f"Launch alert device store error: {exc}")
        return removed


def _prune(devices: dict, now_unix: float) -> None:
    """Drop devices that stopped checking in, then the oldest past MAX_DEVICES."""
    gone = [
        token for token, device in devices.items()
        if now_unix - float(device.get("updated_at") or 0) > DEVICE_LIFETIME_SEC
    ]
    if len(devices) - len(gone) > MAX_DEVICES:
        keep = sorted(
            (token for token in devices if token not in gone),
            key=lambda token: devices[token].get("updated_at") or 0,
        )
        gone.extend(keep[: len(keep) - MAX_DEVICES])
    for token in gone:
        devices.pop(token, None)
        delete_device(token)


def reset_for_tests() -> None:
    global _sql_store, _sql_store_checked, _logged_disabled
    with _lock:
        _memory.clear()
        _claims.clear()
        _rechecked.clear()
        _sql_store = None
        _sql_store_checked = False
        _logged_disabled = False
