"""Tell phones when a launch time or status changes.

The app only learned of a change when it next asked, and a closed app never asks, so
widgets and the alerts still scheduled on the phone kept the old time. The server sees
the change first. Every 15 seconds the leader process compares the upcoming list with
what it last saw and sends two kinds of push:

* A silent push (``content-available``) to every registered device, for any change to
  a NET or status, or a launch leaving the list. The app reloads its list and widgets.
  Apple delivers these when it chooses, a few an hour, so the app's own refresh stays.
* A visible "launch time changed" alert to devices with ``changes`` on, when a launch
  inside ``VISIBLE_HORIZON_SEC`` has moved at least ``VISIBLE_MIN_SHIFT_SEC`` from the
  time last announced. The body carries the new time in the device's own zone when
  the app sent one.

The first sight of a launch sends nothing, so a deploy or an empty store is quiet. Uses
the device store, APNs key and topic of the countdown alerts.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import launch_alert_push as alerts
import live_activity_push as base
import t0_accuracy

SEEN_KEY = "launch_change_seen_v1"
# A NET that moved less than this is the same NET.
NET_CHANGE_SEC = 2
SILENT_MIN_GAP_SEC = 120
SILENT_EXPIRES_SEC = 3600
VISIBLE_MIN_SHIFT_SEC = 120
VISIBLE_HORIZON_SEC = 24 * 3600
VISIBLE_COOLDOWN_SEC = 300
VISIBLE_EXPIRES_SEC = 30 * 60

_lock = threading.Lock()
_memory: dict = {}
_state = {"silent_at": 0.0, "silent_pending": False}


def start_worker() -> None:
    def run():
        time.sleep(11)
        app_module = base._app()
        if app_module is None or not getattr(app_module, "_background_enabled", False):
            return
        while getattr(app_module, "_background_enabled", False):
            try:
                if app_module.is_background_leader():
                    tick()
            except Exception as exc:
                print(f"Launch change push tick error: {exc}")
            time.sleep(15)

    threading.Thread(target=run, daemon=True, name="launch-change-push").start()


def tick(
    now: Optional[datetime] = None,
    launches: Optional[list] = None,
    sender: Optional[Callable] = None,
) -> dict:
    """Compare the list with the last one seen and push what changed."""
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    now_unix = moment.timestamp()
    upcoming = launches if launches is not None else alerts._default_upcoming()
    if not upcoming and launches is None:
        # An empty list here is a failed read far more often than an empty schedule.
        return {"silent": 0, "visible": 0}

    with _lock:
        seen = _load_seen()
        changed, moved = _compare(seen, upcoming, now_unix)
        if changed:
            _state["silent_pending"] = True

        result = {"silent": 0, "visible": 0}
        if not alerts.apns_configured():
            _save_seen(seen)
            _state["silent_pending"] = False
            return result

        devices = None
        if _state["silent_pending"] and now_unix - _state["silent_at"] >= SILENT_MIN_GAP_SEC:
            devices = _devices(now_unix)
            result["silent"] = _send_silent(list(devices), devices, now_unix, sender)
            _state["silent_at"] = now_unix
            _state["silent_pending"] = False

        for launch, entry, shift in moved:
            launch_id = str(launch["id"])
            if not alerts._claim(launch_id, "change", VISIBLE_COOLDOWN_SEC, now_unix):
                continue
            if devices is None:
                devices = _devices(now_unix)
            delivered, asked = _send_visible(launch, entry["net"], shift, devices, now_unix, sender)
            entry["announced_net"] = entry["net"]
            result["visible"] += delivered
            t0_accuracy.record_push("change", launch, {"net_unix": entry["net"]}, asked, delivered, now_unix)
            print(f"Launch time change for {launch_id}: {shift:+.0f}s, {delivered} of {asked} sent")
        _save_seen(seen)
    return result


def _compare(seen: dict, upcoming: list, now_unix: float):
    """Update ``seen`` in place. Returns (anything changed, [(launch, entry, shift)])."""
    changed = False
    moved = []
    present = set()
    for launch in upcoming:
        if not isinstance(launch, dict) or not launch.get("id"):
            continue
        launch_id = str(launch["id"])
        if launch_id.startswith("debug-sim-"):
            continue
        net = base._launch_net(launch, None, {})
        if net is None or not alerts.is_time_announced(launch, None):
            continue
        present.add(launch_id)
        status, status_id = base._status(launch, None)
        entry = seen.get(launch_id)
        if entry is None:
            seen[launch_id] = {"net": net.timestamp(), "announced_net": net.timestamp(), "status": status}
            continue
        if abs(entry["net"] - net.timestamp()) >= NET_CHANGE_SEC or entry.get("status") != status:
            changed = True
            entry["net"] = net.timestamp()
            entry["status"] = status
        announced = entry.get("announced_net", entry["net"])
        shift = entry["net"] - announced
        if abs(shift) < VISIBLE_MIN_SHIFT_SEC:
            continue
        if base._is_hold(status) or base._is_scrub(status) or base._has_flown(status, status_id):
            continue
        # Near enough to matter: the old time or the new one is inside the horizon.
        if min(announced, entry["net"]) - now_unix > VISIBLE_HORIZON_SEC or entry["net"] < now_unix:
            continue
        moved.append((launch, entry, shift))
    for launch_id in [key for key in seen if key not in present]:
        # Flown, or dropped from the schedule: the phone's list is out of date too.
        seen.pop(launch_id)
        changed = True
    return changed, moved


# --- payloads --------------------------------------------------------------------


def silent_payload() -> dict:
    return {"aps": {"content-available": 1}, "event": "launches_changed"}


def change_payload(launch: dict, net_unix: float, shift: float, tz: Optional[str]) -> dict:
    launch_id = str(launch.get("id"))
    mission = str(launch.get("mission") or launch.get("name") or "Launch")
    mission = mission.split("|")[-1].strip() or "Launch"
    direction = "delayed" if shift > 0 else "moved up"
    local = _local_time(net_unix, tz)
    body = f"New liftoff time: {local}." if local else "Open Launch Buddy for the new liftoff time."
    return {
        "aps": {
            # No sound: the app files this with its scrub and hold alerts, which are silent.
            "alert": {"title": f"{mission} {direction} {_span(abs(shift))}", "body": body},
            "thread-id": launch_id,
            "interruption-level": "active",
            "content-available": 1,
        },
        "launch_id": launch_id,
        "event": "change",
        "net": datetime.fromtimestamp(net_unix, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "deeplink": f"launchbuddy://launch/{launch_id}",
    }


def _span(seconds: float) -> str:
    minutes = max(1, int(round(seconds / 60)))
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    parts = []
    if days:
        parts.append(f"{days} d")
    if hours:
        parts.append(f"{hours} h")
    if minutes and not days:
        parts.append(f"{minutes} min")
    return " ".join(parts)


def _local_time(net_unix: float, tz: Optional[str]) -> Optional[str]:
    """"Thu 1:01 AM CST" in the device's zone, or None when the zone is unknown."""
    if not tz:
        return None
    try:
        from zoneinfo import ZoneInfo

        local = datetime.fromtimestamp(net_unix, tz=ZoneInfo(tz))
    except Exception:
        return None
    hour = local.hour % 12 or 12
    return f"{local:%a} {hour}:{local:%M} {local:%p} {local:%Z}"


# --- sending ---------------------------------------------------------------------


def _devices(now_unix: float) -> dict:
    with alerts._lock:
        devices = {key: dict(value) for key, value in alerts._load().items() if isinstance(value, dict)}
    alerts._prune(devices, now_unix)
    return devices


def _drop_dead(results: list, devices: dict) -> int:
    delivered = 0
    for token, outcome in results:
        if outcome.get("sent"):
            delivered += 1
        elif outcome.get("unregistered"):
            devices.pop(token, None)
            alerts.delete_device(token)
    return delivered


def _send_silent(tokens: list, devices: dict, now_unix: float, sender: Optional[Callable]) -> int:
    results = alerts._send_all(
        tokens, silent_payload(), "launches_changed", now_unix + SILENT_EXPIRES_SEC, sender,
        push_type="background", priority=5,
    )
    delivered = _drop_dead(results, devices)
    print(f"Launch list change: silent push, {delivered} of {len(tokens)} sent")
    return delivered


def _send_visible(launch: dict, net_unix: float, shift: float, devices: dict, now_unix: float, sender: Optional[Callable]):
    """One payload per time zone. Returns (delivered, asked)."""
    by_zone: dict = {}
    for token, device in devices.items():
        if device.get("changes"):
            by_zone.setdefault(device.get("tz"), []).append(token)
    delivered = asked = 0
    for zone, tokens in by_zone.items():
        payload = change_payload(launch, net_unix, shift, zone)
        results = alerts._send_all(
            tokens, payload, f"change_{launch.get('id')}", now_unix + VISIBLE_EXPIRES_SEC, sender
        )
        asked += len(tokens)
        delivered += _drop_dead(results, devices)
    return delivered, asked


# --- store -----------------------------------------------------------------------


def _load_seen() -> dict:
    client = alerts._redis_client()
    if client:
        try:
            raw = client.get(SEEN_KEY)
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    _memory.clear()
                    _memory.update(data)
        except Exception as exc:
            print(f"Launch change read error: {exc}")
    return _memory


def _save_seen(seen: dict) -> None:
    client = alerts._redis_client()
    if client:
        try:
            client.set(SEEN_KEY, json.dumps(seen))
        except Exception as exc:
            print(f"Launch change write error: {exc}")


def reset_for_tests() -> None:
    with _lock:
        _memory.clear()
        _state.update(silent_at=0.0, silent_pending=False)
