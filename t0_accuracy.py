"""How right were the launch times this server told phones.

For each launch inside the next few days this keeps a small record:

* ``ours``: every NET this server's launch list showed, and when it first showed it.
  The list is Launch Library's data.
* ``second``: every T-0 a second, independent schedule showed for the same launch, and
  when. The second schedule is RocketLaunch.Live's free "next 5 launches" feed.
* ``pushes``: every countdown alert sent, when, and the NET it was sent against.
* ``liftoff``: the NET on the finished launch, which Launch Library sets to the
  recorded liftoff time.

``GET /accuracy/t0`` turns those into numbers: how far each alert's T-0 was from the
real liftoff, what the second schedule said at that moment, and which of the two
schedules showed each change first.

Nothing here feeds the app or the alerts. A failure in this module must never stop a
push, so every public entry point swallows its own errors.

The second feed's shape could not be read from where this was written, so it is parsed
defensively and the report says what the last fetch returned.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from fastapi import FastAPI

import live_activity_push as base

SECOND_SOURCE = "rocketlaunch.live"
SECOND_URL = os.getenv("T0_SECOND_SOURCE_URL", "https://fdo.rocketlaunch.live/json/launches/next/5")
# 0 turns the second feed off; our own NETs, pushes and liftoff are still recorded.
SECOND_INTERVAL_SEC = int(os.getenv("T0_SECOND_SOURCE_INTERVAL_SEC", "180"))
SECOND_PROVIDER = "spacex"
# A launch is followed from this long before its NET.
WATCH_LEAD_SEC = 7 * 86400
# Two times this close are the same T-0.
SAME_T0_SEC = 60
# A launch in the second feed is paired with ours when their times are this close.
MATCH_WINDOW_SEC = 6 * 3600
# An alert whose T-0 was this far from liftoff was for an attempt that did not fly.
ATTEMPT_WINDOW_SEC = 30 * 60
RECORD_TTL_SEC = 60 * 86400
MAX_HISTORY = 200
MAX_RECORDS = 400
KEY_PREFIX = "t0_accuracy_v1:"
INDEX_KEY = "t0_accuracy_index_v1"
LEADS = {"t24h": 24 * 3600, "t1h": 3600, "t5m": 5 * 60}
FINISHED_STATUS_IDS = (3, 4, 7)
# "Launch in Flight": it has lifted off, and the result is not in yet.
IN_FLIGHT_STATUS_ID = 6
STATE_KEY = "t0_accuracy_second_state_v1"

_lock = threading.RLock()
_memory: dict = {}
_second_state = {"at": 0.0, "ok": None, "detail": "not fetched yet", "launches": 0}


def install(fastapi_app: FastAPI) -> None:
    @fastapi_app.get("/accuracy/t0", tags=["Alerts"])
    def t0_accuracy_report(days: int = 30):
        """Alert times against real liftoff, and our schedule against a second one."""
        return report(days=days)


def start_worker() -> None:
    def run():
        time.sleep(9)
        app_module = base._app()
        if app_module is None or not getattr(app_module, "_background_enabled", False):
            return
        while getattr(app_module, "_background_enabled", False):
            try:
                if app_module.is_background_leader():
                    tick()
            except Exception as exc:
                print(f"T-0 accuracy tick error: {exc}")
            time.sleep(30)

    threading.Thread(target=run, daemon=True, name="t0-accuracy").start()


# --- recording -------------------------------------------------------------------


def tick(
    now: Optional[float] = None,
    payload: Optional[dict] = None,
    fetch_second: Optional[Callable] = None,
) -> dict:
    """One pass: note our NETs and finished launches, and read the second feed when due."""
    moment = time.time() if now is None else now
    data = payload if payload is not None else _default_payload()
    noted = observe_ours(data, moment)
    second = 0
    if SECOND_INTERVAL_SEC > 0 and moment - _second_state["at"] >= SECOND_INTERVAL_SEC:
        _second_state["at"] = moment
        rows = (fetch_second or fetch_second_source)()
        if rows is not None:
            second = observe_second(rows, data, moment)
    return {"ours": noted, "second": second}


def observe_ours(data: Optional[dict], now: float) -> int:
    """Record each upcoming NET that is new, and the liftoff of each finished launch."""
    if not isinstance(data, dict):
        return 0
    changed = 0
    with _lock:
        for launch in data.get("upcoming") or []:
            if not isinstance(launch, dict) or not launch.get("id"):
                continue
            net = base._parse_net(launch.get("net"))
            if net is None or _is_placeholder(launch):
                continue
            launch_id = str(launch["id"])
            if launch_id.startswith("debug-sim-"):
                continue
            record = _get(launch_id)
            if record is None:
                if not -3600 <= net.timestamp() - now <= WATCH_LEAD_SEC:
                    continue
                record = _new_record(launch)
            if _append_time(record["ours"], "net", net.timestamp(), now, status=launch.get("status")):
                _describe(record, launch)
                _put(launch_id, record)
                changed += 1
            if launch.get("status_id") == IN_FLIGHT_STATUS_ID and _note_liftoff(record, launch, net.timestamp(), now):
                _put(launch_id, record)
                changed += 1
        for launch in (data.get("previous") or [])[:30]:
            if not isinstance(launch, dict) or not launch.get("id"):
                continue
            if launch.get("status_id") not in FINISHED_STATUS_IDS:
                continue
            net = base._parse_net(launch.get("net"))
            record = _get(str(launch["id"]))
            if net is None or record is None:
                continue
            if _note_liftoff(record, launch, net.timestamp(), now):
                _put(str(launch["id"]), record)
                changed += 1
    return changed


def _note_liftoff(record: dict, launch: dict, net_unix: float, now: float) -> bool:
    """Set the liftoff time and status on a record. False when both are already there."""
    liftoff = record.get("liftoff") or {}
    if abs((liftoff.get("net") or 0) - net_unix) < 1 and liftoff.get("status") == launch.get("status"):
        return False
    record["liftoff"] = {
        "net": net_unix,
        "status": launch.get("status"),
        "seen_at": liftoff.get("seen_at") or now,
    }
    return True


def observe_second(rows: list, data: Optional[dict], now: float) -> int:
    """Pair the second feed's launches with ours and record each T-0 that is new."""
    theirs = [parsed for parsed in (_parse_second_row(row) for row in rows or []) if parsed]
    if not theirs:
        return 0
    changed = 0
    with _lock:
        records = _open_records(data)
        by_their_id = {
            str(record["second_id"]): record for record in records.values() if record.get("second_id")
        }
        for their in theirs:
            record = by_their_id.get(their["id"])
            if record is None:
                record = _match(their, [r for r in records.values() if not r.get("second_id")])
                if record is None:
                    continue
                record["second_id"] = their["id"]
                record["second_name"] = their["name"]
                by_their_id[their["id"]] = record
            if _append_time(record["second"], "t0", their["t0"], now, field=their["field"]):
                _put(record["launch_id"], record)
                changed += 1
    return changed


def record_push(event: str, launch: Optional[dict], due: Optional[dict], devices: int, delivered: int, now: Optional[float] = None) -> None:
    """Note one countdown alert. Called by the alert sender; never raises."""
    try:
        if not isinstance(launch, dict) or not launch.get("id") or not isinstance(due, dict):
            return
        moment = time.time() if now is None else now
        launch_id = str(launch["id"])
        with _lock:
            record = _get(launch_id) or _new_record(launch)
            second = record["second"][-1] if record["second"] else None
            record["pushes"].append({
                "event": event,
                "sent_at": moment,
                "net_used": due.get("net_unix"),
                "devices": devices,
                "delivered": delivered,
                "second_t0_at_send": second.get("t0") if second else None,
            })
            del record["pushes"][:-MAX_HISTORY]
            _put(launch_id, record)
    except Exception as exc:
        print(f"T-0 accuracy push note failed: {exc}")


def fetch_second_source() -> Optional[list]:
    """The second feed's launches, or None when it could not be read."""
    try:
        import requests

        response = requests.get(SECOND_URL, timeout=10, headers={"Accept": "application/json"})
        if response.status_code != 200:
            _note_second(False, f"HTTP {response.status_code}", 0)
            return None
        body = response.json()
        rows = body.get("result") if isinstance(body, dict) else body
        if not isinstance(rows, list):
            _note_second(False, "no launch list in the answer", 0)
            return None
        usable = sum(1 for row in rows if _parse_second_row(row))
        _note_second(True, f"{len(rows)} launches, {usable} {SECOND_PROVIDER} with a time", usable)
        return rows
    except Exception as exc:
        _note_second(False, f"{type(exc).__name__}: {exc}"[:200], 0)
        return None


# --- report ----------------------------------------------------------------------


def report(days: int = 30, now: Optional[float] = None) -> dict:
    moment = time.time() if now is None else now
    horizon = moment - max(1, min(int(days), 60)) * 86400
    launches = []
    with _lock:
        records = [_get(launch_id) for launch_id in _index()]
    for record in records:
        if not record or (record.get("updated_at") or 0) < horizon:
            continue
        launches.append(_launch_report(record))
    launches.sort(key=lambda row: row.get("latest_net") or "", reverse=True)

    flown_errors = [
        abs(push["t0_error_seconds"])
        for row in launches for push in row["pushes"]
        if push.get("attempt_flew") and push.get("t0_error_seconds") is not None
    ]
    second_errors = [
        abs(push["second_t0_error_seconds"])
        for row in launches for push in row["pushes"]
        if push.get("attempt_flew") and push.get("second_t0_error_seconds") is not None
    ]
    lags = [
        change["we_were_later_by_seconds"]
        for row in launches for change in row["changes"]
        if change.get("we_were_later_by_seconds") is not None
    ]
    second_state = _second_state_for_report()
    return {
        "generated_at": _iso(moment),
        "days": days,
        "second_source": {
            "name": SECOND_SOURCE,
            "enabled": SECOND_INTERVAL_SEC > 0,
            "poll_seconds": SECOND_INTERVAL_SEC,
            "last_fetch_at": _iso(second_state["at"]) if second_state["at"] else None,
            "last_fetch_ok": second_state["ok"],
            "last_fetch_detail": second_state["detail"],
        },
        "summary": {
            "launches": len(launches),
            "launches_flown": sum(1 for row in launches if row.get("liftoff")),
            "launches_paired_with_second_source": sum(1 for row in launches if row.get("second_source_id")),
            "alerts": sum(len(row["pushes"]) for row in launches),
            "alerts_for_an_attempt_that_flew": len(flown_errors),
            "alerts_for_an_attempt_that_did_not_fly": sum(
                1 for row in launches for push in row["pushes"] if push.get("attempt_flew") is False
            ),
            "median_alert_t0_error_seconds": _median(flown_errors),
            "worst_alert_t0_error_seconds": max(flown_errors) if flown_errors else None,
            "median_second_source_t0_error_seconds": _median(second_errors),
            "time_changes_compared": len(lags),
            "median_seconds_we_were_later": _median(lags),
            "changes_second_source_showed_first": sum(1 for lag in lags if lag > 0),
        },
        "notes": [
            "t0_error_seconds: recorded liftoff minus the T-0 the alert was sent against. Positive means liftoff was later than we said.",
            "we_were_later_by_seconds: when our list first showed a time minus when the second schedule first showed it. Each side is only as fine as its polling.",
            "Liftoff is the NET on the launch in Launch Library once it is in flight or finished.",
        ],
        "launches": launches,
    }


def _launch_report(record: dict) -> dict:
    liftoff = record.get("liftoff") or {}
    liftoff_unix = liftoff.get("net")
    ours = record.get("ours") or []
    second = record.get("second") or []
    pushes = []
    for push in record.get("pushes") or []:
        net_used = push.get("net_used")
        lead = LEADS.get(push.get("event"))
        row = {
            "event": push.get("event"),
            "sent_at": _iso(push.get("sent_at")),
            "t0_used": _iso(net_used),
            "sent_late_seconds": _round(push["sent_at"] - (net_used - lead)) if net_used and lead and push.get("sent_at") else None,
            "devices": push.get("devices"),
            "delivered": push.get("delivered"),
            "second_t0_at_send": _iso(push.get("second_t0_at_send")),
            "second_differs_by_seconds": _round(push["second_t0_at_send"] - net_used) if net_used and push.get("second_t0_at_send") else None,
        }
        if liftoff_unix and net_used:
            error = liftoff_unix - net_used
            row["t0_error_seconds"] = _round(error)
            row["attempt_flew"] = abs(error) <= ATTEMPT_WINDOW_SEC
            if push.get("second_t0_at_send"):
                row["second_t0_error_seconds"] = _round(liftoff_unix - push["second_t0_at_send"])
        pushes.append(row)

    changes = []
    for entry in ours:
        match = next((s for s in second if abs(s["t0"] - entry["net"]) <= SAME_T0_SEC), None)
        changes.append({
            "t0": _iso(entry["net"]),
            "we_showed_it_at": _iso(entry["seen_at"]),
            "second_showed_it_at": _iso(match["seen_at"]) if match else None,
            # The first value on each side is when watching began, not when it changed.
            "we_were_later_by_seconds": (
                _round(entry["seen_at"] - match["seen_at"])
                if match and entry is not ours[0] and match is not second[0] else None
            ),
        })
    return {
        "launch_id": record.get("launch_id"),
        "mission": record.get("mission"),
        "pad": record.get("pad"),
        "latest_net": _iso(ours[-1]["net"]) if ours else None,
        "liftoff": _iso(liftoff_unix),
        "liftoff_status": liftoff.get("status"),
        "second_source_id": record.get("second_id"),
        "second_source_name": record.get("second_name"),
        "our_times": [{"t0": _iso(e["net"]), "seen_at": _iso(e["seen_at"]), "status": e.get("status")} for e in ours],
        "second_times": [{"t0": _iso(e["t0"]), "seen_at": _iso(e["seen_at"]), "field": e.get("field")} for e in second],
        "changes": changes,
        "pushes": pushes,
    }


# --- second feed -----------------------------------------------------------------


def _parse_second_row(row) -> Optional[dict]:
    """One launch from the second feed: id, name, T-0 (unix) and where it is from."""
    if not isinstance(row, dict) or row.get("id") is None:
        return None
    provider = row.get("provider")
    provider_name = provider.get("name") if isinstance(provider, dict) else provider
    if SECOND_PROVIDER not in str(provider_name or "").lower():
        return None
    for field in ("t0", "win_open"):
        parsed = base._parse_net(row.get(field))
        if parsed is not None:
            pad = row.get("pad") if isinstance(row.get("pad"), dict) else {}
            location = pad.get("location") if isinstance(pad.get("location"), dict) else {}
            return {
                "id": str(row["id"]),
                "name": str(row.get("name") or ""),
                "t0": parsed.timestamp(),
                "field": field,
                "place": " ".join(str(v) for v in (pad.get("name"), location.get("name")) if v),
            }
    return None


def _match(their: dict, candidates: list) -> Optional[dict]:
    """Our record for a launch in the second feed: closest in time, numbers agreeing."""
    best, best_gap = None, None
    their_numbers = _numbers(their["name"])
    for record in candidates:
        if not record.get("ours"):
            continue
        gap = abs(record["ours"][-1]["net"] - their["t0"])
        if gap > MATCH_WINDOW_SEC:
            continue
        ours_numbers = _numbers(record.get("mission") or "")
        # "Starlink 12-5" and "Starlink 17-8" an hour apart are different launches.
        if their_numbers and ours_numbers and not (their_numbers & ours_numbers):
            continue
        if best_gap is None or gap < best_gap:
            best, best_gap = record, gap
    return best


def _numbers(name: str) -> set:
    """Mission numbers in a name ("12-5", "33"), without the rocket's own ("9", "5")."""
    text = re.sub(r"falcon\s*(9|heavy)|block\s*\d+", " ", str(name).lower())
    # "LF-04" and "LF-4" are the same flight.
    return {re.sub(r"\b0+(?=\d)", "", found) for found in re.findall(r"\d+(?:-\d+)?", text)}


def _note_second(ok: bool, detail: str, launches: int) -> None:
    changed = _second_state["ok"] != ok
    _second_state.update(ok=ok, detail=detail, launches=launches)
    if changed:
        print(f"T-0 accuracy second source: {detail}")
    # Only the leader process fetches; the report is answered by any of them.
    client = _redis()
    if client:
        try:
            client.setex(STATE_KEY, RECORD_TTL_SEC, json.dumps(_second_state))
        except Exception as exc:
            print(f"T-0 accuracy state write error: {exc}")


def _second_state_for_report() -> dict:
    client = _redis()
    if client:
        try:
            raw = client.get(STATE_KEY)
            stored = json.loads(raw) if raw else None
            if isinstance(stored, dict) and (stored.get("at") or 0) >= _second_state["at"]:
                return stored
        except Exception as exc:
            print(f"T-0 accuracy state read error: {exc}")
    return _second_state


# --- store -----------------------------------------------------------------------


def _new_record(launch: dict) -> dict:
    record = {"launch_id": str(launch["id"]), "ours": [], "second": [], "pushes": [], "liftoff": None}
    _describe(record, launch)
    return record


def _describe(record: dict, launch: dict) -> None:
    record["mission"] = launch.get("mission") or launch.get("name") or record.get("mission")
    record["pad"] = launch.get("pad") or record.get("pad")


def _append_time(history: list, key: str, value: float, now: float, **extra) -> bool:
    """Add a time to a history when it differs from the last one there."""
    if history and abs(history[-1][key] - value) < 1:
        return False
    entry = {key: value, "seen_at": now}
    entry.update({name: item for name, item in extra.items() if item is not None})
    history.append(entry)
    del history[:-MAX_HISTORY]
    return True


def _is_placeholder(launch: dict) -> bool:
    """A NET dated only to a day, month or longer carries a made-up time."""
    precision = launch.get("net_precision")
    if isinstance(precision, dict):
        precision = precision.get("name")
    if not isinstance(precision, str) or not precision.strip():
        return False
    return precision.strip().lower() not in ("second", "minute", "hour")


def _open_records(data: Optional[dict]) -> dict:
    """Records for the launches still upcoming, keyed by our launch id."""
    records = {}
    for launch in (data.get("upcoming") or []) if isinstance(data, dict) else []:
        if isinstance(launch, dict) and launch.get("id"):
            record = _get(str(launch["id"]))
            if record is not None:
                records[record["launch_id"]] = record
    return records


def _redis():
    app_module = base._app()
    return getattr(app_module, "r", None) if app_module is not None else None


def _get(launch_id: str) -> Optional[dict]:
    client = _redis()
    if client:
        try:
            raw = client.get(f"{KEY_PREFIX}{launch_id}")
            if raw:
                record = json.loads(raw)
                if isinstance(record, dict):
                    return record
            return None
        except Exception as exc:
            print(f"T-0 accuracy read error: {exc}")
    return _memory.get(launch_id)


def _put(launch_id: str, record: dict) -> None:
    record["updated_at"] = time.time()
    client = _redis()
    if client:
        try:
            client.setex(f"{KEY_PREFIX}{launch_id}", RECORD_TTL_SEC, json.dumps(record))
            client.zadd(INDEX_KEY, {launch_id: record["updated_at"]})
            client.zremrangebyrank(INDEX_KEY, 0, -MAX_RECORDS - 1)
            return
        except Exception as exc:
            print(f"T-0 accuracy write error: {exc}")
    _memory[launch_id] = record
    while len(_memory) > MAX_RECORDS:
        _memory.pop(next(iter(_memory)))


def _index() -> list:
    client = _redis()
    if client:
        try:
            return [
                item.decode() if isinstance(item, bytes) else str(item)
                for item in client.zrevrange(INDEX_KEY, 0, MAX_RECORDS - 1)
            ]
        except Exception as exc:
            print(f"T-0 accuracy index error: {exc}")
    return list(_memory)


def _default_payload() -> Optional[dict]:
    app_module = base._app()
    if app_module is None:
        return None
    try:
        return app_module._load_launch_payload(force=False)
    except Exception:
        return None


def _iso(unix) -> Optional[str]:
    if not unix:
        return None
    return datetime.fromtimestamp(float(unix), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round(value) -> Optional[int]:
    return None if value is None else int(round(value))


def _median(values: list):
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def reset_for_tests() -> None:
    with _lock:
        _memory.clear()
        _second_state.update(at=0.0, ok=None, detail="not fetched yet", launches=0)
