"""Maritime hazard notices for rocket launches, kept in memory for azimuth fits.

NGA publishes the downrange areas each launch closes to shipping a few days
ahead. Those areas lie along the ground track, so they give the real launch
azimuth where Launch Library gives none. ``trajectory_model.hazard_azimuth``
does the fit; this module only fetches and holds the notices.

A request never waits on NGA. ``notices()`` returns what is in memory and,
when that is stale, starts one background refresh. NGA being down (it has
maintenance outages) leaves the last good copy in place.
"""
from __future__ import annotations

import logging
import threading
import time

import closure_areas

logger = logging.getLogger(__name__)

REFRESH_S = 3 * 3600
RETRY_S = 15 * 60
FETCH_TIMEOUT_S = 10
_KEYWORDS = ("ROCKET", "SPACE", "MISSILE")

_lock = threading.Lock()
_state = {"notices": [], "fetched_at": 0.0, "tried_at": 0.0, "running": False}


def notices_from_texts(texts):
    """Rocket and space notices with the areas parsed out of each."""
    found = []
    seen = set()
    for text in texts or []:
        if not isinstance(text, str) or text in seen:
            continue
        seen.add(text)
        upper = text.upper()
        if not any(word in upper for word in _KEYWORDS):
            continue
        rings = closure_areas.rings_from_notice(text)
        if rings:
            found.append({"text": text, "rings": rings})
    return found


def fetch(get=None, timeout=FETCH_TIMEOUT_S):
    response = closure_areas._get(closure_areas.NGA_BROADCAST_URL, get, timeout)
    return notices_from_texts(closure_areas._nga_texts(response.json()))


def refresh(get=None):
    """Fetch now. Keeps the previous notices when the fetch fails."""
    now = time.time()
    with _lock:
        _state["tried_at"] = now
    try:
        found = fetch(get=get)
    except Exception as exc:
        logger.warning(f"Hazard notice fetch failed: {exc}")
        return False
    with _lock:
        _state["notices"] = found
        _state["fetched_at"] = time.time()
    logger.info(f"Hazard notices refreshed: {len(found)} rocket/space notices")
    return True


def _refresh_in_background():
    try:
        refresh()
    finally:
        with _lock:
            _state["running"] = False


def notices(background=True):
    """Notices in memory. Starts a refresh when they are stale and allowed to."""
    now = time.time()
    with _lock:
        current = list(_state["notices"])
        stale = now - _state["fetched_at"] > REFRESH_S
        may_try = now - _state["tried_at"] > RETRY_S
        start = background and stale and may_try and not _state["running"]
        if start:
            _state["running"] = True
            _state["tried_at"] = now
    if start:
        threading.Thread(target=_refresh_in_background, name="hazard-notices", daemon=True).start()
    return current


def set_notices(found):
    """Replace the in-memory notices (tests, manual seeding)."""
    with _lock:
        _state["notices"] = list(found or [])
        _state["fetched_at"] = time.time()
