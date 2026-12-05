"""Launch trajectory model: launch azimuth, ascent, first orbit, booster leg.

Standard library only. No network, no app imports. The dashboard carries an
identical copy (``src/trajectory_model.py``) for launches the API has not
attached a track to, so keep the two files in step.

What is real and what is modelled
---------------------------------
* The launch azimuth comes, in order of trust, from published maritime hazard
  areas for this launch, from an inclination stated in the launch text, from
  the public shell / programme a payload belongs to, and last from the orbit
  family. ``source`` on the result says which.
* The ascent is a kinematic Falcon-class profile (staging near T+2:30, engine
  cutoff near T+8:40). It is a shape model, not a telemetry replay.
* The ground track is drawn in the Earth-fixed frame: a constant-heading leg
  from the pad to engine cutoff, then one revolution of the orbit that the
  cutoff state defines, with the Earth turning underneath it.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

EARTH_RADIUS_KM = 6371.0
GM_KM3_S2 = 3.986004418e5
OMEGA_EARTH_RAD_S = 2.0 * math.pi / 86164.1

MODEL_VERSION = "v16-azimuth"

# ── Vehicle timing ───────────────────────────────────────────────────────────
# Staging time, horizontal speed at staging (km/s, Earth-fixed) and second
# engine cutoff. Droneship flights stage faster than return-to-launch-site
# flights, which hold propellant back for the boostback burn.
_VEHICLES = {
    "falcon_asds": {"t_meco": 150.0, "v_meco": 2.10, "t_seco": 520.0, "apogee_km": 125.0},
    "falcon_rtls": {"t_meco": 145.0, "v_meco": 1.75, "t_seco": 520.0, "apogee_km": 135.0},
    "starship": {"t_meco": 160.0, "v_meco": 1.45, "t_seco": 530.0, "apogee_km": 100.0},
}
# Second-stage burn: fraction of ignition mass burned. Sets how the speed
# builds (slowly at first, fastest just before cutoff).
_STAGE2_BURN_FRACTION = 0.80
# Boostback keeps the booster moving downrange for a short while after staging.
_RTLS_OVERSHOOT_KM = 45.0

# Altitude against time for a Falcon 9 low-orbit ascent (seconds, km).
_ALTITUDE_PROFILE = (
    (0.0, 0.0), (30.0, 1.5), (60.0, 8.0), (90.0, 20.0), (120.0, 38.0),
    (150.0, 66.0), (200.0, 100.0), (250.0, 125.0), (300.0, 140.0),
    (400.0, 155.0), (520.0, 165.0),
)
_PROFILE_END_KM = _ALTITUDE_PROFILE[-1][1]
_PROFILE_END_S = _ALTITUDE_PROFILE[-1][0]


# ── Vector helpers (unit sphere, Earth-fixed unless noted) ───────────────────

def _vec(lat_deg, lon_deg):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))


def _latlon(v):
    x, y, z = v
    return (
        math.degrees(math.atan2(z, math.hypot(x, y))),
        (math.degrees(math.atan2(y, x)) + 180.0) % 360.0 - 180.0,
    )


def _add(a, b, sa=1.0, sb=1.0):
    return (sa * a[0] + sb * b[0], sa * a[1] + sb * b[1], sa * a[2] + sb * b[2])


def _norm(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rot_z(v, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def _heading_frame(lat_deg, lon_deg, azimuth_deg):
    """Pad position and the unit direction of travel for a compass heading."""
    pad = _vec(lat_deg, lon_deg)
    lon = math.radians(lon_deg)
    lat = math.radians(lat_deg)
    east = (-math.sin(lon), math.cos(lon), 0.0)
    north = (-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat))
    az = math.radians(azimuth_deg)
    return pad, _norm(_add(north, east, math.cos(az), math.sin(az)))


def distance_km(a, b):
    """Great-circle distance between two ``{'lat', 'lon'}`` points."""
    cosang = max(-1.0, min(1.0, _dot(_vec(a["lat"], a["lon"]), _vec(b["lat"], b["lon"]))))
    return math.acos(cosang) * EARTH_RADIUS_KM


def bearing_deg(a, b):
    lat1 = math.radians(a["lat"])
    lat2 = math.radians(b["lat"])
    dlon = math.radians(b["lon"] - a["lon"])
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


# ── Orbit families ───────────────────────────────────────────────────────────

_J2 = 1.08263e-3
_N_SUN_RAD_S = 2.0 * math.pi / (365.25636 * 24 * 3600)


def sso_inclination_deg(altitude_km):
    """Sun-synchronous inclination for a circular orbit (J2 nodal drift = 1 rev/year)."""
    a_km = EARTH_RADIUS_KM + altitude_km
    n = math.sqrt(GM_KM3_S2 / a_km ** 3)
    cos_i = -_N_SUN_RAD_S / (1.5 * _J2 * (EARTH_RADIUS_KM / a_km) ** 2 * n)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_i))))


def _is_geo(label):
    return (("geo" in label and "stationary" in label)
            or "geosynchronous" in label
            or label.strip() == "geo")


def _is_gto(label):
    return "gto" in label or "transfer" in label


def orbital_period_min(orbit_label):
    """Orbital period in minutes for an orbit label (Kepler's third law)."""
    label = (orbit_label or "").lower()
    if "suborbital" in label:
        return 20.0
    if _is_gto(label):
        alt_km = ((EARTH_RADIUS_KM + 185.0) + (EARTH_RADIUS_KM + 35786.0)) / 2.0 - EARTH_RADIUS_KM
    elif _is_geo(label):
        alt_km = 35786.0
    elif "meo" in label or "medium earth" in label:
        alt_km = 20200.0
    elif "sso" in label or "sun-synchronous" in label:
        alt_km = 550.0
    elif "polar" in label:
        alt_km = 600.0
    elif "iss" in label or "space station" in label:
        alt_km = 420.0
    else:
        alt_km = 400.0
    a_km = EARTH_RADIUS_KM + alt_km
    return 2.0 * math.pi * math.sqrt(a_km ** 3 / GM_KM3_S2) / 60.0


def orbit_radius(orbit_label):
    """Drawn orbit radius in Earth radii. High orbits are scaled to stay on screen."""
    label = (orbit_label or "").lower()
    if _is_gto(label):
        return 1.15
    if _is_geo(label):
        return min(2.0, (EARTH_RADIUS_KM + 35786.0) / EARTH_RADIUS_KM)
    if "meo" in label or "medium earth" in label:
        return 1.25
    if "sso" in label or "sun-synchronous" in label:
        return round((EARTH_RADIUS_KM + 550.0) / EARTH_RADIUS_KM, 4)
    if "polar" in label:
        return round((EARTH_RADIUS_KM + 600.0) / EARTH_RADIUS_KM, 4)
    if "iss" in label or "space station" in label:
        return round((EARTH_RADIUS_KM + 420.0) / EARTH_RADIUS_KM, 4)
    if "suborbital" in label:
        return round((EARTH_RADIUS_KM + 100.0) / EARTH_RADIUS_KM, 4)
    return round((EARTH_RADIUS_KM + 400.0) / EARTH_RADIUS_KM, 4)


def normalize_orbit(orbit_label, site):
    """Orbit family for a Launch Library orbit name."""
    label = (orbit_label or "").lower()
    if _is_gto(label):
        return "GTO"
    if _is_geo(label):
        return "GEO"
    if "suborbital" in label:
        return "Suborbital"
    if "meo" in label or "medium earth" in label:
        return "MEO"
    if "sso" in label or "sun-synchronous" in label:
        return "SSO"
    if "polar" in label:
        return "Polar"
    if "iss" in label or "space station" in label:
        return "ISS"
    # Vandenberg with no better label is a high-inclination flight.
    return "SSO" if is_vandenberg(site) else "LEO"


def family_inclination_deg(family, site_lat):
    """Inclination for an orbit family when nothing is known about the mission."""
    if family == "SSO":
        return sso_inclination_deg(550.0)
    if family == "Polar":
        return sso_inclination_deg(600.0)
    if family == "MEO":
        return 55.0
    if family == "ISS":
        return 51.6
    if family == "GEO":
        # The pad cannot reach 0 degrees; the azimuth solver flies due east.
        return 0.0
    if family == "GTO":
        return max(18.0, min(35.0, abs(site_lat) - 0.5))
    if family == "Suborbital":
        return max(10.0, min(45.0, abs(site_lat)))
    return max(28.0, min(60.0, abs(site_lat) + 0.5))


# ── Which orbit a launch is going to ─────────────────────────────────────────

# Public Starlink shells by launch group. Groups not listed (13 has flown to
# two different shells; Starship groups are new) fall through to the family.
STARLINK_GROUP_INCLINATION_DEG = {
    2: 70.0, 3: 97.6, 4: 53.2, 5: 43.0, 6: 43.0, 7: 53.05, 8: 53.0, 9: 53.0,
    10: 53.16, 11: 53.0, 12: 43.0, 15: 70.0, 17: 97.6,
}
_STARLINK_GROUP_RE = re.compile(r"starlink\s+group\s+(\d+)\s*-", re.IGNORECASE)
_ISS_RE = re.compile(
    r"\b(?:iss|crs-\d+|crew-\d+|ax-\d+)\b|international space station|\bspace station\b"
    r"|\bcargo dragon\b|\bcygnus\b|\baxiom\b",
    re.IGNORECASE,
)
_STATED_INCL_RE = re.compile(
    r"(?:inclination(?:\s+of)?|inclined\s+to)\s*(\d{1,3}(?:\.\d+)?)\s*(?:°|deg(?:ree)?s?)"
    r"|(\d{1,3}(?:\.\d+)?)\s*(?:°|deg(?:ree)?s?)\s+inclination",
    re.IGNORECASE,
)
# Constellations with one published inclination.
_PROGRAMMES = (
    (re.compile(r"\boneweb\b", re.IGNORECASE), 87.9),
    (re.compile(r"\biridium\b", re.IGNORECASE), 86.4),
    (re.compile(r"\bkuiper\b|\bamazon leo\b", re.IGNORECASE), 51.9),
    (re.compile(r"\bglobalstar\b", re.IGNORECASE), 52.0),
    (re.compile(r"\bbandwagon\b", re.IGNORECASE), 45.0),
)
# Classified or unpublished orbits. These are what the recent flights of each
# series from Vandenberg went to, not a figure published for this launch.
_VANDENBERG_PRIORS = (
    (re.compile(r"\bnrol-\d+", re.IGNORECASE), 70.0),
    (re.compile(r"\bussf-\d{3}\b", re.IGNORECASE), 80.0),
    (re.compile(r"\btranche\s+\d+\b.*\b(?:transport|tracking)\s+layer", re.IGNORECASE), 81.0),
)
_NAMED_ORBIT_RE = re.compile(
    r"sun-synchronous|\bsso\b|transfer|\bgto\b|\bgeo\b|geostationary|geosynchronous"
    r"|\bmeo\b|medium earth|molniya|\bheo\b|suborbital|lunar|helio",
    re.IGNORECASE,
)


def is_vandenberg(site):
    name = (site or {}).get("name") or ""
    if "vandenberg" in name.lower():
        return True
    try:
        return 34.3 <= float(site["lat"]) <= 35.0 and -121.0 <= float(site["lon"]) <= -120.3
    except (KeyError, TypeError, ValueError):
        return False


def is_florida(site):
    try:
        return 28.2 <= float(site["lat"]) <= 28.9 and -81.0 <= float(site["lon"]) <= -80.3
    except (KeyError, TypeError, ValueError):
        return False


def stated_inclination_deg(text):
    """Inclination only when the launch text states one."""
    match = _STATED_INCL_RE.search(text or "")
    if not match:
        return None
    try:
        value = float(match.group(1) or match.group(2))
    except (TypeError, ValueError):
        return None
    return value if 0.0 <= value <= 180.0 else None


def southbound_default(site, inclination_deg, starlink_shell=False):
    """Whether the launch heads south of east from this pad.

    Vandenberg has no safe corridor to the north or east, so everything from
    there flies south. Florida flies north-east for mid inclinations, south
    for polar orbits, and south-east for the 43 degree Starlink shells.
    """
    if is_vandenberg(site):
        return True
    if is_florida(site):
        if inclination_deg >= 62.0:
            return True
        if starlink_shell and inclination_deg < 48.0:
            return True
    return False


def mission_inclination(name_text, full_text, site, orbit_label=""):
    """Inclination known for this mission, or None to use the orbit family.

    Returns ``(inclination_deg, source, starlink_shell)``. ``name_text`` is the
    mission name; ``full_text`` may add the description.
    """
    stated = stated_inclination_deg(full_text)
    if stated is not None:
        return stated, "stated", False
    name = name_text or ""
    match = _STARLINK_GROUP_RE.search(name)
    if match:
        incl = STARLINK_GROUP_INCLINATION_DEG.get(int(match.group(1)))
        if incl is not None:
            return incl, "programme", True
    if _ISS_RE.search(full_text or name):
        return 51.6, "station", False
    if _NAMED_ORBIT_RE.search(orbit_label or ""):
        return None
    for pattern, incl in _PROGRAMMES:
        if pattern.search(name):
            return incl, "programme", False
    if is_vandenberg(site):
        for pattern, incl in _VANDENBERG_PRIORS:
            if pattern.search(name):
                return incl, "programme_prior", False
    return None


# ── Published hazard areas ───────────────────────────────────────────────────

_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_WINDOW_RE = re.compile(
    r"\b(\d{2})(\d{2})(\d{2})Z(?:\s+([A-Z]{3}))?\s+TO\s+(\d{2})(\d{2})(\d{2})Z(?:\s+([A-Z]{3}))?",
    re.IGNORECASE,
)
HAZARD_PAD_RADIUS_KM = 120.0
HAZARD_MIN_AREA_KM = 15.0
HAZARD_MAX_AREA_KM = 2500.0
HAZARD_MIN_REACH_KM = 150.0
HAZARD_MAX_RMS_KM = 40.0
_HAZARD_WINDOW_SLACK = timedelta(hours=1)


def _month_number(token):
    token = (token or "").upper()
    return _MONTHS.index(token) + 1 if token in _MONTHS else None


def _nearest_year(month, day, hour, minute, ref):
    best = None
    for year in (ref.year - 1, ref.year, ref.year + 1):
        try:
            moment = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        except ValueError:
            continue
        if best is None or abs(moment - ref) < abs(best - ref):
            best = moment
    return best


def hazard_windows(text, ref):
    """UTC ``(start, end)`` pairs from a broadcast warning.

    Notices give day, hour and minute, and name the month once per run of
    windows (``051900Z TO 052346Z DEC, ALTERNATE 061900Z TO 062346Z``). The
    year is not printed; ``ref`` (the launch time) supplies it.
    """
    matches = list(_WINDOW_RE.finditer(text or ""))
    months = []
    for match in matches:
        months.append((_month_number(match.group(4)), _month_number(match.group(8))))
    windows = []
    for index, match in enumerate(matches):
        start_month, end_month = months[index]
        if end_month is None:
            # The month follows a later window in the same list, or came before.
            later = [m[1] or m[0] for m in months[index + 1:] if (m[1] or m[0])]
            earlier = [m[1] or m[0] for m in months[:index] if (m[1] or m[0])]
            end_month = (later or earlier or [ref.month])[0]
        if start_month is None:
            start_month = end_month
        start = _nearest_year(start_month, int(match.group(1)), int(match.group(2)), int(match.group(3)), ref)
        end = _nearest_year(end_month, int(match.group(5)), int(match.group(6)), int(match.group(7)), ref)
        if start is None or end is None:
            continue
        if end < start:
            # Window runs over a month end and only the last month is named.
            prev_month = 12 if end_month == 1 else end_month - 1
            start = _nearest_year(prev_month, int(match.group(1)), int(match.group(2)), int(match.group(3)), ref)
            if start is None or end < start:
                continue
        windows.append((start, end))
    return windows


def _ring_centroid(ring):
    total = (0.0, 0.0, 0.0)
    for point in ring:
        total = _add(total, _vec(float(point["lat"]), float(point["lon"])))
    lat, lon = _latlon(_norm(total))
    return {"lat": lat, "lon": lon}


def hazard_azimuth(site, notices, net):
    """Launch azimuth from the hazard areas published for this launch.

    ``notices`` is a list of ``{'text': str, 'rings': [[{'lat', 'lon'}, ...]]}``.
    A notice belongs to the launch when it is a rocket or space operation, one
    of its windows covers the launch time, and one of its areas touches the
    pad. The downrange areas of those notices lie along the ground track, so
    the heading that passes closest to their centres is the launch azimuth.

    Returns ``{'azimuth_deg', 'rms_km', 'areas'}`` or None.
    """
    if not site or not notices or not isinstance(net, datetime):
        return None
    if net.tzinfo is None:
        net = net.replace(tzinfo=timezone.utc)
    centres = []
    for notice in notices:
        text = (notice.get("text") or "").upper()
        rings = notice.get("rings") or []
        if not rings or not ("ROCKET" in text or "SPACE" in text or "MISSILE" in text):
            continue
        windows = hazard_windows(text, net)
        if not any(start - _HAZARD_WINDOW_SLACK <= net <= end + _HAZARD_WINDOW_SLACK
                   for start, end in windows):
            continue
        try:
            at_pad = any(
                distance_km(site, point) <= HAZARD_PAD_RADIUS_KM
                for ring in rings for point in ring
            )
        except (KeyError, TypeError, ValueError):
            continue
        if not at_pad:
            continue
        for ring in rings:
            if len(ring) < 3:
                continue
            centre = _ring_centroid(ring)
            reach = distance_km(site, centre)
            if HAZARD_MIN_AREA_KM <= reach <= HAZARD_MAX_AREA_KM:
                centres.append((reach, bearing_deg(site, centre)))
    if not centres or max(reach for reach, _ in centres) < HAZARD_MIN_REACH_KM:
        return None

    def cost(azimuth):
        total = 0.0
        for reach, bearing in centres:
            delta = math.radians(bearing - azimuth)
            if math.cos(delta) <= 0.0:
                return None
            cross = math.asin(math.sin(reach / EARTH_RADIUS_KM) * math.sin(delta)) * EARTH_RADIUS_KM
            total += cross * cross
        return total

    best_az = None
    best_cost = None
    far_bearing = max(centres)[1]
    steps = [far_bearing + offset * 0.05 for offset in range(-600, 601)]
    for azimuth in steps:
        value = cost(azimuth)
        if value is not None and (best_cost is None or value < best_cost):
            best_az, best_cost = azimuth, value
    if best_az is None:
        return None
    rms = math.sqrt(best_cost / len(centres))
    if rms > HAZARD_MAX_RMS_KM:
        return None
    return {"azimuth_deg": best_az % 360.0, "rms_km": rms, "areas": len(centres)}


# ── Ascent kinematics ────────────────────────────────────────────────────────

def _stage2_km(v_meco, v_end, burn_s, frac):
    """Ground distance covered a fraction ``frac`` of the way through stage two."""
    k = _STAGE2_BURN_FRACTION
    exhaust = (v_end - v_meco) / math.log(1.0 / (1.0 - k))
    frac = max(0.0, min(1.0, frac))
    growth = frac + ((1.0 - k * frac) / k) * math.log(1.0 - k * frac)
    return burn_s * (v_meco * frac + exhaust * growth)


def _downrange_km(t, vehicle, v_end):
    """Ground distance from the pad at ``t`` seconds after liftoff."""
    t_meco = vehicle["t_meco"]
    v_meco = min(vehicle["v_meco"], v_end)
    if t <= t_meco:
        # Nearly vertical at first: horizontal speed grows with time cubed.
        return v_meco * t ** 4 / (4.0 * t_meco ** 3)
    burn = vehicle["t_seco"] - t_meco
    return v_meco * t_meco / 4.0 + _stage2_km(v_meco, v_end, burn, (t - t_meco) / burn)


def _time_at_downrange(km, vehicle, v_end):
    lo, hi = 0.0, vehicle["t_seco"]
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _downrange_km(mid, vehicle, v_end) < km:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _profile_km(t_scaled):
    if t_scaled <= 0.0:
        return 0.0
    for (t0, h0), (t1, h1) in zip(_ALTITUDE_PROFILE, _ALTITUDE_PROFILE[1:]):
        if t_scaled <= t1:
            return h0 + (h1 - h0) * (t_scaled - t0) / (t1 - t0)
    return _PROFILE_END_KM


def _altitude_km(t, vehicle, target_km):
    """Altitude at ``t``, ending at the drawn orbit height at engine cutoff."""
    t_seco = vehicle["t_seco"]
    base = _profile_km(t * _PROFILE_END_S / t_seco)
    if target_km <= _PROFILE_END_KM:
        return base * target_km / _PROFILE_END_KM
    t_meco = vehicle["t_meco"]
    x = max(0.0, min(1.0, (t - t_meco) / (t_seco - t_meco)))
    return base + (target_km - _PROFILE_END_KM) * (x * x * (3.0 - 2.0 * x))


def _insertion_state(site, azimuth_deg, arc_rad, orbit_radius_km):
    """Position, Earth-fixed heading and inertial velocity direction at cutoff."""
    pad, heading = _heading_frame(site["lat"], site["lon"], azimuth_deg)
    pos = _norm(_add(pad, heading, math.cos(arc_rad), math.sin(arc_rad)))
    along = _norm(_add(pad, heading, -math.sin(arc_rad), math.cos(arc_rad)))
    v_circ = math.sqrt(GM_KM3_S2 / orbit_radius_km)
    spin = (-pos[1] * OMEGA_EARTH_RAD_S * orbit_radius_km,
            pos[0] * OMEGA_EARTH_RAD_S * orbit_radius_km, 0.0)
    # Earth-fixed speed along the heading that gives circular inertial speed.
    b = _dot(along, spin)
    c = _dot(spin, spin) - v_circ * v_circ
    v_rel = -b + math.sqrt(max(0.0, b * b - c))
    inertial = _add(along, spin, v_rel, 1.0)
    return pos, _norm(inertial), v_rel


def _solve_arc(site, azimuth_deg, vehicle, orbit_radius_km, speed_scale):
    """Ground arc to cutoff and the Earth-fixed speed there (self-consistent)."""
    v_rel = math.sqrt(GM_KM3_S2 / orbit_radius_km) - 0.35
    arc = 0.0
    for _ in range(3):
        arc = _downrange_km(vehicle["t_seco"], vehicle, v_rel * speed_scale) / EARTH_RADIUS_KM
        _pos, _dir, v_rel = _insertion_state(site, azimuth_deg, arc, orbit_radius_km)
    return arc, v_rel


def inclination_for_azimuth(site, azimuth_deg, vehicle_key="falcon_asds", orbit_alt_km=400.0):
    """Inclination of the orbit reached by flying this heading from the pad."""
    vehicle = _VEHICLES[vehicle_key]
    radius = EARTH_RADIUS_KM + min(max(orbit_alt_km, 150.0), 2000.0)
    arc, _v = _solve_arc(site, azimuth_deg, vehicle, radius, 1.0)
    pos, inertial, _v = _insertion_state(site, azimuth_deg, arc, radius)
    normal = _norm(_cross(pos, inertial))
    return math.degrees(math.acos(max(-1.0, min(1.0, normal[2]))))


def azimuth_for_inclination(site, inclination_deg, southbound, vehicle_key="falcon_asds",
                            orbit_alt_km=400.0):
    """Earth-fixed launch heading that reaches the inclination.

    Northbound headings run from west through north to east, southbound from
    east through south to west; inclination changes steadily across each. An
    inclination the pad cannot reach (below its latitude) gets the heading
    that comes closest, which is close to due east.
    """
    def incl(az):
        return inclination_for_azimuth(site, az, vehicle_key, orbit_alt_km)

    # Offsets from due east: southbound positive, northbound negative.
    sign = 1.0 if southbound else -1.0
    lo, hi = 0.0, 179.0
    east_side = min((incl(90.0 + sign * off), off) for off in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0))
    lo = east_side[1]
    if inclination_deg <= east_side[0]:
        return (90.0 + sign * lo) % 360.0
    if inclination_deg >= incl(90.0 + sign * hi):
        return (90.0 + sign * hi) % 360.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if incl(90.0 + sign * mid) < inclination_deg:
            lo = mid
        else:
            hi = mid
    return (90.0 + sign * 0.5 * (lo + hi)) % 360.0


# ── The flight ───────────────────────────────────────────────────────────────

def vehicle_key_for(rocket_text, rtls):
    if "starship" in (rocket_text or "").lower():
        return "starship"
    return "falcon_rtls" if rtls else "falcon_asds"


def build_flight(site, azimuth_deg, *, orbit_r, period_min, orbital=True,
                 vehicle_key="falcon_asds", ascent_points=100, orbit_points=1900):
    """Ascent polyline, first-orbit ground track and the numbers behind them.

    ``orbit_r`` is the drawn orbit radius in Earth radii. Points are
    ``{'lat', 'lon', 'r'}`` with r = 1.0 at the surface.
    """
    vehicle = _VEHICLES[vehicle_key]
    target_km = max(0.0, (orbit_r - 1.0) * EARTH_RADIUS_KM)
    # Speed and plane are set at a real low-orbit radius even when the drawn
    # orbit is a scaled stand-in for a transfer or geostationary orbit.
    radius_km = EARTH_RADIUS_KM + min(max(target_km, 150.0), 2000.0)
    speed_scale = 1.0 if orbital else 0.45
    arc, v_rel = _solve_arc(site, azimuth_deg, vehicle, radius_km, speed_scale)
    v_end = v_rel * speed_scale
    ascent_km = arc * EARTH_RADIUS_KM
    pad, heading = _heading_frame(site["lat"], site["lon"], azimuth_deg)

    def ground_point(km):
        angle = km / EARTH_RADIUS_KM
        lat, lon = _latlon(_add(pad, heading, math.cos(angle), math.sin(angle)))
        return {"lat": lat, "lon": lon}

    trajectory = []
    last = max(1, ascent_points - 1)
    for i in range(ascent_points):
        # Closer spacing near the pad, where the climb is steepest.
        km = ascent_km * (i / last) ** 1.5
        t = _time_at_downrange(km, vehicle, v_end) if i < last else vehicle["t_seco"]
        point = ground_point(km)
        point["r"] = 1.0 + _altitude_km(t, vehicle, target_km) / EARTH_RADIUS_KM
        trajectory.append(point)
    trajectory[0]["lat"] = float(site["lat"])
    trajectory[0]["lon"] = float(site["lon"])
    trajectory[0]["r"] = 1.0
    trajectory[-1]["r"] = orbit_r if target_km > 0 else trajectory[-1]["r"]

    pos, inertial, _v = _insertion_state(site, azimuth_deg, arc, radius_km)
    normal = _norm(_cross(pos, inertial))
    inclination = math.degrees(math.acos(max(-1.0, min(1.0, normal[2]))))

    orbit_path = []
    if orbital:
        period_s = max(60.0, period_min * 60.0)
        steps = max(2, orbit_points)
        for k in range(steps):
            frac = k / (steps - 1)
            angle = 2.0 * math.pi * frac
            inertial_pos = _add(pos, inertial, math.cos(angle), math.sin(angle))
            lat, lon = _latlon(_rot_z(inertial_pos, -OMEGA_EARTH_RAD_S * period_s * frac))
            orbit_path.append({"lat": lat, "lon": lon, "r": orbit_r})

    meco_km = _downrange_km(vehicle["t_meco"], vehicle, v_end)
    meco_alt_km = _altitude_km(vehicle["t_meco"], vehicle, target_km)
    return {
        "trajectory": trajectory,
        "orbit_path": orbit_path,
        "ground_point": ground_point,
        "ascent_km": ascent_km,
        "meco_km": meco_km,
        "meco_r": 1.0 + meco_alt_km / EARTH_RADIUS_KM,
        "apogee_km": max(vehicle["apogee_km"], meco_alt_km + 10.0),
        "inclination_deg": inclination,
        "azimuth_deg": azimuth_deg % 360.0,
    }


def _arc_heights(start_km, apogee_km, count):
    """Heights of a ballistic arc from staging to the surface, by path fraction."""
    start_km = max(0.0, start_km)
    apogee_km = max(apogee_km, start_km)

    def peak(c):
        p = max(0.0, min(1.0, 0.5 * (1.0 - start_km / c))) if c > 0 else 0.0
        return start_km * (1.0 - p) + c * p * (1.0 - p)

    lo, hi = 0.0, 8.0 * apogee_km + 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if peak(mid) < apogee_km:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    last = max(1, count - 1)
    return [start_km * (1.0 - i / last) + c * (i / last) * (1.0 - i / last) for i in range(count)]


def booster_leg(flight, *, downrange_km=None, landing_site=None, samples=48):
    """Booster path from staging to its landing, along the ascent ground line.

    A droneship landing continues downrange to ``downrange_km``. A return to
    the launch site carries on for a short way, then comes back and ends on
    ``landing_site`` when its coordinates are known.
    """
    meco_km = flight["meco_km"]
    ground_point = flight["ground_point"]
    if downrange_km is not None:
        if downrange_km - meco_km < 1.0:
            return []
        stations = [meco_km + (downrange_km - meco_km) * i / (samples - 1) for i in range(samples)]
    else:
        turn_km = meco_km + _RTLS_OVERSHOOT_KM
        total = _RTLS_OVERSHOOT_KM + turn_km
        stations = []
        for i in range(samples):
            along = total * i / (samples - 1)
            stations.append(meco_km + along if along <= _RTLS_OVERSHOOT_KM else turn_km - (along - _RTLS_OVERSHOOT_KM))
    heights = _arc_heights((flight["meco_r"] - 1.0) * EARTH_RADIUS_KM, flight["apogee_km"], len(stations))
    leg = []
    for km, height in zip(stations, heights):
        point = ground_point(max(0.0, km))
        point["r"] = 1.0 + max(0.0, height) / EARTH_RADIUS_KM
        leg.append(point)
    leg[-1]["r"] = 1.0
    if downrange_km is None and landing_site is not None:
        leg[-1]["lat"] = float(landing_site["lat"])
        leg[-1]["lon"] = float(landing_site["lon"])
    return leg


# ── One call for both callers ────────────────────────────────────────────────

ASDS_DOWNRANGE_MIN_KM = 30.0


def flight_plan(site, *, name_text="", full_text="", orbit_label="", rocket_text="",
                landing_type=None, net=None, notices=None):
    """Everything decided about a launch before any points are generated.

    Returns the orbit family, the launch azimuth and where it came from
    (``hazard_areas``, ``stated``, ``programme``, ``station``,
    ``programme_prior`` or ``orbit_family``), the vehicle profile and the
    drawn orbit. Cheap enough to run before a cache lookup.
    """
    family = normalize_orbit(orbit_label, site)
    known = mission_inclination(name_text, full_text or name_text, site, orbit_label)
    if known:
        target_incl, source, shell = known
    else:
        target_incl = family_inclination_deg(family, float(site.get("lat", 0.0)))
        source, shell = "orbit_family", False
    ltype = (landing_type or "").lower()
    rtls = ("return to launch site" in ltype) or ltype.strip() == "rtls"
    vehicle_key = vehicle_key_for(f"{rocket_text} {name_text}", rtls)
    orbit_r = orbit_radius(orbit_label)
    alt_km = (orbit_r - 1.0) * EARTH_RADIUS_KM
    hazard = hazard_azimuth(site, notices, net) if notices and net is not None else None
    if hazard:
        azimuth = hazard["azimuth_deg"]
        source = "hazard_areas"
    else:
        azimuth = azimuth_for_inclination(
            site, target_incl, southbound_default(site, target_incl, shell), vehicle_key, alt_km
        )
    return {
        "family": family,
        "orbital": family != "Suborbital",
        "target_inclination_deg": target_incl,
        "source": source,
        "azimuth_deg": azimuth,
        "hazard": hazard,
        "vehicle_key": vehicle_key,
        "rtls": rtls,
        "orbit_r": orbit_r,
        "period_min": orbital_period_min(orbit_label or family),
    }


def booster_for(flight, plan, landing_type, landing_site=None, downrange_km=None):
    """Booster leg and its kind for a landing, or ``([], None)`` when unknown.

    Expended stages and ocean splashdowns with no published range are left
    off: there is nothing published to draw them to.
    """
    ltype = (landing_type or "").lower()
    expended = "expend" in ltype
    ocean = ("ocean" in ltype) or ("splash" in ltype)
    published_far = downrange_km is not None and downrange_km >= ASDS_DOWNRANGE_MIN_KM
    if expended or (ocean and not published_far):
        return [], None
    if published_far and not plan["rtls"]:
        leg = booster_leg(flight, downrange_km=downrange_km)
        return (leg, "along_track_downrange") if len(leg) >= 2 else ([], None)
    if plan["rtls"] or landing_site is not None:
        leg = booster_leg(flight, landing_site=landing_site)
        return (leg, "along_track_return") if len(leg) >= 2 else ([], None)
    return [], None
