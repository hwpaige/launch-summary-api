# SpaceX Launch Summary API

A witty, high-performance API that provides "Cities Skylines" style narratives for recent SpaceX launches. It uses the xAI Grok API to transform technical launch data into dry, humorous descriptions suitable for scrolling tickers, dashboards, and monitoring tools. Launch Buddy notification copy (`/notify/copy`, the `notify_copy` field on upcoming launches, and the server's T-24h / T-1h / T-5m push alerts) uses the built-in template and does not call xAI.

## Live API Access

The API is live and can be accessed at:
**[https://launch-narrative-api-dafccc521fb8.herokuapp.com/](https://launch-narrative-api-dafccc521fb8.herokuapp.com/)**

---

## API Endpoints

### 1. Get Launch Narratives
Returns a chronological list (newest first) of witty descriptions for recent SpaceX launches.

*   **Endpoint:** `GET /recent_launches_narratives`
*   **Parameters:** `force=true` (optional, bypasses cache)
*   **Response Format:** JSON
*   **Fields:**
    *   `descriptions`: (array) List of witty strings in "month/day HHMM: description" format.
    *   `last_updated`: (string) ISO8601 timestamp of when the narratives were last generated.
*   **Sample Response:**
```json
{
  "descriptions": [
    "01/04 1200: Falcon 9 launches Starlink 12-1 from SLC-40; booster B1080 nails the landing on A Shortfall of Gravitas, mission nominal.",
    "12/30 1530: Falcon 9 lofted O3b mPOWER 7 & 8 from SLC-40; B1078 completes 12th flight, orbital insertion confirmed."
  ],
  "last_updated": "2026-01-04T15:00:00.000000+00:00"
}
```
*   **Caching:** Results are cached for 1 hour. The API uses incremental generation to append new launches without changing existing witty descriptions. After an xAI outage it fills launches that still lack a narrative inside a 90-day / 40-launch window, and does not regenerate narratives that already exist.

### 2. Get Launch Data (default slim)
Returns structured upcoming and previous SpaceX launches. **Default payload is slim** (no `all_data`): the same convenience fields spacex-dashboard already keeps after `pop('all_data')` — `mission`, `net`, `pad`, `video_url`, next-launch `trajectory_data`, etc.

This is the production cutover: default `/launches` drops the ~19MB raw LL blobs. LaunchBuddy `fetchLaunchesFull` should call `GET /launches?full=true` (or use `/launch_details/{id}` / `/launch_raw/{id}` for one launch).

*   **Endpoint:** `GET /launches`
*   **Parameters:**
    *   `force=true` (optional) — refresh the list cache
    *   `full=true` / `include_raw=true` (optional) — restore the legacy giant payload with `all_data` on every launch
    *   `slim=true` (optional) — explicit alias for the default slim shape
*   **Response Format:** JSON
*   **Fields:**
    *   `upcoming`: (array) List of upcoming launch objects.
    *   `previous`: (array) List of historical launch objects.
    *   `last_updated`: (string) ISO8601 timestamp of when the launch data was last fetched.
*   **Fields (Launch Object - Top Level):**
    *   `id`: (string) Unique UUID for the launch.
    *   `name`: (string) Full name of the mission.
    *   `mission`: (string) Same as `name` (dashboard fast-path field).
    *   `net`, `date`, `time`, `status`, `rocket`, `orbit`, `pad`
    *   `video_url`, `x_video_url`
    *   `trajectory_data`: (object, optional) Modeled ground track for the next launch (`trajectory_model.py`). The launch azimuth comes, most trusted first, from NGA maritime hazard areas published for this launch, an inclination stated in the mission text, the public shell or programme of the payload (Starlink group, ISS, OneWeb, ...), a prior for a classified series from Vandenberg, then the orbit family. It is not a Flight Club or webcast telemetry path.
        *   `trajectory`: (array) Ascent from the pad to second-engine cutoff: a constant Earth-fixed heading, with distance and altitude following a Falcon-class burn (staging near T+2:30, cutoff near T+8:40, about 1,600 km downrange).
        *   `inclination_source`: (string) Where the azimuth came from: `hazard_areas`, `stated`, `programme`, `station`, `programme_prior` or `orbit_family`.
        *   `launch_azimuth_deg`: (number) Earth-fixed launch heading, degrees clockwise from north.
        *   `orbit_path`: (array) List of `{lat, lon, r}` points for the rest of one modeled orbit.
        *   `booster_trajectory`: (array) A piece of that same ground track. RTLS runs from staging back to the published landing coordinate. A droneship runs from staging out to the published downrange. Ocean splashdowns with no downrange are omitted. This is not a pad-to-pad marker and not a telemetry replay.
        *   `booster_ground_track`: (string or null) `along_track_return`, `along_track_downrange`, or null.
        *   `landing_site`: (object or null) Published landing latitude/longitude when Launch Library has them.
        *   `inclination_deg`: (number) Inclination used for the ground track.
        *   `sep_idx`: (int or null) `0` when `booster_trajectory` is a standalone leg.
        *   `launch_site`: (object) Coordinates and name of the launch site.
        *   `landing_location`: (string) Name of the landing zone or droneship.
        *   `landing_type`: (string) Type of landing (ASDS, RTLS, Ocean, etc.).
        *   `landing_latitude`, `landing_longitude`, `landing_downrange_km`: published landing geometry from Launch Library, when present.
        *   `orbit`: (string) Normalized orbit type (LEO-Equatorial, LEO-Polar, GTO, etc.).
        *   `mission`: (string) Mission name.
        *   `pad`: (string) Full name of the launch pad.
    *   `all_data` is **omitted by default**. Use `?full=true` or `GET /launch_details/{id}`.
*   **Caching:** 10 minutes. List cache is slim; `all_data` is hydrated only for `?full=true` from `launch_raw_v2:{id}`.

### 3. Get Optimized Launch Data (LaunchBuddy primary path)
Same slim launch list as default `GET /launches`. Field names and Swift-safe values are unchanged.

*   **Endpoint:** `GET /launches_slim`
*   **Parameters:** `force=true` (optional)
*   **Response Format:** JSON
*   **Fields:** Same as default `/launches` (no `all_data`; trajectory kept on the next launch).
*   **Caching:** 10 minutes.

### 4. Get Raw Launch Details
Returns the full, unpruned Launch Library record for a specific launch from the side store, leftover cache, or a single-launch LL fetch.

*   **Endpoint:** `GET /launch_raw/{launch_id}`
*   **Parameters:**
    *   `hot=1` (optional) — for the **current/next launch only**, serve a short-lived (~20s) stale-while-revalidate cache or one single-flight Launch Library GET. Other launch ids ignore `hot` and use the normal side store. Without `hot`, behavior is unchanged (side-store leftover, which can be as stale as the 10-minute list refresh).
*   **Response Format:** JSON
*   **Sample Response:** (Large nested JSON object)
*   **Also:** `GET /launch_details/{launch_id}` always fetches the current LL record (authenticated with the same LL token as the list fetch).

### 5. Get Weather Data
Returns parsed METAR weather data for SpaceX launch and development sites (Starbase, Vandy, Cape, Hawthorne, Bastrop), enhanced with high-frequency live wind data from the National Weather Service (NWS) API.

*   **Endpoint:** `GET /weather/{location}` or `GET /weather_all`
*   **Parameters:** `force=true` (optional)
*   **Response Format:** JSON
*   **Fields:**
    *   For `/weather/{location}`: A single weather object (see below).
    *   For `/weather_all`: A dictionary mapping location names to weather objects, plus a global `last_updated` field.
    *   **Weather Object Fields:**
        *   `temperature_c`: (int) Temperature in Celsius.
        *   `temperature_f`: (float) Temperature in Fahrenheit.
        *   `dewpoint_c`: (int) Dewpoint in Celsius.
        *   `dewpoint_f`: (float) Dewpoint in Fahrenheit.
        *   `humidity`: (int) Relative humidity percentage.
        *   `wind_speed_kts`: (int) Wind speed in knots (from METAR).
        *   `wind_gust_kts`: (int) Wind gust speed in knots (0 if none).
        *   `wind_direction`: (int) Wind direction in degrees.
        *   `live_wind`: (object, optional) High-frequency data from NWS observations.
            *   `speed_kts`: (float) Real-time wind speed.
            *   `gust_kts`: (float) Real-time wind gust.
            *   `direction`: (int) Real-time wind direction.
            *   `timestamp`: (string) Observation time.
            *   `source`: (string) "NWS Real-time".
        *   `visibility_sm`: (float) Visibility in statute miles.
        *   `altimeter_inhg`: (float) Altimeter setting in inches of mercury.
        *   `cloud_cover`: (int) Percentage of cloud cover estimation.
        *   `flight_category`: (string) Estimated flight category (VFR, MVFR, IFR, LIFR).
        *   `raw`: (string) Raw METAR string from the weather service.
        *   `forecast`: (object) 7-day forecast data from Open-Meteo.
            *   `daily`: (object) Daily forecast including `time`, `temperature_2m_max`, `temperature_2m_min`, and `weathercode`.
            *   `hourly`: (object) Hourly data including `time`, `temperature_2m`, `windspeed_10m`, and `winddirection_10m`.
        *   `last_updated`: (string) ISO8601 timestamp of the weather fetch.
*   **Sample Response (`/weather_all`):**
```json
{
  "weather": {
    "Starbase": {
      "temperature_c": 18,
      "temperature_f": 64.4,
      "dewpoint_c": 14,
      "dewpoint_f": 57.2,
      "humidity": 77,
      "wind_speed_kts": 8,
      "wind_gust_kts": 0,
      "wind_direction": 160,
      "visibility_sm": 10.0,
      "altimeter_inhg": 30.12,
      "cloud_cover": 25,
      "flight_category": "VFR",
      "raw": "KBRO 041453Z 16008KT 10SM FEW025 18/14 A3012 RMK AO2 SLP198 T01830139",
      "forecast": {
        "daily": {
          "time": ["2026-01-04", "2026-01-05", "..."],
          "temperature_2m_max": [22.5, 23.1, "..."],
          "temperature_2m_min": [15.2, 14.8, "..."],
          "weathercode": [0, 1, "..."]
        },
        "hourly": {
          "time": ["2026-01-04T00:00", "2026-01-04T01:00", "..."],
          "temperature_2m": [18.5, 18.2, "..."],
          "windspeed_10m": [12.5, 11.8, "..."],
          "winddirection_10m": [160, 155, "..."]
        }
      },
      "last_updated": "2026-01-04T14:55:00Z"
    },
    "Vandy": { "temperature_c": 12, "last_updated": "2026-01-04T14:55:00Z" },
    "Cape": { "temperature_c": 22, "last_updated": "2026-01-04T14:55:00Z" },
    "Hawthorne": { "temperature_c": 19, "last_updated": "2026-01-04T14:55:00Z" },
    "Bastrop": { "temperature_c": 28, "last_updated": "2026-01-04T14:55:00Z" }
  },
  "last_updated": "2026-01-04T14:55:00Z"
}
```
*   **Caching:** 5 minutes. Concurrent refreshes are single-flight + debounced (~20s) so `/weather_all`, `/dashboard`, and the background worker cannot stampede Open-Meteo/METAR.

### 6. Get User-Specific Weather Data
Returns METAR and 7-day forecast data for any user-provided location.

*   **Endpoint:** `GET /user_weather`
*   **Parameters:**
    *   `lat`: (float, required) Latitude of the location.
    *   `lon`: (float, required) Longitude of the location.
    *   `station_id`: (string, optional) ICAO METAR station ID (e.g., "KBRO").
*   **Response Format:** JSON
*   **Fields:** Combined METAR (if `station_id` provided) and Forecast data.
*   **Caching:** None. Always fetches fresh data.

### 7. Get API Metrics
Provides real-time and historical performance data, including request counts, cache efficiency, and interactive history.

*   **Endpoint:** `GET /metrics`
*   **Parameters:** `range=1h` (default), `24h`, `7d`, or `30d`
*   **Response Format:** JSON
*   **Fields:**
    *   `current`: (object) Current counters for:
        *   `total_requests`: Total HTTP requests received.
        *   `cache_hits`: Number of requests served from cache.
        *   `cache_misses`: Number of requests that required a backend fetch.
        *   `api_calls`: Number of calls made to external APIs (Grok, Launch Library v2.3.0, and Aviation Weather).
    *   `history`: (array) List of snapshots containing `timestamp` and `data` (current metrics at that time).
    *   `hits_per_day`: (float) Rolling average of requests projected to a 24-hour period based on the selected range.
*   **Sample Response:**
```json
{
  "current": {
    "total_requests": 1520,
    "cache_hits": 1450,
    "cache_misses": 70,
    "api_calls": 125
  },
  "history": [
    {
      "timestamp": "2026-01-04T14:59:00Z",
      "data": {
        "total_requests": 1518,
        "cache_hits": 1448,
        "cache_misses": 70,
        "api_calls": 124
      }
    }
  ],
  "hits_per_day": 36480.0
}
```

### 8. Force Cache Refresh
Manually triggers the API to poll for new launches and generate new narratives using Grok.

*   **Endpoint:** `POST /refresh`
*   **Response Format:** JSON
*   **Fields:**
    *   `status`: (string) Confirmation message.
    *   `count`: (int) Total number of narratives currently in the cache.
    *   `timestamp`: (string) ISO8601 update time.
*   **Sample Response:**
```json
{
  "status": "Cache refreshed",
  "count": 42,
  "timestamp": "2026-01-04T15:00:00Z"
}
```
*   **Behavior:** Incremental. It only generates narratives for launches not already in the cache, including launches missed while xAI was unavailable. Existing narratives are left unchanged.

### 9. Dashboard Snapshot (Recommended for Kiosk / PWA)
One response with every cloud-side payload the dashboard needs. Device hardware, Wi-Fi, brightness, hostname, and local settings stay on the Pi.

*   **Endpoint:** `GET /dashboard`
*   **Parameters:**
    *   `tz` (optional IANA timezone, e.g. `America/Chicago`)
    *   `location` (optional site name: `Starbase`, `Vandy`, `Cape`, `Hawthorne`, `Bastrop` — used to pick timezone if `tz` is omitted)
    *   `include_calendar=true` (optional, default true)
    *   `force=true` (optional)
*   **Response Fields:**
    *   `locations`: site coords, timezones, METAR stations, Windy embed URLs
    *   `launches`: slim upcoming/previous launches (`all_data` stripped; trajectory kept on the next launch)
    *   `weather`: all sites including Bastrop
    *   `narratives.descriptions` / `narratives.prepared`: raw ticker strings plus timezone-adjusted rows with launch metadata
    *   `next_launch`: next T- launch, or in-window T+ launch if nothing is upcoming
    *   `upcoming`: next 10 dated launches with `local_date` / `local_time`
    *   `trends`: current-year cumulative + rolling 12-month series for Starship / Falcon 9 / Falcon Heavy
    *   `calendar`: `YYYY-MM-DD` → slim launches (omitted if `include_calendar=false`)
    *   `trajectory`: next-launch globe path
    *   `closest_x_video_url`: nearest-in-time X/Twitter webcast
    *   `last_updated`: per-source timestamps

### 10. Derived Launch Helpers
These are the same fields as `/dashboard`, split out for clients that already have launch data cached.

*   **Site metadata:** `GET /locations`
*   **Next launch:** `GET /next_launch?tz=America/Chicago` (or `location=Starbase`)
*   **Upcoming list:** `GET /upcoming_launches?tz=...&limit=10`
*   **Calendar:** `GET /calendar?tz=...`
*   **Trends:** `GET /launch_trends` or `GET /launch_trends?mode=cumulative` / `mode=rolling`
*   **Trajectory:** `GET /trajectory` (next launch) or `GET /trajectory/{launch_id}`

### 11. Utility Endpoints
*   **Get Single Launch Details:** `GET /launch_details/{launch_id}`
    *   Returns the full raw Launch Library record for one launch (on-demand LL fetch). Default `GET /launches` is slim; use `?full=true` for the old list-wide `all_data` payload.
    *   **Sample Response:** (Large JSON object containing technical mission/rocket/pad details)
*   **Get External Narratives:** `GET /external_narratives`
    *   Returns witty descriptions from a secondary narrative source.
    *   **Fields:**
        *   `descriptions`: (array) List of narrative strings.
    *   **Sample Response:**
```json
{
  "descriptions": [
    "01/01 0000: Sample external narrative entry.",
    "12/31 2359: Another external sample entry."
  ]
}
```

### 12. Satellite GP / TLE (Starlink globe)
Cached CelesTrak General Perturbations (GP / OMM) for the SpaceX dashboard Three.js globe. **Pi clients should poll these endpoints** so they never hit CelesTrak directly (avoids CORS and CelesTrak rate limits).

**These are SGP4 predictions from GP/TLE element sets, not live telemetry.** Propagate on the client with [satellite.js](https://github.com/shashwatak/satellite-js) (`twoline2satrec`) or an equivalent SGP4 library. CelesTrak asks not to hammer their GP API; this service caches for ~1 hour and keeps a longer stale copy if upstream fails.

*   **List:** `GET /satellites/gp?group=starlink`
    *   **Parameters:**
        *   `group` (optional, default `starlink`) — allowlisted CelesTrak `GROUP`: `starlink`, `stations` (ISS / CSS), `visual`, `oneweb`, `gps-ops`, `weather`
        *   `force=true` (optional) — bypass the fresh cache and refetch
    *   **Caching:** Fresh for 1 hour (Redis via `set_cached_data` / `get_cached_data`, in-memory fallback). Stale copies are kept ~48 hours and returned immediately; CelesTrak is refreshed in the background and is not on the request path while a copy exists. A cold cache fetches with an ~18s budget so the handler returns JSON before Heroku's ~30s router timeout. Starlink + stations are warmed on startup and refreshed hourly by the background worker. Responses are pre-rendered; clients that send `Accept-Encoding: gzip` get `Content-Encoding: gzip` (same JSON document). `X-Satellite-Cache` is `hit`, `stale`, or `miss`.
    *   **Response fields:**
        *   `group`, `fetched_at`, `ttl_seconds`, `count`, `stale`, `source`, `note`
        *   `satellites`: compact `{name, norad_id, tle_line1, tle_line2}` (unused OMM keywords omitted so ~6–10k Starlinks stay small)
*   **Starlink alias:** `GET /satellites/starlink` — same payload as `/satellites/gp?group=starlink`
*   **Metadata only:** `GET /satellites/meta?group=starlink` — `fetched_at`, `count`, `group`, `ttl_seconds`, `age_seconds`, `stale`, `allowed_groups` (does not call CelesTrak)
*   **Deployed Starlink (Starship V3 / Group 31):** `GET /satellites/deployed`
    *   Used by spacex-dashboard `globe.html` (`ingestDeployedPayload`) to recolor these sats inside the existing constellation Points shell. Pi clients proxy this path; they do not call CelesTrak. The globe reads `satellites`, `catalog_count`, `note`, and `source`. It does not read top-level `launch_date` or `mission`.
    *   **Parameters:**
        *   `launch_date` (optional, `YYYY-MM-DD`) — one UTC SATCAT launch date. The response shape is unchanged from the single-flight feed (no `flights` array).
        *   Omit `launch_date` to union **every** Starship flight whose text contains `v3` or `group 31-` and whose NET is at or before now. Upcoming flights are left out until that NET. Today that is Flight 14 (`2026-09-28`); Flight 15 joins on its own after it flies.
        *   `force=true` (optional) — bypass the fresh cache and refetch.
    *   **Union fields:** Top-level `launch_date` and `mission` are the **newest launched** flight (a headline, not a filter). `satellites` is every flight's rows, deduped by NORAD id and Starlink name. A catalog row (real NORAD / GP elements) wins over a name-only manifest copy of the same satellite. `count` is after that dedupe. `catalog_count` is the sum of per-flight catalog counts before dedupe. `source` is the shared source of flights that contributed satellites, or `mixed` when those sources differ. `stale` is true if any flight is stale or was deferred. `fetched_at` is the oldest component. `flights` (newest first) adds per-flight `launch_date`, `mission`, `count`, `catalog_count`, `source`, `stale`, `empty`. A flight skipped for the request time budget has `deferred: true` and `source: null`.
    *   **Source:** CelesTrak SATCAT `GROUP=starlink`, filtered to that flight's `LAUNCH_DATE`, is preferred once it lists the flight. Decayed objects, rocket bodies, and debris are dropped. Remaining payloads are joined to GP TLEs by NORAD (the cached Starlink GP feed, then `gp.php?INTDES=`, then supplemental GP only for catalog numbers the main set does not have). Same-day Starlink rows are included. **No positions are invented.**
    *   **Before SATCAT catalogs the flight:** SpaceX public MEME ephemerides (`https://api.starlink.com/public-files/ephemerides/MANIFEST.txt`, files only — not the operator portal). Candidates are `STARLINK-` ids in the post-Falcon band (id ≥ 40000) whose ephemeris window covers the launch date, or whose window has rolled forward (starts on or after the launch day) and still covers the current time. Files whose filename NORAD or `STARLINK-` name already belongs to an earlier catalogued V3 flight are left off the newer flight. Each file's inertial state is interpolated at request time into `lat` / `lon` / `alt_km` and an osculating TLE so the existing globe propagator can draw it. `source` is `spacex-manifest-ephemeris`. `norad_id` is omitted until CelesTrak assigns one; `id` / `name` are the SpaceX `STARLINK-` name. When SATCAT later has TLEs for that date, that flight switches back to `celestrak-satcat`. If `GROUP=starlink` SATCAT omits a still-in-orbit payload that `gp.php?INTDES=` still lists, that catalog TLE is kept on the flight.
    *   **Caching:** One Redis key per flight, `satellites_deployed_v2:{date}` (in-memory fallback). A bad, empty, or failed fetch does not replace that flight's last good satellites and does not touch the other flights. SATCAT-backed copies are fresh for 1 hour. Manifest-backed copies and honest empties are fresh for 10 minutes. Stale copies are kept ~48 hours. The default request serves caches it already has and blocks on at most one cold flight once the ~18s budget is spent; the rest refresh in the background, one date at a time. Raw multi-megabyte files are not stored.
    *   **Response fields the globe reads:**
        *   `satellites`: `{name, norad_id, tle_line1, tle_line2}` for SATCAT, or `{name, id, lat, lon, alt_km, epoch, tle_line1, tle_line2}` for the manifest bridge. Both TLE lines are required; `generation` is `v3` on each row when the launch text says so. Rows without both TLE lines are ignored by the globe.
        *   `catalog_count`: SATCAT matches before the TLE join, or the ephemeris count on the manifest path. `catalog_count > 0` with no TLE lines → dashboard `catalog-no-tle`.
        *   `note`: contains `unavailable` only when SATCAT could not be fetched and nothing is cached → dashboard `satcat-unavailable`. An honest empty catalog does **not** say unavailable → dashboard `awaiting-catalog`.
        *   `source`: `celestrak-satcat` or `spacex-manifest-ephemeris`.
    *   **Also returned:** `launch_date`, `generation`, `mission`, `fetched_at`, `ttl_seconds`, `count`, `stale`, `empty`.
    *   **Sample (SATCAT has no rows for the flight date yet):**
```json
{
  "launch_date": "2026-09-28",
  "generation": "v3",
  "mission": "Starship | Starlink Group 31-1 (Starship Flight 14)",
  "fetched_at": "2026-09-28T14:00:00Z",
  "ttl_seconds": 600,
  "count": 0,
  "catalog_count": 0,
  "stale": false,
  "empty": true,
  "source": "celestrak-satcat",
  "note": "No Starlink SATCAT objects with LAUNCH_DATE 2026-09-28 yet. Positions are SGP4 predictions from GP/TLE element sets, not live telemetry.",
  "satellites": []
}
```
*   **Sample Response (`GET /satellites/gp?group=stations`):**
```json
{
  "group": "stations",
  "fetched_at": "2026-09-19T23:00:00Z",
  "ttl_seconds": 3600,
  "count": 1,
  "stale": false,
  "source": "celestrak",
  "note": "Positions are SGP4 predictions from GP/TLE element sets, not live telemetry.",
  "satellites": [
    {
      "name": "ISS (ZARYA)",
      "norad_id": 25544,
      "tle_line1": "1 25544U 98067A   26262.30395647  .00006211  00000+0  12007-3 0  9997",
      "tle_line2": "2 25544  51.6308 194.2901 0004815 157.3949 202.7252 15.49175317586346"
    }
  ]
}
```

---

### 13. Starship live tracker and closures (Launch Buddy)

Cached ship and booster positions, plus FAA / maritime closure polygons, for the Launch Buddy globe. A single background poller on the web dyno reads the public feeds. These routes only return the last document: they do not call upstream, and they do not invent a vehicle position.

No new Heroku config is required. Optional variables:

| Variable | Default | Effect |
| --- | --- | --- |
| `STARSHIP_POLLER` | `1` | Set to `0` to disable the background poller. |
| `STARSHIP_TRACKER_TEST` | unset | `once`, `loop`, or `laps` makes `GET /starship/tracker` serve the flight-test fixture instead of the live feeds. Leave unset in production. |
| `STARSHIP_CACHE_DIR` | `/tmp/launch-narrative-starship` | On-dyno trail log. A restart backfills from history. |

If `REDIS_URL` (or the existing Heroku Redis URL) is already set, one dyno holds the poll lock and the others serve that published document. No new addon. Without Redis, the web dyno polls in memory. The poller needs ordinary outbound HTTPS to `content.spacex.com`, `sxcontent9668.azureedge.us`, `starship.beyondstagezero.com`, `stardash.live`, `tfr.faa.gov`, and `msi.nga.mil`.

**Poll cadence.** Official feeds first (`https://content.spacex.com/cms-assets/starship_tracker_public.json`, then `https://sxcontent9668.azureedge.us/cms-assets/starship_tracker_public.json`). Hobby feeds (Beyond Stage Zero `/api/tracker` and `/api/ship-trail`, then StarDash `/api/feed` and `/api/history`) run only after both SpaceX hosts have no vehicle fix and only after NET, at 30 seconds. Fast poll is 10 seconds plus jitter from T−30 minutes until the mission ends (post-catch hold or the 48 hour cap). Idle poll is 5 minutes. `Retry-After` on 429/503 is honored. The User-Agent identifies this service.

**Positions.** `vehicles[].lat` / `lon` / `alt_km` / `speed_kmh` are the latest feed fix. `trail[]` points are flown samples (`kind: "flown"`). `predicted[]` points are the feed's future path (`kind: "predicted"`) and are not copied into `lat` / `lon`. `planned` describes the modeled pad path from `GET /trajectory`; it is not a vehicle. `live_positions` is true only when those coordinates came from a real feed. An empty or failed poll leaves the last feed fix in place (with `stale` / `down`) or returns `vehicles: []` and `position_source: "none"`. Nothing is synthesized to look live.

**Liftoff and mission.** The liftoff latch is two airborne samples (altitude above 1 km, speed above 100 m/s, or the coast band) inside the window. `hide_planned` becomes true at T−0 (NET, or the motion latch if that is earlier) and never before. A scrub that moves NET later clears an unconfirmed latch and restores the planned path. A vehicle is down after 10 minutes grounded or 30 minutes missing. The post-catch hold is 1 hour from the landing time, not from process start, and the whole mission stops at 48 hours. A mid-flight restart reloads the trail and backfills earlier samples from history. A mission clock that jumps backward starts a new flight.

#### `GET /starship/tracker`

*   **Parameters:** `fixture=flight_test` (optional, dev only). Serves `FlightTestRun` through this same shape so the iOS Simulator can be exercised without a launch. The body has `test: true`, `position_source: "fixture"`, `live_positions: false`, and vehicle names ending in `TEST`.
*   **Caching:** Pre-rendered JSON. Clients that send `Accept-Encoding: gzip` get `Content-Encoding: gzip`. `Cache-Control: public, max-age=5` on the live document, `no-store` on the fixture. `X-Starship-Source` is `cache` or `fixture`.
*   **Sample (no fix yet):**

```json
{
  "show": false,
  "stale": true,
  "hold": false,
  "hide_planned": false,
  "launch_active": false,
  "vehicles": [],
  "position_source": "none",
  "live_positions": false,
  "generated_at": "2026-11-16T00:00:00+00:00",
  "feed": {"kind": "none", "url": null},
  "planned": {
    "kind": "planned",
    "hidden": false,
    "endpoint": "/trajectory",
    "note": "Modeled pad ground track from GET /trajectory. Not a vehicle position. Hidden from T-0 until the mission ends."
  },
  "orbit": {
    "kind": "derived",
    "in_orbit": false,
    "orbit_label": "",
    "orbit_number": 0,
    "completed_laps": 0,
    "apsis_label": ""
  },
  "telemetry": {
    "show": false,
    "stale": true,
    "in_orbit": false,
    "position_source": "none"
  }
}
```

*   **Fields:**
    *   `show` (bool) — at least one vehicle marker is on.
    *   `stale` (bool) — the latest official document is older than the fresh window.
    *   `hold` (bool) — post-catch hold is still up.
    *   `hide_planned` (bool) — hide the modeled pad path. True from T−0 until the mission ends. Never true before T−0.
    *   `launch_active` (bool) — two airborne samples have confirmed liftoff and the mission has not ended.
    *   `position_source` — `feed`, `fixture`, or `none`.
    *   `live_positions` (bool) — true only when `position_source` is `feed` and `vehicles` is non-empty.
    *   `generated_at` (string) — UTC timestamp of this document.
    *   `feed.kind` — `official`, `hobby`, `fixture`, or `none`. `feed.url` is the feed that produced the current fixes, or null.
    *   `planned.kind` — always `planned`. `planned.hidden` mirrors `hide_planned`. `planned.endpoint` is `/trajectory`.
    *   `orbit` — derived from the ship fix. Not a position. `kind` is `derived`. `in_orbit`, `orbit_label` (for example `ORBIT 7`), `orbit_number`, `completed_laps`, `apsis_label`.
    *   `telemetry` — webcast strip built from the same fixes: `show`, `clock`, `clock_base_s`, `flight_label`, `apsis_label`, `stale`, `booster`, `ship`, `in_orbit`, `orbit_label`, `orbit_number`, `completed_laps`, `position_source`. Each of `booster` and `ship` has `title`, `code`, `speed_kmh` (string with commas, or `—`), `alt_km` (string, kilometres only), `stale`, `present`, `color`, and the lerp fields `alt_m`, `speed_mps`, `alt_m_next`, `speed_mps_next`, `motion_span_s`, `motion_age_s`.
    *   `vehicles[]` — one object per ship or booster that is on the globe:
        *   `id` / `key` — `ship*` or `booster*` (for example `ship42`).
        *   `kind` — `ship`, `booster`, or `other`.
        *   `name` — `Ship 42`. Fixture names end with `TEST`.
        *   `position_kind` — `feed` or `fixture`. Never `predicted`.
        *   `lat`, `lon` — feed fix, decimal degrees.
        *   `alt_m`, `alt_km` — altitude from that fix. Labels use kilometres only (`altitude_text`, `labels.altitude`).
        *   `speed_mps`, `speed_kmh` — speed from that fix. `speed_text` / `labels.speed` are km/h with thousands separators, for example `26,816 km/h`.
        *   `gps_s` / `gps_time` — GPS seconds of the fix.
        *   `sample_age_s` — how old the fix already is, capped at 180.
        *   `mission_time_s`, `mission_text`, `labels.mission` — mission clock.
        *   `labels.apsis`, `apsis_label` — ship apogee / perigee text, or empty.
        *   `moving`, `missing`, `stale`, `down` — motion, vanished-from-feed, stale fix, and the landed/vanished-done latch.
        *   `trail[]` — flown samples `{lat, lon, alt_m, kind: "flown"}`.
        *   `predicted[]` — feed prediction `{lat, lon, alt_m, t, kind: "predicted"}`. `t` is GPS seconds. These points are not the current position.

#### `GET /starship/closures`

Closure polygons for the same globe. Visible from about T−24 hours until the tracker says the mission is over. Live FAA TFRs and NGA broadcast warnings are preferred. When a side fails, the hardcoded Starship Flight 15 notices (FDC 6/7129 and the NAVAREA / HYDROPAC rings) fill that side. The planned path is never rewritten to fit a polygon.

*   **Caching:** gzip when the client accepts it. `Cache-Control: public, max-age=60`.
*   **Fields:**
    *   `show` (bool)
    *   `source` — `live`, `mixed`, `fallback`, or `cache`
    *   `fallback` (bool) — true when `source` is `fallback`
    *   `kind` — `closure`
    *   `generated_at` (string)
    *   `areas` — empty when `show` is false. Otherwise each area has `notice_id`, `also` (sibling NOTAM ids), `kind` (`airspace` or `maritime`), `role` (`airspace`, `corridor`, `high_risk`, or `debris`), `name`, `effective_start`, `effective_end`, and `points` (`{lat, lon}`).

```json
{
  "show": true,
  "source": "fallback",
  "fallback": true,
  "kind": "closure",
  "generated_at": "2026-11-13T12:00:00+00:00",
  "areas": [
    {
      "notice_id": "FDC 6/7129",
      "also": ["FDC 6/7130", "FDC 6/7131", "FDC 6/7132"],
      "kind": "airspace",
      "role": "airspace",
      "name": "Starbase airspace",
      "effective_start": "2026-11-13T22:30:00+00:00",
      "effective_end": "2026-11-14T00:40:00+00:00",
      "points": [{"lat": 25.933333, "lon": -97.166667}]
    }
  ]
}
```

---

### 14. Launch insights (Launch Buddy launch detail charts)

Chart data for **one** launch. Pad cadence and yearly vehicle totals stay off this payload. Sections that Launch Library does not actually have are left out. There is no `ascent_profile`: the globe's planned path is a ground track, and this route does not turn it into an altitude or velocity curve.

*   **Endpoint:** `GET /launch/{ll2_launch_id}/insights`
*   **`ll2_launch_id`:** Launch Library 2 launch UUID, the same id `/launches` already returns.
*   **Response:** JSON, HTTP 200. A Launch Library error or HTTP 429 omits the section that call would have filled. That call is not retried.
*   **Caching:** The launch record (timeline, orbit, landing, booster stats) is cached 6 hours (`launch_insights_v1:{id}`). Each booster's flight list is cached 24 hours (`launch_insights_booster_v1:{SERIAL}`). A hit does not call Launch Library. The route never refreshes `/launches`.
*   **Budget:** Insights only spends the surplus above the main list refresh. Defaults are `LL_HOURLY_BUDGET=15` and `LL_RESERVED_FOR_MAIN_FEED=12` (two list calls every 10 minutes). Booster history is skipped when fewer than 2 surplus calls remain, so a launch-detail miss can still run. A 429 blocks further insights calls until the next UTC hour. Set the env vars if the token's real cap is higher.
*   **Warmer:** After each list refresh the background worker fills this route for the next 12 upcoming launches already in the stored list, soonest first. A launch whose insights cache is still fresh is skipped. A booster serial that was just cached is not fetched again for the next launch. The warmer spends only the surplus above the 12 calls/hour kept for the list. One dyno holds a Redis lock that expires on its own, so a restart or a second worker does not start a second pass. Set `INSIGHTS_WARM=0` to disable it.
*   **`cached`:** `true` when this response did not call Launch Library.

Sections, included only when the source has them:

*   **`booster`:** one object per first-stage core (Falcon Heavy side boosters included; second stages omitted).
    *   `serial`, `flight_number_this_launch`, `total_flights`, `landing_success_count`, `landing_attempt_count`, `first_flight_date` from that launch's launcher record.
    *   `flights`: past flights of that serial, oldest first, from `GET /2.3.0/launches/?serial_number={serial}&mode=detailed`. Each flight has `date`, `mission_name`, `ll2_launch_id`, `landing_location_abbrev`, `landing_success` (`true`, `false`, or `null`), `turnaround_days` (whole days since that booster's previous flight, else `null`), and `is_current`. Omitted when the history call is skipped or fails. This launch is included and marked `is_current`.
*   **`events`:** `[{name, t_plus_s, source}]` from the Launch Library timeline, `source` `"ll2"`. Countdown rows (negative T) are left out. Times are not taken from the trajectory model. Omitted when the launch has no flight timeline.
*   **`orbit`:** `{name, apogee_km, perigee_km, inclination_deg}` from `mission.orbit`. Numeric fields are included only when Launch Library sends them. The rocket configuration's performance `apogee` is not the payload orbit and is not used.
*   **`landing`:** `{type, location_name, location_abbrev, location_successful_landings, location_attempted_landings, downrange_km}`. `type` is `ASDS`, `RTLS`, `expendable`, or the Launch Library abbrev when it is something else (for example an ocean splashdown). `downrange_km` is included when Launch Library publishes a range of at least 30 km, the same cutoff the globe uses so a pad offset is not drawn as a droneship range.

```text
GET /launch/6208f972-18ec-490f-bbe5-6f5c6cfcd48c/insights
```

---

### 15. Notification copy (Launch Buddy)

Short title and body for upcoming-launch alerts. The copy is the built-in template. This path does not call xAI. Past-launch narratives still use Grok.

*   **Endpoint:** `GET /notify/copy` or `POST /notify/copy`
*   **Events:** `t24h`, `t1h`, `t5m`, `scrub`
*   **Response fields:** `title`, `body`, `launch_id`, `event`, `cached`, `model`
*   **Also on the list:** each upcoming launch in `GET /launches` and `GET /launches_slim` carries `notify_copy.t24h`, `notify_copy.t1h`, and `notify_copy.t5m` with the same template `title` and `body`. The server's own countdown push alerts use that template too.
*   **Caching:** Template copy is cached for 6 hours, keyed by the launch fields that change the text. A cache hit is returned only when the stored title and body already match the current template.

---

## Interactive Dashboard

Access the root URL (`/`) in any web browser to view the **API Status Dashboard**.
*   **Tabbed Interface:** Switch between **Narratives**, **Launches**, and **Weather** views (Starbase, Vandy, Cape, Hawthorne, Bastrop).
*   **Real-time Monitoring:** Interactive sparkline charts for traffic and efficiency with selectable time ranges (1h, 24h, 7d).
*   **Live Metrics:** View live performance indicators like "Live Hits / Day" and system uptime.
*   **Detailed Launch Cards:** Click any launch to see comprehensive technical data, images, mission descriptions, and raw API responses.
*   **Refresh Schedule:** Visual countdown timers show exactly when each data category is scheduled to refresh.
*   **Manual Control:** Per-tab refresh buttons to bypass cache and fetch fresh data instantly.

---

## Usage Examples

### cURL
```bash
curl https://launch-narrative-api-dafccc521fb8.herokuapp.com/recent_launches_narratives
```

### JavaScript (Fetch API)
```javascript
fetch('https://launch-narrative-api-dafccc521fb8.herokuapp.com/recent_launches_narratives')
  .then(response => response.json())
  .then(data => console.log(data.descriptions));
```

### Python (Requests)
```python
import requests

url = "https://launch-narrative-api-dafccc521fb8.herokuapp.com/recent_launches_narratives"
response = requests.get(url)
launches = response.json().get("descriptions", [])

for launch in launches:
    print(launch)
```

---

## Data Refresh Policy
The API utilizes a **Timer-Based Refresh Strategy** to ensure stability and speed:
1.  **Background Refresh:** A dedicated worker thread in the backend automatically refreshes the cache for Narratives (15m), Launches (10m), Weather (2m for high-frequency wind), and Starlink / stations GP (1h). `/launches` and `/launches_slim` stay on this 10-minute list cadence.
2.  **Hot raw (opt-in):** `GET /launch_raw/{id}?hot=1` refreshes **only the current/next launch** from Launch Library on a ~20s stale-while-revalidate TTL (single-flight per id). This is not a full-list refresh. Other ids, and `/launch_raw/{id}` without `hot`, keep the long-lived side store.
3.  **Manual Force:** Users can trigger an immediate refresh via the dashboard buttons or by appending `?force=true` to API requests.
4.  **Incremental History:** Previous launch data is never fully replaced; new launches are appended to the existing historical cache to preserve a continuous record.
5.  **Starship tracker:** `/starship/tracker` and `/starship/closures` are served from memory. A background poller owns the SpaceX, hobby, FAA, and NGA requests. Phones do not wait on those hosts.
6.  **Satellite GP:** `/satellites/gp`, `/satellites/starlink`, and `/satellites/meta` are a CelesTrak proxy with a 1-hour freshness window. A stale Starlink catalog is returned immediately (gzip when the client accepts it) and refreshed in the background, so a cold dyno does not rebuild the catalog on the request. `/satellites/deployed` unions every launched Starship V3 flight (SATCAT join, then SpaceX public ephemerides), each with its own last-good cache. Element sets are GP/TLE; globe dots are SGP4 predictions, not live positions. An empty deployed list means no launched V3 flight had plottable sats or a last good copy.

---

## License
MIT

---

## Raw weather grids

Compact numerical weather for the app's own overlays. NOAA publishes each field for the whole country (radar about 2 MB a frame, an RTMA field about 6 MB); these routes send the area around one place as an 8-bit PNG whose grey levels are values, not colours. The `X-Wx-Encoding` header says how to read a level, and `X-Wx-Valid` is the data's time. Frames are fetched from NOAA on demand, so nothing is fetched while nobody asks. The encoded pieces and the newest frame's description are shared through Redis, so one process checks NOAA at a time and most processes never download a frame. Each route answers `If-None-Match` with 304.

*   `GET /wx/radar?lat=&lon=&span=10&step=1`: MRMS base reflectivity, 0.01 degree, about every 2 minutes. `span` is the box in degrees (2 to 20). 404 outside the mosaic.
*   `GET /wx/mrms/{name}?lat=&lon=&span=10&step=1`: the same for `radar`, `rain` (rate, mm/h), `echotop18`, `echotop50` (km) and `vil` (kg/m2), each with its own `X-Wx-Encoding`. A process keeps the values of two products at a time; pieces already cut stay cached.
*   `GET /wx/field/{name}?lat=&lon=&span=10`: `shear` (HRRR 1 hour forecast, 0-6 km, knots), `gust` and `cloud` (RTMA Rapid Update analysis every 15 minutes, knots and percent). Values stay on NOAA's Lambert grid, described in the headers, with the first row at the southern edge; `X-Wx-I0` and `X-Wx-J0` place a cropped piece in the whole grid. Without `lat` and `lon` the whole grid is sent.
*   `X-Wx-Refreshing: 1` means a newer frame was being fetched when the answer was sent; asking again a few seconds later with `If-None-Match` gets it, or a 304.
*   503 means NOAA could not be read or the data is too old; the app then reads NOAA directly.
