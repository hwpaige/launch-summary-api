"""Heroku web entry. Installs the push routes on the FastAPI app.

``uvicorn app:app`` would skip the push workers. This module is the Procfile
target so token registration, the Live Activity end-push loop and the
countdown alert loop start with the dyno.
"""

import app as app_module
import launch_alert_push
import launch_change_push
import live_activity_push
import t0_accuracy

live_activity_push.install(app_module.app)
launch_alert_push.install(app_module.app)
t0_accuracy.install(app_module.app)
try:
    # Optional: a failure here (a missing wheel, say) must not stop the launch API.
    import raw_weather

    raw_weather.install(
        app_module.app,
        redis_client=app_module.r,
        has_room=getattr(app_module, "_redis_has_room", None),
    )
except Exception as e:  # pragma: no cover - only on a broken deploy
    print(f"raw weather routes not installed: {e}")
if getattr(app_module, "_background_enabled", False):
    live_activity_push.start_worker()
    launch_alert_push.start_worker()
    launch_change_push.start_worker()
    t0_accuracy.start_worker()

app = app_module.app
