from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException

from .config import Settings
from .service import EventService, build_services


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(title="Group Judgment Agent", version="0.1.0")
    resolved_settings = settings or Settings.from_env()
    event_service = EventService(build_services(resolved_settings))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/onebot/v11/events")
    async def receive_event(
        event: dict,
        authorization: str | None = Header(default=None),
        x_bridge_token: str | None = Header(default=None),
    ) -> dict:
        _validate_token(resolved_settings.bridge_access_token, authorization, x_bridge_token)
        return await event_service.process_event(event)

    return app


def _validate_token(expected: str, authorization: str | None, x_bridge_token: str | None) -> None:
    if not expected:
        return
    if authorization == f"Bearer {expected}" or x_bridge_token == expected:
        return
    raise HTTPException(status_code=401, detail="invalid bridge token")


app = create_app()
