"""HTTP API and dashboard for the live replay. Run with `scout serve`."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import DEFAULT_ROOT, load
from .live import Live

WEB = Path(__file__).parent / "web"


class Clock(BaseModel):
    action: str = Field(pattern="^(step|play|pause|reset|seek)$")
    day: int | None = None
    days: int = Field(default=1, ge=1, le=30)
    seconds_per_day: float = Field(default=1.5, ge=0.2, le=30)


def create_app(root: str | Path = DEFAULT_ROOT, live: Live | None = None) -> FastAPI:
    state: dict = {"live": live, "playing": False, "seconds": 1.5, "version": 0}
    changed = asyncio.Event()

    async def player():
        while True:
            await asyncio.sleep(state["seconds"])
            lv: Live = state["live"]
            if state["playing"]:
                before = lv.day
                lv.step()
                if lv.day == before:
                    state["playing"] = False
                state["version"] += 1
                changed.set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["live"] is None:
            state["live"] = Live(load(root))
        task = asyncio.create_task(player())
        yield
        task.cancel()

    app = FastAPI(title="SCOUT", version="0.1.0", lifespan=lifespan)

    def snapshot() -> dict:
        s = state["live"].state()
        s["playing"] = state["playing"]
        s["seconds_per_day"] = state["seconds"]
        return s

    @app.get("/api/health")
    def health():
        lv: Live = state["live"]
        return {"ok": True, "date": str(lv.date.date()), "skus_scored": len(lv.history[lv.day])}

    @app.get("/api/state")
    def get_state():
        return snapshot()

    @app.get("/api/skus/{sku}")
    def get_sku(sku: str):
        try:
            return state["live"].sku_history(sku)
        except KeyError:
            raise HTTPException(404, f"unknown SKU {sku}") from None

    @app.get("/api/plants/{plant}")
    def get_plant(plant: int):
        for p in snapshot()["plants"]:
            if p["plant"] == plant:
                return p
        raise HTTPException(404, f"plant {plant} has no SKUs scored today")

    @app.get("/api/retrains")
    def retrains():
        return state["live"].retrains

    @app.post("/api/clock")
    def clock(c: Clock):
        lv: Live = state["live"]
        state["seconds"] = c.seconds_per_day
        if c.action == "step":
            lv.step(c.days)
        elif c.action == "play":
            state["playing"] = True
        elif c.action == "pause":
            state["playing"] = False
        elif c.action == "reset":
            state["playing"] = False
            lv.reset()
        elif c.action == "seek":
            if c.day is None:
                raise HTTPException(422, "seek needs a day")
            lv.seek(c.day)
        state["version"] += 1
        changed.set()
        return snapshot()

    @app.get("/api/stream")
    async def stream():
        """Server-sent events: the full state each time the clock moves."""
        async def gen():
            seen = -1
            while True:
                if state["version"] != seen:
                    seen = state["version"]
                    yield f"data: {json.dumps(snapshot())}\n\n"
                changed.clear()
                try:
                    await asyncio.wait_for(changed.wait(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
