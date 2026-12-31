import sys
sys.path.append(".")  # so Python can find the utils folder in the project root

import json
import os
import socket
import threading
import time
from collections import deque

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from utils import database
from utils.pipeline import DEFAULT_SETTINGS, run_pipeline

VIDEOS_FOLDER = "videos"
WEB_FOLDER = "phase_3/web/full_dashboard"  # index.html, style.css and app.js live here
SETTINGS_PATH = "settings.json"       # created the first time settings are saved
PORT = 8000
HISTORY_SECONDS = 300  # the Analytics graphs show the last 5 minutes
SNAPSHOT_SECONDS = 5   # how often we write down how busy the lot is

app = FastAPI()


@app.middleware("http")
async def never_cache(request, call_next):
    # Tell the browser not to keep old copies of anything. Without this it can go on using
    # an old app.js or style.css after the file was changed, and new buttons do nothing.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


# ---------------------------------------------------------------- settings

class Settings(BaseModel):
    # Every setting with the range it is allowed to have. FastAPI checks these for us
    # and refuses a save that is outside the range.
    video: str
    jpeg_quality: int = Field(ge=30, le=95)
    confidence: float = Field(ge=0.05, le=0.9)
    imgsz: int = Field(ge=320, le=1920)
    occupy_seconds: float = Field(ge=0, le=60)
    free_seconds: float = Field(ge=0, le=60)


def list_videos():
    return sorted(name for name in os.listdir(VIDEOS_FOLDER) if name.lower().endswith((".mp4", ".avi", ".mov", ".mkv")))


def default_settings():
    return {"video": "SampleVid1.mp4", "jpeg_quality": 80, **DEFAULT_SETTINGS}


# Start from the defaults, then apply what was saved last time (if anything).
settings = default_settings()
if os.path.exists(SETTINGS_PATH):
    with open(SETTINGS_PATH) as f:
        settings.update(json.load(f))


# ---------------------------------------------------------------- video thread

# Shared between the video thread (writes) and the web server (reads).
#   restart = set to True by the Restart button; the video thread then starts the video from the beginning
latest = {"jpeg": None, "number": 0, "info": None, "processing_fps": 0, "restart": False}
history = deque(maxlen=HISTORY_SECONDS)  # one entry per second: time, cars, occupied slots
events = deque(maxlen=500)               # what happened: slot occupied, slot freed
server_started = time.time()


def note_events(info, visits):
    # Compares every slot with what we knew about it a moment ago and writes down what changed.
    # `visits` remembers the slots that are occupied right now: slot name -> cars and time parked.
    # A finished visit also goes into the database, so it is still there after a restart.
    for name, slot in info["slots"].items():
        if slot["occupied"]:
            if name not in visits:
                events.append({"time": int(time.time()), "slot": name, "type": "occupied",
                               "cars": slot["cars"], "seconds": 0})
            visits[name] = {"cars": slot["cars"], "seconds": slot["seconds"]}
        elif not slot["occupied"] and name in visits:
            visit = visits.pop(name)
            events.append({"time": int(time.time()), "slot": name, "type": "left",
                           "cars": visit["cars"], "seconds": visit["seconds"]})
            database.save_visit(name, visit["seconds"])


def process_video():
    # Runs in the background for as long as the server is running.
    # When the video ends, another video is chosen in the settings, or Restart is pressed, it starts again.
    while True:
        latest["restart"] = False
        video = settings["video"]
        started = time.time()
        last_second = int(started)
        frames_this_second = 0
        last_snapshot = started
        visits = {}  # starts empty every time the video starts again

        for frame_count, (frame, info) in enumerate(run_pipeline(f"{VIDEOS_FOLDER}/{video}", settings), start=1):
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings["jpeg_quality"]])
            latest["jpeg"] = jpeg.tobytes()
            latest["info"] = info
            latest["number"] += 1
            frames_this_second += 1
            note_events(info, visits)

            # Every few seconds: write down in the database how busy the lot is.
            if time.time() - last_snapshot >= SNAPSHOT_SECONDS:
                database.save_snapshot(info["occupied_slots"], info["cars"])
                last_snapshot = time.time()

            # Once a second: note the numbers for the graphs, and how many frames we managed.
            now = time.time()
            if int(now) != last_second:
                history.append({"time": int(now), "cars": info["cars"], "occupied": info["occupied_slots"]})
                latest["processing_fps"] = frames_this_second
                frames_this_second = 0
                last_second = int(now)

            if settings["video"] != video or latest["restart"]:
                break  # a different video was chosen, or Restart was pressed

            # If the computer is faster than the video, wait so the video plays at its normal speed.
            ahead = frame_count / info["fps"] - (time.time() - started)
            if ahead > 0:
                time.sleep(ahead)

        # The video is over (or was restarted, or another one was chosen). Cars still parked end their
        # visit here, otherwise their visits would never be saved.
        for name, visit in visits.items():
            events.append({"time": int(time.time()), "slot": name, "type": "left",
                           "cars": visit["cars"], "seconds": visit["seconds"]})
            database.save_visit(name, visit["seconds"])


def video_frames():
    # Sends the newest frame to one browser, again and again, for as long as the page is open.
    sent = 0
    while True:
        if latest["number"] == sent:
            time.sleep(0.005)  # no new frame yet
            continue
        sent = latest["number"]
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest["jpeg"] + b"\r\n"


def local_address():
    # The address of this computer on the Wi-Fi, so other devices know what to open.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # nothing is sent, this only picks the right network card
        return s.getsockname()[0]
    except OSError:
        return "localhost"
    finally:
        s.close()


# ---------------------------------------------------------------- web addresses

@app.get("/")
def page():
    return FileResponse(f"{WEB_FOLDER}/index.html", headers={"Cache-Control": "no-store"})  # always send the newest page


@app.get("/video")
def video():
    return StreamingResponse(video_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    # The page asks for this once a second and redraws its numbers and graphs.
    if latest["info"] is None:
        return {"ready": False}
    return {
        "ready": True,
        **latest["info"],
        "processing_fps": latest["processing_fps"],
        "history": list(history),
        "history_seconds": HISTORY_SECONDS,
        "events": list(events)[-50:][::-1],  # the newest 50, newest first
        "uptime": int(time.time() - server_started),
        "video": settings["video"],
        "now": int(time.time()),
    }


@app.post("/restart")
def restart():
    # For testing: play the video from the beginning again. The video thread notices on its next frame.
    latest["restart"] = True
    return {"restarting": True}


@app.get("/visits")
def visits():
    # The newest finished visits and a summary per slot, read from the database.
    return {
        "visits": database.read_visits(50),
        "summary": database.read_slot_summary(),
        "saved": database.count_rows(),
    }


@app.get("/history")
def saved_history(minutes: int = 5):
    # How busy the lot was over the last `minutes` minutes (0 = everything saved).
    return {"minutes": minutes, "snapshots": database.read_snapshots(minutes)}


@app.get("/snapshot")
def snapshot():
    # The newest frame as a picture file the browser downloads.
    if latest["jpeg"] is None:
        raise HTTPException(status_code=503, detail="No frame yet.")
    name = time.strftime("snapshot-%Y%m%d-%H%M%S.jpg")
    return Response(latest["jpeg"], media_type="image/jpeg",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/events.csv")
def events_csv():
    # Everything in the activity log as a spreadsheet file.
    lines = ["time,slot,event,cars,seconds_parked"]
    for event in events:
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(event["time"]))
        lines.append(f'{when},{event["slot"]},{event["type"]},{event["cars"]},{event["seconds"]}')
    return Response("\n".join(lines) + "\n", media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="activity-log.csv"'})


@app.get("/settings")
def get_settings():
    return {
        "settings": settings,
        "defaults": default_settings(),
        "videos": list_videos(),
        "address": f"http://{local_address()}:{PORT}",
    }


@app.post("/settings")
def save_settings(new: Settings):
    if new.video not in list_videos():
        raise HTTPException(status_code=422, detail="That video is not in the videos folder.")
    # Keep draw flags from defaults / previous save; the settings form does not edit them.
    updated = new.model_dump()
    for key in ("draw_slots", "draw_labels"):
        if key in settings:
            updated[key] = settings[key]
        elif key in DEFAULT_SETTINGS:
            updated[key] = DEFAULT_SETTINGS[key]
    settings.update(updated)  # the video thread sees the change on its next frame
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
    return {"settings": settings}


# style.css and app.js are plain files, served as they are. The address has this step's name in it,
# so the browser never mixes them up with the files of another step it has seen before.
app.mount("/full_dashboard", StaticFiles(directory=WEB_FOLDER), name="static")


if __name__ == "__main__":
    database.create_tables()  # make sure the database file and its tables exist
    threading.Thread(target=process_video, daemon=True).start()

    print(f"\n  On this computer:      http://localhost:{PORT}")
    print(f"  On the same Wi-Fi:     http://{local_address()}:{PORT}")
    print(f"  Database file:         {database.DB_PATH}\n")

    # host="0.0.0.0" lets other devices on the network connect, not only this computer.
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning", timeout_graceful_shutdown=1)
