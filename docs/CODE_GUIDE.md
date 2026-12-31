# Code guide

This guide explains the project for someone who is new to image detection. You don't need to read every file: the five in [section 3](#3-the-five-files-that-matter) are the core.

1. [The idea in one minute](#1-the-idea-in-one-minute)
2. [Words to know](#2-words-to-know)
3. [The five files that matter](#3-the-five-files-that-matter)
4. [What happens to one frame](#4-what-happens-to-one-frame)
5. [How the web page gets its data](#5-how-the-web-page-gets-its-data)
6. [The three phases](#6-the-three-phases)
7. [The other files](#7-the-other-files)
8. [I want to change something](#8-i-want-to-change-something)
9. [Questions you may be asked](#9-questions-you-may-be-asked)

## 1. The idea in one minute

A video is a series of pictures called **frames**. For every frame, the program asks four questions:

1. **Where are the cars?** YOLO draws a box around each one.
2. **Which car is which?** ByteTrack gives each box an ID, such as `#7`.
3. **Which slots have a car in them?** The program checks whether the middle of a box is inside a slot.
4. **What changed?** If a slot became free or occupied, it is written down.

The result is drawn on the frame and sent to the web page.

## 2. Words to know

| Word | Meaning |
|---|---|
| **Frame** | One picture of the video |
| **Bounding box** | The rectangle around a car: left, top, right and bottom, in pixels |
| **Confidence** | How sure YOLO is that it found a car, from 0 to 1. We keep boxes of 0.25 or more |
| **Model** | The trained file that finds cars: `models/overhead_car_yolo11n.pt` |
| **Fine-tuning** | Training a ready-made model a bit more, on our own pictures |
| **Inference size** (`imgsz`) | The size the frame is resized to before YOLO looks at it |
| **Detection** | Finding the cars in one frame. It has no memory |
| **Tracking** | Linking the cars of one frame to those of the next. This is the memory |
| **Polygon** | A shape made of corner points. Each slot is one, with 4 corners when you trace it |
| **IoU** | How much two boxes overlap, from 0 (not at all) to 1 (the same box) |
| **FPS** | Frames per second |

In a picture, `x` goes from left to right, and `y` goes from **top to bottom**. The point (0, 0) is the top left corner. OpenCV writes colours as **(blue, green, red)**, so `(0, 0, 255)` is red.

## 3. The five files that matter

Read them in this order.

### `utils/cars.py`: find the cars

`detect_cars(model, frame, conf, imgsz)` takes a frame and returns a list of boxes.

It looks at the frame twice: once as it is and once turned by 90 degrees. Our model misses many cars parked sideways, but after turning the picture they stand upright.

```python
upright = model(frame, ...)[0].boxes
turned_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
turned = model(turned_frame, ...)[0].boxes
return remove_duplicates(list(upright) + turn_back(turned, frame.shape[:2]))
```

`turn_back()` moves the boxes of the turned picture back to their real place. Most cars are found by both looks, so `remove_duplicates()` (in `utils/duplicates.py`) then keeps only the most confident of any boxes that cover the same car.

The last part of the function is a backup for when our trained model is missing.

### `utils/tracking.py`: give each car an ID

- `new_tracker(fps)` creates an empty ByteTrack tracker. A new one is made each time a video starts, so IDs start again at 1.
- `track_cars(tracker, cars, frame)` returns one ID for each box, in the same order.

ByteTrack works like this:

1. It predicts where each known car should be now, from how it was moving.
2. It compares the predictions with the new boxes and links those that overlap best.
3. A box with no match becomes a new car, with a new ID once it is confirmed. Until then its ID is `None`.
4. A car that disappears is remembered for about 3 seconds (`REMEMBER_SECONDS`).

This is why sped-up videos are a problem: the car jumps so far that its new box doesn't overlap the prediction.

### `utils/slots.py`: the parking slots

A slot file is a list of names with their corner points:

```json
{
    "Slot 1": [[120, 80], [170, 80], [170, 160], [120, 160]]
}
```

- `slots_path(video)` finds the right file. `videos/MyVideo.mp4` uses `slots/MyVideo.mp4.json`. `SampleVid1` is the exception and uses `slots.json`.
- `load_slots(video)` reads it. If the video has not been traced, it returns no slots.
- `cars_in_slot(points, centers)` counts how many car centres are inside a slot.

`load_slots` returns two things: `slots`, used to decide if there is a car, and `slot_tops`, used only for drawing. For videos you trace yourself, both are the same.

### `utils/pipeline.py`: put it all together

This is the heart of the project. `run_pipeline(video_path, settings)` opens the video and goes through it frame by frame.

It ends each frame with `yield frame, info` instead of `return`. **`yield` hands over one result, waits, and then continues with the next frame.** That lets the web server show each frame as soon as it is ready.

- `frame` is the picture with the colours and text drawn on it.
- `info` has the same facts as numbers: occupied slots, free slots, cars, and details of each slot.

[Section 4](#4-what-happens-to-one-frame) goes through it step by step.

### `phase_3/full_dashboard.py`: the web server

It does two jobs at the same time:

- `process_video()` runs in the background (a **thread**). It takes frames from `run_pipeline` and keeps the newest one in `latest`.
- The functions marked `@app.get(...)` or `@app.post(...)` answer the browser. For example, `/stats` sends the newest numbers.

`note_events()` compares each slot with how it was before. When a slot changes, it adds a line to the activity log. When a car leaves, it also saves the visit in the database.

## 4. What happens to one frame

This follows the loop in `run_pipeline`.

| Step | Code | Result |
|---|---|---|
| 1. Read | `cap.read()` | The next frame. The loop stops when there are none left |
| 2. Detect | `detect_cars(...)` | A list of boxes |
| 3. Track | `track_cars(...)` | One ID per box |
| 4. Find the centre | `(x1 + x2) // 2, (y1 + y2) // 2` | One point per car |
| 5. In a slot? | `slot_mask[y, x]` | The slot's number, or 0 for a car outside every slot, which gets a blue box |
| 6. Count frames | `present_frames`, `empty_frames` | How long each slot has had a car, or been empty |
| 7. Decide | `present_frames[name] >= occupy_frames` | Red or green |
| 8. Draw | `cv2.fillPoly`, `cv2.putText` | Colours, IDs and timers on the frame |
| 9. Hand over | `yield frame, info` | The web server shows the frame |

**What is `slot_mask`?** It is a hidden picture, the same size as the video, where each pixel holds a slot number. To find a car's slot, the program reads one pixel.

**Why count frames?** A car driving past may cross a slot for a moment, and YOLO may miss a parked car for a moment. Waiting avoids both mistakes. At 30 frames per second, 0.7 seconds is 21 frames:

```
Car in slot    frame 1 ... 20    still green
               frame 21          turns red, the timer starts
Car leaves     next 30 frames    still red (it may only be a missed detection)
               31st frame        turns green, the visit is saved
```

## 5. How the web page gets its data

The page has three files in `phase_3/web/full_dashboard/`: `index.html` (content), `style.css` (look) and `app.js` (behaviour).

```mermaid
sequenceDiagram
    participant T as Video thread
    participant S as Web server
    participant B as Browser
    T->>S: newest frame and numbers (latest)
    B->>S: GET /video
    S-->>B: one picture after another
    loop every second
        B->>S: GET /stats
        S-->>B: numbers as JSON
        B->>B: redraw cards, graphs, slot map
    end
    B->>S: POST /settings
    S->>T: used from the next frame
```

| Address | What it does |
|---|---|
| `/` | Sends the page |
| `/video` | Sends the live pictures |
| `/stats` | Sends the live numbers, asked for every second |
| `/visits`, `/history` | Read the database for the History page |
| `/settings` | Reads or saves the settings |
| `/restart` | Plays the video from the beginning |
| `/snapshot` | Downloads the current picture |
| `/events.csv` | Downloads the activity log |

The database, `parking.db`, has two tables:

- `visits`: one row for each finished stay (slot, start, end, seconds).
- `snapshots`: every 5 seconds, how many cars and occupied slots there were.

The program creates `parking.db` and `settings.json` itself. You can delete them while the dashboard is stopped to start fresh. That erases the saved history and settings.

## 6. The three phases

Each script adds one idea to the one before it.

| Script | What it adds |
|---|---|
| `phase_1/01_yolo_basics.py` | Runs ready-made YOLO, which fails on overhead cars |
| `phase_1/02_car_detection.py` | Uses our trained model |
| `phase_1/03_car_counting.py` | Counts the cars |
| `phase_1/04_capacity_readout.py` | Compares the count with the number of slots |
| `phase_2/05_slot_timer.py` | Checks each slot, adds the waiting times and timers, and saves a video |
| `phase_3/01_video_in_browser.py` | Shows the video in a browser, on port 8020, and **adds the car IDs** |
| `phase_3/full_dashboard.py` | The complete application, on port 8000 |

Both Phase 3 scripts use `run_pipeline`, so both have IDs. The earlier scripts don't have tracking.

**Green has two meanings.** In Phase 1 a green box means "a car was detected". In Phases 2 and 3 a green slot means "free".

Running `phase_2/05_slot_timer.py` replaces `videos/car_parking_output.mp4`.

## 7. The other files

| File | Use |
|---|---|
| `utils/select_slot_points.py` | Trace the slots of a video by clicking |
| `utils/select_slot_tops.py` | Redraw only the coloured outlines of `SampleVid1` |
| `utils/database.py` | Save and read visits and snapshots |
| `tools/evaluate.py` | Measure detection, slots and tracking |
| `tools/build_slot_grid.py` | Build the slot map of `SampleVid1` automatically. **Replaces the current map**, after making a backup |
| `tools/review_slots.py` | Edit the slots of `SampleVid1` |
| `tools/build_car_dataset.py` | Create the dataset from the videos. **Deletes the current `dataset` folder** |
| `tools/relabel_with_model.py` | Label the pictures again with our model. **Replaces the current labels** |
| `tools/review_car_labels.py` | Correct labels by hand |
| `tools/capture_guide.py`, `tools/build_guide_pages.py` | Make the pictures and pages of the older `guide/` |

## 8. I want to change something

| Change | Where |
|---|---|
| Confidence, size, waiting times or video | Settings page |
| The default settings | `DEFAULT_SETTINGS` in `utils/pipeline.py` |
| How long a lost car is remembered | `REMEMBER_SECONDS` in `utils/tracking.py` |
| When two boxes count as the same car | `MAX_OVERLAP` in `utils/duplicates.py` |
| How strong the red and green are | `TINT` in `utils/pipeline.py` |
| Colours on the video | The `(blue, green, red)` values in `utils/pipeline.py` |
| The look of the page | `phase_3/web/full_dashboard/style.css` |

Restart the program after changing a Python file. After changing the page, just reload it.

If the dashboard ignores a new default, it is because `settings.json` still holds your saved settings. Press **Reset to defaults**, then **Save changes**.

## 9. Questions you may be asked

**What is the difference between detection and tracking?**
Detection finds cars in one frame and forgets them. Tracking links them from frame to frame, so the same car keeps the same ID.

**Why not use ready-made YOLO?**
We measured it: it finds less than 1% of the labelled cars, because it learned from street-level pictures. Our model finds about 97%.

**Why ByteTrack?**
It is fast, needs no second neural network and comes with Ultralytics. It uses position and movement, which suits an overhead view where many cars look alike.

**What is the tracking used for?**
It shows which car is in which slot, and follows cars that are driving. The free or occupied decision itself uses the car's position and the waiting times, not the ID.

**How do you know a slot is occupied?**
The centre of a car's box has been inside the slot for at least 0.7 seconds.

**Why use the centre and not the whole box?**
Boxes of neighbouring cars often touch two slots. A centre is normally in only one.

**Does it work on another car park?**
Yes, if the camera is above and doesn't move. You trace the slots first, and the code and model stay the same. Accuracy may be lower than on our videos.

**Why is the precision only 72%?**
Many real cars in the validation pictures were never labelled, so finding them counts as a mistake. [The documentation](DOCUMENTATION.md#6-experiments-and-results) shows this in a picture. There are also some truly false detections, such as road markings.

**What is the weakest point of the evaluation?**
Training and validation pictures come from the same videos. A fair test needs a video the model has never seen.

**Do you detect entries and exits?**
Yes, per slot: the log records when a car takes a slot and when it leaves. We don't count cars at the car park's gate.
