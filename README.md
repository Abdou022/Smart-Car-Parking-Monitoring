# Smart Car Parking Monitoring

This application watches a car park from above. It finds the cars in a video, gives each one an ID that follows it, and shows which parking slots are free or occupied in a live web dashboard.


![Slots in red and green, with an ID on every car](docs/images/slots_and_ids.jpg)

| On the video   | Meaning                                                                      |
| -------------- | ---------------------------------------------------------------------------- |
| **Green** slot | Free                                                                         |
| **Red** slot   | Occupied. Shows the car's ID and how long the slot has been taken            |
| **Blue** box   | A detected car that is not in a traced slot, for example one driving through |

## What it does

- Detects cars with a YOLO11 model trained on overhead views.
- Tracks each car with ByteTrack, so it keeps its ID while it moves.
- Decides whether each slot is free or occupied, and times how long it has been taken.
- Records when a car takes a slot and when it leaves.
- Shows live numbers, graphs, a slot map, an activity log and saved history.
- Works on a new video after you trace its slots by hand. No code change or training is needed.

## Install

You need Python 3 (tested with 3.13) and an internet connection. An NVIDIA graphics card is optional but makes it faster.

```
git clone https://github.com/Abdou022/Smart-Car-Parking-Monitoring.git
cd Smart-Car-Parking-Monitoring
```

- **Windows:** double-click `setup.bat`.
- **Linux or macOS:** run `bash setup.sh`.

The script creates a `venv` folder and installs everything there. With an NVIDIA card it also downloads about 2.6 GB.

## Run the dashboard

Run every command from the project folder. On Linux or macOS, write `venv/bin/python` instead of `venv\Scripts\python`, and `/` instead of `\`.

```
venv\Scripts\python phase_3\full_dashboard.py
```

Open <http://localhost:8000>. Press Ctrl + C in the terminal to stop it.

The dashboard has no password, and other devices on the same network can open it. Use it only on a network you trust.

## Use your own video

The video must be filmed **from above**, with a **camera that does not move**, at **normal speed** (not a time-lapse).

1. Copy the video into the `videos` folder.
2. Trace its slots:

   ```
   venv\Scripts\python utils\select_slot_points.py MyVideo.mp4
   ```

3. Click the 4 corners of a slot, going around it. The fourth click finishes the slot. Repeat for each slot.
4. Press **S** to save.
5. In the dashboard, open **Settings**, choose the video and press **Save changes**. If it is already playing, press **Restart video** on the Live Lot page.

| Key | Action                                          |
| --- | ----------------------------------------------- |
| U   | Undo the last corner, or the last finished slot |
| C   | Clear everything                                |
| S   | Save and close                                  |
| Q   | Close without saving                            |

If shadows or road markings are detected as cars, try **Inference size 960** and **confidence 0.4** in Settings.

## Results

Measured on the 19 validation pictures and the 4 videos in this repository.

| Measurement                                     | Result                                |
| ----------------------------------------------- | ------------------------------------- |
| Ready-made YOLO11n, labelled cars found         | 0.8%                                  |
| Our model, labelled cars found                  | 96.7%                                 |
| Slots of `SampleVid1` shown in the right colour | 96.5% of 1,360 checks                 |
| Car IDs still present after 90 frames           | 96.4% to 100%, depending on the video |

The validation pictures come from the same videos as the training pictures, so expect lower results on a new car park. [The documentation](docs/DOCUMENTATION.md#6-experiments-and-results) has the full results, including precision, and explains how to read them.

To measure again:

```
venv\Scripts\python tools\evaluate.py detection
venv\Scripts\python tools\evaluate.py slots
venv\Scripts\python tools\evaluate.py tracking
```

## Project folders

| Folder or file                   | Content                                                                   |
| -------------------------------- | ------------------------------------------------------------------------- |
| `phase_1/`                       | First steps: detect and count cars                                        |
| `phase_2/`                       | Slot colours and timers in a window                                       |
| `phase_3/`                       | The web dashboard, which is the final application                         |
| `utils/`                         | Code shared by the phases: detection, tracking, slots, database           |
| `tools/`                         | Scripts for the dataset, the slot map and the evaluation                  |
| `models/`                        | Our trained model and the ready-made YOLO models                          |
| `dataset/`                       | Labelled training and validation pictures                                 |
| `videos/`                        | Input videos                                                              |
| `slots.json`, `slot_tops.json`   | Slot map of `SampleVid1`                                                  |
| `slots/`                         | Slot maps of other videos, created when you trace one                     |
| `train_overhead_car_colab.ipynb` | Notebook that trained the model                                           |
| `guide/`, `PLAN.md`              | Earlier step-by-step guide and plan. Some numbers in them are out of date |

## Documentation

- [Technical documentation](docs/DOCUMENTATION.md): the problem, architecture, data, choices, experiments and limits.
- [Code guide](docs/CODE_GUIDE.md): the code explained step by step for a beginner.
