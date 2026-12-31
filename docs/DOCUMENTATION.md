# Technical documentation: Smart Parking Monitoring

1. [Problem and goals](#1-problem-and-goals)
2. [Architecture](#2-architecture)
3. [Data](#3-data)
4. [Choices and reasons](#4-choices-and-reasons)
5. [How a slot is judged](#5-how-a-slot-is-judged)
6. [Experiments and results](#6-experiments-and-results)
7. [Error analysis](#7-error-analysis)
8. [Limits](#8-limits)
9. [Possible improvements](#9-possible-improvements)
10. [Reproduce the results](#10-reproduce-the-results)

## 1. Problem and goals

Drivers and car park managers need to know which slots are free, how full the car park is and how long cars stay. A sensor in every slot is one way to do this. This project uses one overhead camera instead.

| Requirement | How the application meets it |
|---|---|
| Load a video | Any video in `videos/`, chosen in Settings |
| Detect and track vehicles | YOLO11 finds the cars and ByteTrack keeps their IDs |
| Identify occupied slots | Each slot is free (green) or occupied (red) |
| Vehicle arrivals and departures | Recorded per slot: when a car takes it and when it leaves |
| Statistics | Occupancy, parking times, graphs and saved history |
| User interface | Web dashboard with four pages |
| Work on a new video | Trace the slots by hand; no code change or training |

Arrivals and departures are counted **per slot**. The application does not count cars passing through the car park's gate.

## 2. Architecture

```mermaid
flowchart LR
    V[Video] --> D[Detection<br>YOLO11n]
    D --> T[Tracking<br>ByteTrack]
    S[Slot map<br>JSON file] --> O[Slot logic<br>free or occupied]
    T --> O
    O --> P[Annotated picture]
    O --> E[Events and numbers]
    P --> W[Web dashboard]
    E --> W
    E --> B[(SQLite database)]
    B --> W
```

| Part | File | Technology |
|---|---|---|
| Detection | `utils/cars.py`, `utils/duplicates.py` | Ultralytics YOLO, PyTorch |
| Tracking | `utils/tracking.py` | ByteTrack |
| Slot map | `utils/slots.py`, `utils/select_slot_points.py` | OpenCV, JSON |
| Processing of each frame | `utils/pipeline.py` | OpenCV |
| Web server | `phase_3/full_dashboard.py` | FastAPI |
| Web page | `phase_3/web/full_dashboard/` | HTML, CSS, JavaScript |
| Storage | `utils/database.py` | SQLite |

One background thread processes the video. The web server sends the newest picture and numbers to the browser, so opening more browser pages does not run the detection again.

## 3. Data

### Videos

All are 1280 x 720 and filmed from above.

| Video | Frames | Frames per second | Notes |
|---|---|---|---|
| `SampleVid1.mp4` | 645 | 30 | Main video, with 272 slots mapped. Footage is sped up |
| `TrainingVid1.mp4` | 396 | 30 | Cars parked at an angle. The camera moves |
| `TrainingVid2.mp4` | 527 | 30 | The camera moves clearly |
| `TrainingVid3.mp4` | 373 | 24 | About 240 cars, nearly all parked sideways |

The videos were found on YouTube.

### Labels

Every 20th frame of the four videos was used, giving **96 pictures and 11,102 labelled cars**. There is one class: `car`.

| Set | Pictures | Labelled cars |
|---|---|---|
| Training | 77 | 9,160 |
| Validation | 19 | 1,942 |

The project contains tools for each labelling step: automatic first labels (`tools/build_car_dataset.py`), new labels proposed by the trained model (`tools/relabel_with_model.py`) and correction by hand (`tools/review_car_labels.py`).

There are two weaknesses:

- **There is no separate test set.** Training and validation pictures come from the same videos, so the validation scores are optimistic.
- **Many sideways cars are not labelled**, especially in `TrainingVid3`. Section 6 shows the effect.

## 4. Choices and reasons

### Why train a model?

Ready-made YOLO models learned mostly from pictures taken at street level. From above, a car looks like a small rectangle, and they miss almost all of them: YOLO11n finds 0.8% of the labelled cars and the larger YOLO11s finds 0.9%. Fine-tuning was therefore necessary.

### Why YOLO11n?

It is the smallest YOLO11 model, which suits a normal laptop. The larger YOLO11s was no better before training, so size was not the problem: the viewpoint was.

| Training setting | Value |
|---|---|
| Starting model | `yolo11n.pt` |
| Epochs | 60 |
| Picture size | 1280 |
| Batch | 8 |
| Optimizer | AdamW, learning rate 0.002 |
| Computer | Google Colab, T4 GPU |
| Training time | About 5.5 minutes |

The scores stored in the model file after training are precision 93.5%, recall 96.8%, mAP50 95.6% and mAP50-95 82.5%.

### Why look at each frame twice?

The model misses many cars parked sideways because few of them were labelled. The program therefore also shows it the frame **turned by 90 degrees**, where those cars stand upright, and merges both results. This costs some speed but needs no new training.

### Why ByteTrack?

ByteTrack predicts where each car should be next and matches that with the new boxes, using position and size. It needs no second neural network, unlike trackers that compare what the cars look like. It also comes with Ultralytics. From above, many cars look alike, so comparing their appearance would help less.

No other tracker was measured. Six ByteTrack settings were compared on the sped-up `SampleVid1`, but none kept the IDs of its moving cars reliably.

### Why trace the slots by hand?

The camera does not move, so the slots only need to be drawn once. This takes four clicks per slot and works even when the painted lines are hidden or worn.

## 5. How a slot is judged

1. The centre of each car's box is calculated.
2. If a centre is inside a slot, there is a car in that slot.
3. The slot turns red after a car has been seen there for **0.7 seconds**, so a car driving past does not trigger it.
4. It turns green again after being empty for just over **1 second**, so a short detection miss does not trigger it.
5. Each change is added to the activity log. When a visit ends, its duration is saved in the database.

Both waiting times can be changed in Settings. A car that is missed keeps its ID if it is found again in about 3 seconds.

## 6. Experiments and results

These numbers come from `tools/evaluate.py`, with confidence 0.25 and picture size 1280.

- **Precision:** of the boxes the program drew, how many match a labelled car.
- **Recall:** of the labelled cars, how many the program found.
- A box matches when it overlaps the label by at least 50% (IoU of 0.5 or more).

### Detection

| Method | Boxes found | Precision | Recall |
|---|---|---|---|
| Ready-made YOLO11n (baseline) | 19 | 78.9% | 0.8% |
| Ready-made YOLO11s | 18 | 100% | 0.9% |
| Our model, one look | 2,048 | 92.5% | 97.6% |
| **Our model, two looks (used)** | 2,602 | 72.1% | 96.7% |

The two-look method seems worse because its precision is lower. The results per video show why:

| Video | Labelled cars | One look: found | One look: precision | Two looks: found | Two looks: precision | Two looks: recall |
|---|---|---|---|---|---|---|
| SampleVid1 | 1,251 | 1,284 | 94.2% | 1,307 | 91.0% | 95.1% |
| TrainingVid1 | 338 | 343 | 98.0% | 355 | 94.9% | 99.7% |
| TrainingVid2 | 333 | 390 | 84.6% | 470 | 70.2% | 99.1% |
| TrainingVid3 | 20 | 31 | 64.5% | 470 | **4.3%** | 100% |

In `TrainingVid3`, only 20 cars are labelled in two pictures that each show more than 200. The picture below compares the boxes with the labels: **green** boxes match a label, **orange** ones do not. Nearly every orange box is a real car that nobody labelled.

![Most orange boxes are real cars without a label](images/TrainingVid3_labels_vs_found.jpg)

So the low precision there mostly measures missing labels, not false detections. The second look is kept because it finds these cars. It has a small cost on `SampleVid1`, where recall drops from 96.6% to 95.1%. The true precision cannot be known until the missing cars are labelled.

### Slot occupancy

For the 5 validation pictures of `SampleVid1`, each of the 272 slots was compared with the labelled cars.

| Slot checks | Right colour | Wrongly red | Wrongly green |
|---|---|---|---|
| 1,360 | **96.5%** | 41 | 7 |

This test uses single pictures, so the waiting times play no part in it.

### Tracking

The test counts the IDs present at frame 30 that are still present at frame 120, which is 3 to 4 seconds later.

| Video | IDs kept | Percentage |
|---|---|---|
| SampleVid1 | 241 of 248 | 97.2% |
| TrainingVid1 | 59 of 59 | 100% |
| TrainingVid2 | 53 of 55 | 96.4% |
| TrainingVid3 | 237 of 238 | 99.6% |

Most of these cars are parked, which is the easy case. The test also cannot tell if two cars swapped IDs. Measuring that would need videos in which every car's identity is labelled.

Driving cars were checked separately, at picture size 960. In the normal-speed videos some kept one ID for a whole 200-frame test. In `SampleVid1`, moving cars often change ID because the footage is sped up.

### Speed

Measured on a laptop with an NVIDIA RTX 3050, for detection, tracking and drawing.

| Video | Speed |
|---|---|
| SampleVid1 (about 255 cars, 272 slots) | 3 to 4 frames per second |
| TrainingVid1 (about 60 cars, no slots traced) | 11 to 13 frames per second |

Speed depends more on the number of cars and slots than on the picture size. When processing is slower than the video, the video plays in slow motion; no frames are skipped.

### New video

No result on a new video is reported here.

## 7. Error analysis

![Wrong and correct extra detections](images/TrainingVid2_labels_vs_found.jpg)

In this picture 12 boxes are orange. Eight are on real cars without a label. The other four are mistakes: two "20" road markings, a motorbike and part of a roof.

| Error | Cause | What helps |
|---|---|---|
| Road markings, roofs or shadows seen as cars | They are car-sized rectangles from above | Higher confidence, or size 960 |
| Large van or truck missed | Probably rare in the training pictures | More labelled examples |
| Wrong slot colour | The car's centre falls just outside its slot, or in the next one | Trace the slot around where cars really park |
| Moving car gets a new ID | It jumps too far between two frames | Use a normal-speed video |

## 8. Limits

- The camera must be still and look straight down. The slot map does not follow a moving camera.
- Slots must be traced by hand for each new video.
- Cars are not counted at the entrance and exit of the car park, only per slot.
- IDs appear on the video but are not saved in the database. They restart at 1 when the video restarts.
- When a video ends or is restarted, cars that are still parked are recorded as having left.
- Parking time is measured in **video time**. The start and end times in the database use the computer's clock, so they are only approximate when processing is slower than the video.
- Night, rain and snow were not tested.
- The dashboard has no password. Use it on a trusted network.

**Privacy:** the program does not read number plates or recognise faces. It saves only slot names, times and counts. The **Snapshot** button downloads a picture, so take care when sharing it.

## 9. Possible improvements

1. Label the missing sideways cars and train again. One look per frame could then be enough, which would be faster.
2. Keep one whole video out of training and use it as a real test set.
3. Add a line at the entrance and exit, and count the IDs that cross it.
4. Save the car ID with each visit.

## 10. Reproduce the results

Install the project as described in the [README](../README.md#install), then run from the project folder:

```
venv\Scripts\python tools\evaluate.py detection
venv\Scripts\python tools\evaluate.py slots
venv\Scripts\python tools\evaluate.py tracking
```

Two quick checks of the code print `OK` when they pass:

```
venv\Scripts\python -m utils.cars
venv\Scripts\python -m utils.tracking
```

The results above used Python 3.13.4, Ultralytics 8.4.265, PyTorch 2.14.1 and OpenCV 5.1.0. Other versions can give slightly different numbers.

To train again, open `train_overhead_car_colab.ipynb` in Google Colab with a T4 GPU and upload `overhead_car_dataset.zip`.

**Warning:** `tools/build_car_dataset.py` deletes the `dataset` folder and creates it again with automatic labels. Do not run it unless you want to lose the corrected labels.

### Sources

- [Ultralytics YOLO](https://docs.ultralytics.com/), for detection, training and the ByteTrack code.
- ByteTrack: Zhang et al., [*ByteTrack: Multi-Object Tracking by Associating Every Detection Box*](https://arxiv.org/abs/2110.06864), 2022.
