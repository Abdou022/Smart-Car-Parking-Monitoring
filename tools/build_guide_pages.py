# Build every guide HTML page from guide/metrics.json (and fixed course facts).
# Run after tools/capture_guide.py:
#   venv\Scripts\python tools\build_guide_pages.py

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "guide"
METRICS_PATH = GUIDE / "metrics.json"

COURSE = "Car Parking Analysis with YOLO"
ZOOM = """
<dialog class="zoom" id="zoom" aria-label="Picture, enlarged">
  <button type="button" class="zoom-close" id="zoom-close" aria-label="Close">×</button>
  <img id="zoom-image" src="" alt="">
  <p id="zoom-caption"></p>
</dialog>
<script src="guide.js"></script>
"""


def shell(title, data_page, body):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} – {COURSE}</title>
<link rel="stylesheet" href="style.css">
</head>
<body data-page="{data_page}">

<div class="layout">
  <nav class="contents" id="contents" aria-label="Contents"></nav>
  <main class="guide">
    <button type="button" class="menu-button" id="show-menu">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
      Menu
    </button>
{body}
  </main>
</div>
{ZOOM}
</body>
</html>
"""


def write(name, title, body):
    path = GUIDE / name
    path.write_text(shell(title, name, body), encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


def load_metrics():
    if not METRICS_PATH.exists():
        raise SystemExit(f"Missing {METRICS_PATH}. Run tools/capture_guide.py first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def main():
    m = load_metrics()
    d = m["dataset"]
    t = m["training"]
    s1, s2, s3, s4 = m["s1"], m["s2"], m["s3"], m["s4"]
    p2 = m.get("p2_hero", {})
    dup = m.get("p2_duplicates", {})
    acc = m.get("accuracy", {})
    samples = m.get("dataset_samples", [])
    slots = m["total_slots"]
    conf = s2.get("conf_table", {})

    # ---------- index ----------
    write("index.html", "Course map", f"""
    <section class="overview" id="overview">
      <p class="eyebrow">Course map</p>
      <h1>Car Parking Analysis</h1>
      <p class="lead">From an overhead parking-lot clip to a live browser dashboard that knows which stalls are taken, for how long.</p>
      <div class="map">
        <div class="box phase free">
          <div class="number">Phase 1</div>
          <div class="title"><a href="phase-1.html">Python basics</a></div>
          <ol>
            <li><a href="p1-1-yolo-basics.html">YOLO basics</a></li>
            <li><a href="p1-2-car-detection.html">Car detection</a></li>
            <li><a href="p1-3-car-counting.html">Car counting</a></li>
            <li><a href="p1-4-capacity-readout.html">Capacity readout</a></li>
          </ol>
        </div>
        <div class="between" aria-hidden="true">→</div>
        <div class="box phase paid">
          <div class="number">Phase 2</div>
          <div class="title"><a href="phase-2.html">Slot logic in Python</a></div>
          <ol>
            <li><a href="p2-5-slot-timer.html">Slot timer</a></li>
          </ol>
        </div>
        <div class="between" aria-hidden="true">→</div>
        <div class="box phase paid">
          <div class="number">Phase 3</div>
          <div class="title"><a href="phase-3.html">Browser dashboard</a></div>
          <ol>
            <li><a href="p3-1-video-in-browser.html">Video in browser</a></li>
            <li><a href="p3-4-full-dashboard.html">Full dashboard</a></li>
          </ol>
        </div>
      </div>
      <div class="map-legend"><span>Each step is the one before it plus one new idea.</span></div>
      <a class="box next" href="setup.html"><div><small>Before you start</small><b>Setup: install everything with one script</b></div><span class="go" aria-hidden="true">→</span></a>
      <a class="box next" href="overview.html"><div><small>Course at a glance</small><b>See every step with its result and its problem</b></div><span class="go" aria-hidden="true">→</span></a>
    </section>
""")

    # ---------- overview ----------
    write("overview.html", "Course at a glance", f"""
    <section class="road">
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span>At a glance</p>
      <p class="eyebrow">Course at a glance</p>
      <h1>Every step, its result, its problem</h1>
      <p class="lead">Each step gives a result you can see. Each result has a problem. The next step fixes it.</p>

      <div class="road-phase free"><span class="number">Phase 1</span><a class="title" href="phase-1.html">Python basics</a><span class="tag">4 steps</span></div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p1s1_detections.jpg" width="1280" height="720" alt="Default YOLO boxes on the overhead parking lot.">
        <div class="body"><span class="n">Step 1</span><a class="t" href="p1-1-yolo-basics.html">YOLO basics</a>
          <p class="learn">Point ready-made YOLO at SampleVid1.</p>
          <p class="get"><b>Result</b>{s1['objects']} labelled boxes — almost no real cars</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>Overhead cars are mis-labelled (or missed). The picture is useless.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p1s2_detections.jpg" width="1280" height="720" alt="Custom model car boxes on the same frame.">
        <div class="body"><span class="n">Step 2</span><a class="t" href="p1-2-car-detection.html">Car detection</a>
          <p class="learn">Train a one-class overhead car model and draw our own boxes.</p>
          <p class="get"><b>Result</b>{s2['custom_cars']} car boxes on the same frame</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>We can see the cars, but we have no number.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p1s3_count.jpg" width="1280" height="720" alt="Cars count panel on the video.">
        <div class="body"><span class="n">Step 3</span><a class="t" href="p1-3-car-counting.html">Car counting</a>
          <p class="learn">Turn the boxes into one live number.</p>
          <p class="get"><b>Result</b>“Cars: {s3['cars']}”</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>A car count does not say how full the lot is.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p1s4_capacity.jpg" width="1280" height="720" alt="Capacity panel comparing cars to slots.">
        <div class="body"><span class="n">Step 4</span><a class="t" href="p1-4-capacity-readout.html">Capacity readout</a>
          <p class="learn">Compare cars to the {slots} marked stalls.</p>
          <p class="get"><b>Result</b>“{s4['cars']} cars / {slots} slots, {s4['percent_full']:.0f}%”</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>It counts every car in the frame, not which stalls are taken.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>

      <div class="road-phase paid"><span class="number">Phase 2</span><a class="title" href="phase-2.html">Slot logic in Python</a><span class="tag">1 step</span></div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p2s5_timers.jpg" width="1280" height="720" alt="Red and green parking slots with timers.">
        <div class="body"><span class="n">Step 1</span><a class="t" href="p2-5-slot-timer.html">Slot timer</a>
          <p class="learn">Map stalls once, colour them, wait out flicker, show park time.</p>
          <p class="get"><b>Result</b>{p2.get('occupied', '?')} / {slots} occupied with live timers</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>It lives in one OpenCV window and forgets everything when it closes.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>

      <div class="road-phase paid"><span class="number">Phase 3</span><a class="title" href="phase-3.html">Browser dashboard</a><span class="tag">2 steps</span></div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p3s1_stream.jpg" width="1280" height="720" alt="Annotated lot stream for the browser.">
        <div class="body"><span class="n">Step 1</span><a class="t" href="p3-1-video-in-browser.html">Video in browser</a>
          <p class="learn">Stream the annotated lot as MJPEG through FastAPI.</p>
          <p class="get"><b>Result</b>The lot plays in any browser on the Wi-Fi</p></div>
      </div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="road-problem"><span class="kicker">Problem</span>A video alone is not a dashboard — no history, no settings, no log.</div>
      <div class="road-arrow" aria-hidden="true">↓</div>
      <div class="box road-card">
        <img src="images/p3s4_floor.jpg" width="1280" height="720" alt="Full dashboard live lot view.">
        <div class="body"><span class="n">Step 2</span><a class="t" href="p3-4-full-dashboard.html">Full dashboard</a>
          <p class="learn">Live Lot, Analytics, History and Settings in one app.</p>
          <p class="get"><b>Result</b>LotPulse on port 8000 with parking.db</p></div>
      </div>
    </section>
""")

    # ---------- setup ----------
    write("setup.html", "Setup", """
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span>Setup</p>
      <p class="eyebrow">Before you start</p>
      <h1>Setup</h1>
      <p class="lead">One script installs everything the course needs into its own folder. Run it once.</p>
      <ul class="chips">
        <li><b>Windows</b> setup.bat</li>
        <li><b>Linux and macOS</b> setup.sh</li>
        <li><b>Installs</b> requirements.txt</li>
        <li><b>Into</b> the venv folder</li>
      </ul>
      <div class="tiles">
        <div class="box tile hot"><b>1</b><span>script to run</span></div>
        <div class="box tile"><b>5</b><span>packages in requirements.txt</span></div>
        <div class="box tile"><b>1</b><span>folder the packages go into: venv</span></div>
        <div class="box tile"><b>2.6 GB</b><span>extra download if you have an NVIDIA GPU</span></div>
      </div>
      <h2 class="section">Pick your system</h2>
      <p class="hint">Both scripts do the same thing. Run the one for your computer from inside the course folder.</p>
      <div class="cards2">
        <div class="box switch"><div class="code-big">Windows</div><p class="what">Double-click setup.bat</p><pre><code>setup.bat</code></pre></div>
        <div class="box switch"><div class="code-big">Linux · macOS</div><p class="what">Run setup.sh</p><pre><code>bash setup.sh</code></pre></div>
      </div>
      <h2 class="section">What gets installed</h2>
      <div class="box table-wrap"><table>
        <thead><tr><th>Package</th><th>What it is for</th><th>First used in</th></tr></thead>
        <tbody>
          <tr><td class="mono">ultralytics</td><td>YOLO models and training</td><td>Phase 1 · Step 1</td></tr>
          <tr><td class="mono">opencv-python</td><td>Video, drawing, windows</td><td>Phase 1 · Step 1</td></tr>
          <tr><td class="mono">lap</td><td>Tracking helper used by Ultralytics</td><td>Phase 1</td></tr>
          <tr><td class="mono">fastapi</td><td>Web server for the dashboard</td><td>Phase 3</td></tr>
          <tr><td class="mono">uvicorn</td><td>Runs the FastAPI app</td><td>Phase 3</td></tr>
        </tbody>
      </table></div>
      <h2 class="section">Then open the guide</h2>
      <pre><code>python -m http.server 8090 --directory guide</code></pre>
      <p class="caption">Or use the <code>course-guide</code> entry in <code>.claude/launch.json</code>. Open <code>http://localhost:8090</code>.</p>
      <a class="box next" href="phase-1.html"><div><small>Start learning</small><b>Phase 1 · Python basics</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- phase cards ----------
    write("phase-1.html", "Phase 1", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span>Phase 1</p>
      <p class="eyebrow">Phase 1 of 3</p>
      <h1>Python basics</h1>
      <p class="lead">Get cars out of an overhead clip: detect them, count them, and compare the count to the lot size.</p>
      <div class="tiles">
        <div class="box tile"><b>4</b><span>steps</span></div>
        <div class="box tile hot"><b>{s2['custom_cars']}</b><span>cars on the hero frame</span></div>
        <div class="box tile"><b>{slots}</b><span>marked parking slots</span></div>
        <div class="box tile"><b>1</b><span>custom overhead model</span></div>
      </div>
      <div class="cards2">
        <a class="box step-card" href="p1-1-yolo-basics.html"><img src="images/p1s1_detections.jpg" width="1280" height="720" alt=""><div><b>1 · YOLO basics</b><span>You add: ready-made YOLO on SampleVid1.</span><span>You get: {s1['objects']} mis-labelled boxes.</span></div></a>
        <a class="box step-card" href="p1-2-car-detection.html"><img src="images/p1s2_detections.jpg" width="1280" height="720" alt=""><div><b>2 · Car detection</b><span>You add: a custom one-class car model.</span><span>You get: {s2['custom_cars']} car boxes.</span></div></a>
        <a class="box step-card" href="p1-3-car-counting.html"><img src="images/p1s3_count.jpg" width="1280" height="720" alt=""><div><b>3 · Car counting</b><span>You add: a live Cars: N panel.</span><span>You get: the count on every frame.</span></div></a>
        <a class="box step-card" href="p1-4-capacity-readout.html"><img src="images/p1s4_capacity.jpg" width="1280" height="720" alt=""><div><b>4 · Capacity readout</b><span>You add: cars vs {slots} slots + fill bar.</span><span>You get: a rough % full.</span></div></a>
      </div>
      <div class="problem"><div><span class="kicker">Where Phase 1 ends</span>
        <p class="headline">A car count still does not say which stalls are free.</p>
        <p class="fix">Phase 2 maps every stall once and colours it from the car centres.</p></div>
        <figure><img src="images/p1s4_problem.jpg" width="800" height="500" alt="Aisle cars inflate the capacity number."><figcaption>Aisle cars still count as “parked”.</figcaption></figure>
      </div>
      <a class="box next" href="p1-1-yolo-basics.html"><div><small>Start Phase 1</small><b>YOLO basics</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    write("phase-2.html", "Phase 2", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span>Phase 2</p>
      <p class="eyebrow">Phase 2 of 3</p>
      <h1>Slot logic in Python</h1>
      <p class="lead">Mark every stall once. Colour it red or green from car centres. Wait out flicker. Show how long each occupied stall has been taken.</p>
      <div class="tiles">
        <div class="box tile"><b>1</b><span>step (the finished Phase 2 script)</span></div>
        <div class="box tile hot"><b>{p2.get('occupied', '?')}</b><span>occupied on the hero frame</span></div>
        <div class="box tile"><b>{slots}</b><span>stalls in slots.json</span></div>
        <div class="box tile"><b>0.7 s</b><span>occupy wait</span></div>
      </div>
      <a class="box step-card" href="p2-5-slot-timer.html"><img src="images/p2s5_timers.jpg" width="1280" height="720" alt=""><div><b>Slot timer</b><span>You add: duplicates filter, slot polygons, hysteresis, visit timers, MP4 export.</span><span>You get: a live red/green lot with timers.</span></div></a>
      <div class="problem"><div><span class="kicker">Where Phase 2 ends</span>
        <p class="headline">It only lives in one OpenCV window on one computer.</p>
        <p class="fix">Phase 3 puts the same pipeline in a browser and remembers visits in SQLite.</p></div>
        <figure><img src="images/p2s5_problem.jpg" width="800" height="500" alt="OpenCV window only."><figcaption>Close the window and the history is gone.</figcaption></figure>
      </div>
      <a class="box next" href="p2-5-slot-timer.html"><div><small>Start Phase 2</small><b>Slot timer</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    write("phase-3.html", "Phase 3", """
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span>Phase 3</p>
      <p class="eyebrow">Phase 3 of 3</p>
      <h1>Browser dashboard</h1>
      <p class="lead">Stream the annotated lot to a browser, then wrap it in LotPulse: live numbers, history and settings.</p>
      <div class="tiles">
        <div class="box tile"><b>2</b><span>steps</span></div>
        <div class="box tile hot"><b>8000</b><span>dashboard port</span></div>
        <div class="box tile"><b>4</b><span>pages in LotPulse</span></div>
        <div class="box tile"><b>1</b><span>SQLite file: parking.db</span></div>
      </div>
      <div class="cards2">
        <a class="box step-card" href="p3-1-video-in-browser.html"><img src="images/p3s1_stream.jpg" width="1280" height="720" alt=""><div><b>1 · Video in browser</b><span>You add: FastAPI MJPEG stream.</span><span>You get: the lot in a tab on port 8020.</span></div></a>
        <a class="box step-card" href="p3-4-full-dashboard.html"><img src="images/p3s4_floor.jpg" width="1280" height="720" alt=""><div><b>2 · Full dashboard</b><span>You add: KPIs, charts, history, settings.</span><span>You get: LotPulse on port 8000.</span></div></a>
      </div>
      <a class="box next" href="p3-1-video-in-browser.html"><div><small>Start Phase 3</small><b>Video in browser</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p1-1 ----------
    classes = ", ".join(s1.get("unique_classes") or ["(none)"])
    write("p1-1-yolo-basics.html", "YOLO basics", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-1.html">Phase 1</a><span class="sep">›</span>Step 1</p>
      <p class="eyebrow">Phase 1 · Step 1 of 4</p>
      <h1>YOLO basics</h1>
      <p class="lead">Point a ready-made detector at the overhead parking video and see everything it recognises.</p>
      <ul class="chips">
        <li><b>Script</b> phase_1/01_yolo_basics.py</li>
        <li><b>Video</b> SampleVid1.mp4</li>
        <li><b>Model</b> yolo11n.pt</li>
        <li><b>Training needed</b> none</li>
      </ul>
      <a href="images/p1s1_detections.jpg"><img class="shot" src="images/p1s1_detections.jpg" width="1280" height="720" alt="Frame {m['hero_frame']} of SampleVid1 with default YOLO boxes. Classes found: {classes}."></a>
      <p class="caption">Frame {m['hero_frame']} ({m['hero_frame']/m['fps']:.1f}s in). Default COCO YOLO on a true bird’s-eye lot.</p>
      <div class="tiles">
        <div class="box tile"><b>{s1['objects']}</b><span>objects in this frame</span></div>
        <div class="box tile hot"><b>{s1['cars_labeled']}</b><span>labelled as “car”</span></div>
        <div class="box tile"><b>{m['fps']:.0f}</b><span>frames every second</span></div>
        <div class="box tile"><b>~20</b><span>lines of Python</span></div>
      </div>
      <h2 class="section">How it works</h2>
      <p class="hint">A video is a stack of pictures. YOLO looks at each one once and says what is in it.</p>
      <div class="flow">
        <div class="step"><img src="images/p1s1_frame.jpg" width="1280" height="720" alt="Plain frame."><span class="label">1. Take a frame</span></div>
        <div class="arrow" aria-hidden="true">→</div>
        <div class="step engine"><b>YOLO</b><span class="label">2. Detect</span></div>
        <div class="arrow" aria-hidden="true">→</div>
        <div class="step"><img src="images/p1s1_detections.jpg" width="1280" height="720" alt="Boxes drawn."><span class="label">3. Draw the boxes</span></div>
      </div>
      <h2 class="section">Gate A: overhead cars confuse COCO</h2>
      <p class="hint">SampleVid1 is straight down. Everyday COCO classes were trained on cars from the street, not the sky.</p>
      <div class="cards2">
        <div class="box switch"><div class="code-big">{s1['objects']} boxes</div><p class="what">Classes seen: {classes or 'none'}</p><p class="why">On this frame the default model does not give you a usable car map. Earlier Gate A samples on the same clip often labelled the few hits as <code>keyboard</code>.</p></div>
        <div class="box switch"><div class="code-big">0 useful cars</div><p class="what">We need a different model</p><p class="why">Step 2 trains a one-class overhead car detector on frames from this lot.</p></div>
      </div>
      <h2 class="section">The code in three pieces</h2>
      <div class="walk">
        <pre><code><span class="k">import</span> cv2
<span class="k">from</span> ultralytics <span class="k">import</span> YOLO
VIDEO_PATH = <span class="s">"videos/SampleVid1.mp4"</span>
model = YOLO(<span class="s">"models/yolo11n.pt"</span>)</code></pre>
        <div class="note"><b>1. Set up</b>Load nano COCO weights and open the demo clip.</div>
        <pre><code>    results = model(frame, verbose=False)
    annotated = results[0].plot()
    cv2.imshow(<span class="s">"…"</span>, cv2.resize(annotated, (960, 540)))</code></pre>
        <div class="note"><b>2. Detect, draw, show</b><code>result.plot()</code> draws every class YOLO knows.</div>
      </div>
      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_1\\01_yolo_basics.py</code></pre>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">Works</b><div class="title">The loop is the whole course</div><span>Read frame → run model → show. Every later step keeps this shape.</span></div>
        <div class="box warn"><b class="big">{s1['cars_labeled']}</b><div class="title">Almost no “car” labels</div><span>From overhead, COCO guesses wrong or stays quiet.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">The picture is too busy — and the cars are wrong.</p>
        <p class="fix">Next we train a custom overhead car model and draw only car boxes.</p></div>
        <figure><img src="images/p1s1_problem.jpg" width="800" height="500" alt="Close-up of failed default detections."><figcaption>Gate A fails on bird’s-eye cars.</figcaption></figure>
      </div>
      <a class="box next" href="p1-2-car-detection.html"><div><small>Next step</small><b>Car detection</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p1-2 custom model ----------
    sample_cards = ""
    for i, s in enumerate(samples[:3], 1):
        sample_cards += f"""
        <div class="box pic-card">
          <span class="when">{s['file']}</span>
          <img src="images/p1s2_dataset_{i}.jpg" width="640" height="360" alt="Dataset sample {s['file']} with {s['boxes']} ground-truth car boxes.">
          <div class="result"><b>{s['boxes']}</b> labeled cars</div>
        </div>"""

    write("p1-2-car-detection.html", "Car detection", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-1.html">Phase 1</a><span class="sep">›</span>Step 2</p>
      <p class="eyebrow">Phase 1 · Step 2 of 4</p>
      <h1>Car detection</h1>
      <p class="lead">Replace the generic model with a custom YOLO11 model fine-tuned on this overhead lot, then draw only car boxes.</p>
      <ul class="chips">
        <li><b>Script</b> phase_1/02_car_detection.py</li>
        <li><b>Helper</b> utils/cars.py</li>
        <li><b>Model</b> models/overhead_car_yolo11n.pt</li>
        <li><b>Dataset</b> dataset/ (SampleVid + TrainingVids)</li>
      </ul>
      <a href="images/p1s2_detections.jpg"><img class="shot" src="images/p1s2_detections.jpg" width="1280" height="720" alt="Same hero frame with {s2['custom_cars']} green car boxes from the custom model."></a>
      <p class="caption">Same moment as Step 1. Detection jumps from {s2['default_objects']} default boxes to <b>{s2['custom_cars']}</b> cars at <code>conf={s2['confidence']}</code>, <code>imgsz={s2['imgsz']}</code>.</p>
      <div class="tiles">
        <div class="box tile hot"><b>{s2['default_objects']} → {s2['custom_cars']}</b><span>boxes on the same frame</span></div>
        <div class="box tile"><b>{d['total_images']}</b><span>training images</span></div>
        <div class="box tile"><b>{d['total_boxes']:,}</b><span>labeled car boxes</span></div>
        <div class="box tile"><b>{t['train_minutes']} min</b><span>training time on Colab T4</span></div>
      </div>

      <h2 class="section">What dataset was used</h2>
      <p class="hint">We did not download a public parking dataset. We built one from this project’s own overhead videos.</p>
      <div class="cards2">
        <div class="box switch"><div class="code-big">Source videos</div>
          <p class="what">{", ".join(d['source_videos'])}</p>
          <p class="why"><code>tools/build_car_dataset.py</code> samples frames; <code>tools/review_car_labels.py</code> lets you fix boxes. Labels are YOLO format, one class.</p></div>
        <div class="box switch"><div class="code-big">1 class</div>
          <p class="what"><code>0: car</code></p>
          <p class="why">The custom model only needs to recognise overhead cars. Everything else is left out of the label files on purpose.</p></div>
      </div>
      <div class="box table-wrap"><table>
        <thead><tr><th>Split</th><th>Images</th><th>Labeled car boxes</th><th>Share</th></tr></thead>
        <tbody>
          <tr><td>Train</td><td><b>{d['train_images']}</b></td><td>{d['train_boxes']:,}</td><td>{100*d['train_images']/d['total_images']:.0f}%</td></tr>
          <tr><td>Validation</td><td><b>{d['val_images']}</b></td><td>{d['val_boxes']:,}</td><td>{100*d['val_images']/d['total_images']:.0f}%</td></tr>
          <tr><td><b>Total</b></td><td><b>{d['total_images']}</b></td><td><b>{d['total_boxes']:,}</b></td><td>100%</td></tr>
        </tbody>
      </table></div>

      <h2 class="section">Sample images from the dataset</h2>
      <p class="hint">Three real frames from <code>dataset/</code> with the ground-truth label boxes drawn in green.</p>
      <div class="cards3">{sample_cards}</div>

      <h2 class="section">Training parameters</h2>
      <p class="hint">Taken straight from the saved <code>overhead_car_yolo11n.pt</code> checkpoint (<code>train_args</code> / <code>train_results</code>).</p>
      <div class="box table-wrap"><table>
        <thead><tr><th>Parameter</th><th>Value</th><th>Why</th></tr></thead>
        <tbody>
          <tr><td>Base model</td><td class="mono">{t['base_model']}</td><td>Smallest YOLO11, fine for a one-class head</td></tr>
          <tr><td>Image size</td><td class="mono">imgsz={t['imgsz']}</td><td>Overhead cars are small on screen</td></tr>
          <tr><td>Batch size</td><td class="mono">batch={t['batch']}</td><td>Fits a free Colab T4 at 1280</td></tr>
          <tr><td>Optimizer</td><td class="mono">{t['optimizer']}</td><td>Ultralytics fine-tune default</td></tr>
          <tr><td>Learning rate</td><td class="mono">lr0={t['lr0']}</td><td>From the checkpoint</td></tr>
          <tr><td>Patience</td><td class="mono">{t['patience']}</td><td>Early stop if validation stalls</td></tr>
          <tr><td>Hardware</td><td>Google Colab <b>T4 GPU</b></td><td>Free GPU runtime</td></tr>
        </tbody>
      </table></div>
      <div class="cards3">
        <div class="box switch"><div class="code-big">{t['epochs']} epochs</div>
          <p class="what">Full training run</p>
          <p class="why">With {d['train_images']} train images and batch {t['batch']}: <b>{t['iterations_per_epoch']} iterations/epoch</b>, <b>{t['total_iterations']} total iterations</b>.</p></div>
        <div class="box switch"><div class="code-big">{t['train_seconds']} s</div>
          <p class="what">{t['train_minutes']} minutes wall-clock</p>
          <p class="why">Last value in the checkpoint’s <code>train_results.time</code> on the Colab T4.</p></div>
        <div class="box switch"><div class="code-big">mAP50 {t['map50']}</div>
          <p class="what">P {t['precision']} · R {t['recall']}</p>
          <p class="why">Final validation also reports <code>mAP50-95={t['map50_95']}</code>.</p></div>
      </div>

      <h2 class="section">Same frame: default YOLO vs custom model</h2>
      <p class="hint">Identical frame {m['hero_frame']} of SampleVid1.</p>
      <div class="cards2">
        <div class="box pic-card"><span class="when">Default yolo11n.pt</span>
          <img src="images/p1s2_compare_default.jpg" width="640" height="360" alt="Default YOLO on the hero frame.">
          <div class="result"><b>{s2['default_objects']}</b> box(es)</div><span class="verdict off">Fails Gate A</span></div>
        <div class="box pic-card"><span class="when">Custom overhead_car_yolo11n.pt</span>
          <img src="images/p1s2_compare_custom.jpg" width="640" height="360" alt="Custom model on the hero frame.">
          <div class="result"><b>{s2['custom_cars']}</b> cars</div><span class="verdict ok">Used from here on</span></div>
      </div>
      <a href="images/p1s2_compare_side.jpg"><img class="shot" src="images/p1s2_compare_side.jpg" width="1280" height="360" alt="Side-by-side default vs custom."></a>
      <p class="caption">Side by side. Same lighting, same cars — only the weights changed.</p>

      <h2 class="section">What the confidence setting does</h2>
      <div class="cards3">
        <div class="box pic-card"><span class="big">0.10</span><img src="images/p1s2_conf_10.jpg" width="640" height="360" alt=""><div class="result"><b>{conf.get('10','?')}</b> boxes</div></div>
        <div class="box pic-card"><span class="big">0.25</span><img src="images/p1s2_conf_25.jpg" width="640" height="360" alt=""><div class="result"><b>{conf.get('25','?')}</b> boxes</div><span class="verdict ok">Used in scripts</span></div>
        <div class="box pic-card"><span class="big">0.50</span><img src="images/p1s2_conf_50.jpg" width="640" height="360" alt=""><div class="result"><b>{conf.get('50','?')}</b> boxes</div></div>
      </div>

      <h2 class="section">Inside utils/cars.py</h2>
      <div class="cards2">
        <div class="box switch"><div class="code-big">detect_cars()</div><p class="what">Returns car boxes for one frame</p><p class="why">Custom one-class models keep every box. COCO fallback keeps car-sized overhead proxies.</p></div>
        <div class="box switch"><div class="code-big">prefer_model_path()</div><p class="what">Pick the first .pt that exists</p><p class="why">Scripts prefer <code>overhead_car_yolo11n.pt</code>, then fall back to COCO.</p></div>
      </div>

      <h2 class="section">The code in two pieces</h2>
      <div class="walk">
        <pre><code>MODEL_PATH = prefer_model_path(
    <span class="s">"models/overhead_car_yolo11n.pt"</span>,
    <span class="s">"models/yolo11n.pt"</span>,
)
cars = detect_cars(model, frame, conf=0.25, imgsz=1280)</code></pre>
        <div class="note"><b>1. Prefer the custom weights</b>Then ask <code>detect_cars</code> for boxes only.</div>
        <pre><code>    <span class="k">for</span> box <span class="k">in</span> cars:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)</code></pre>
        <div class="note"><b>2. Draw our own boxes</b>No COCO class names on screen.</div>
      </div>
      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_1\\02_car_detection.py</code></pre>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">{s2['custom_cars']}</b><div class="title">Cars found</div><span>Same frame where default YOLO gave {s2['default_objects']}.</span></div>
        <div class="box warn"><b class="big">No count</b><div class="title">Still just boxes</div><span>We can see the cars, but the script does not say how many.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">We can see the cars, but we have no number.</p>
        <p class="fix">Step 3 writes a live <code>Cars: N</code> on a dark panel.</p></div>
        <figure><img src="images/p1s2_problem.jpg" width="800" height="500" alt="Boxes without a count."><figcaption>Boxes alone are not a readout.</figcaption></figure>
      </div>
      <a class="box next" href="p1-3-car-counting.html"><div><small>Next step</small><b>Car counting</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p1-3 ----------
    write("p1-3-car-counting.html", "Car counting", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-1.html">Phase 1</a><span class="sep">›</span>Step 3</p>
      <p class="eyebrow">Phase 1 · Step 3 of 4</p>
      <h1>Car counting</h1>
      <p class="lead">Turn the car boxes into one live number on the video.</p>
      <ul class="chips">
        <li><b>Script</b> phase_1/03_car_counting.py</li>
        <li><b>Helper</b> utils/cars.py</li>
        <li><b>Model</b> overhead_car_yolo11n.pt</li>
      </ul>
      <a href="images/p1s3_count.jpg"><img class="shot" src="images/p1s3_count.jpg" width="1280" height="720" alt="Hero frame with Cars: {s3['cars']} on a dark panel."></a>
      <p class="caption">Same frame. The panel is just <code>len(cars)</code>.</p>
      <div class="tiles">
        <div class="box tile hot"><b>{s3['cars']}</b><span>cars in this frame</span></div>
        <div class="box tile"><b>1</b><span>number on screen</span></div>
        <div class="box tile"><b>0.25</b><span>confidence</span></div>
        <div class="box tile"><b>1280</b><span>imgsz</span></div>
      </div>
      <h2 class="section">The idea</h2>
      <div class="walk">
        <pre><code>    car_count = len(cars)
    cv2.rectangle(frame, (10, 10), (220, 60), (0, 0, 0), -1)
    cv2.putText(frame, f<span class="s">"Cars: {{car_count}}"</span>, (20, 46), …)</code></pre>
        <div class="note"><b>Count = number of boxes</b>A dark filled rectangle keeps the text readable on any background.</div>
      </div>
      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_1\\03_car_counting.py</code></pre>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">{s3['cars']}</b><div class="title">A number you can read</div><span>The count updates every frame.</span></div>
        <div class="box warn"><b class="big">No capacity</b><div class="title">Busy or empty?</div><span>“{s3['cars']} cars” does not say if the lot is full.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">A raw car count does not say how full the lot is.</p>
        <p class="fix">Step 4 compares the count to the {slots} marked stalls.</p></div>
        <figure><img src="images/p1s3_problem.jpg" width="800" height="500" alt="Count without capacity context."><figcaption>We need a denominator.</figcaption></figure>
      </div>
      <a class="box next" href="p1-4-capacity-readout.html"><div><small>Next step</small><b>Capacity readout</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p1-4 ----------
    write("p1-4-capacity-readout.html", "Capacity readout", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-1.html">Phase 1</a><span class="sep">›</span>Step 4</p>
      <p class="eyebrow">Phase 1 · Step 4 of 4</p>
      <h1>Capacity readout</h1>
      <p class="lead">Compare the live car count to the number of parking slots and draw a fill bar. The slot count comes from a map you build once for this fixed camera.</p>
      <ul class="chips">
        <li><b>Script</b> phase_1/04_capacity_readout.py</li>
        <li><b>Slot grid</b> tools/build_slot_grid.py</li>
        <li><b>Editor</b> tools/review_slots.py</li>
        <li><b>Files</b> slots.json · slot_tops.json ({slots} stalls)</li>
      </ul>
      <a href="images/p1s4_capacity.jpg"><img class="shot" src="images/p1s4_capacity.jpg" width="1280" height="720" alt="Capacity panel: {s4['cars']} cars / {slots} slots, {s4['percent_full']:.0f}%."></a>
      <p class="caption">{s4['cars']} cars against {slots} stalls → {s4['percent_full']:.0f}% on this frame.</p>
      <div class="tiles">
        <div class="box tile"><b>{s4['cars']}</b><span>cars detected</span></div>
        <div class="box tile hot"><b>{slots}</b><span>mapped parking slots</span></div>
        <div class="box tile"><b>{s4['percent_full']:.0f}%</b><span>rough fullness</span></div>
        <div class="box tile"><b>7 + 1</b><span>grid rows + left column</span></div>
      </div>

      <h2 class="section">Why we do not detect stalls with YOLO</h2>
      <p class="hint">The camera is fixed. The painted stalls do not move. YOLO runs every frame to find <b>cars</b>; the stall map is built once and reused.</p>
      <div class="cards2">
        <div class="box switch">
          <div class="code-big">Cars → every frame</div>
          <p class="what">YOLO + utils/cars.py</p>
          <p class="why">Cars arrive, leave and move. Detection has to keep up with the video.</p>
        </div>
        <div class="box switch">
          <div class="code-big">Slots → once</div>
          <p class="what">slots.json · slot_tops.json</p>
          <p class="why">Same polygons on every frame. No per-frame stall detector, no flicker from re-finding paint lines.</p>
        </div>
      </div>

      <h2 class="section">Label once, then tune</h2>
      <p class="hint">First put a stall on every parking space in one frame (that is the initial labelling). Then open the editor to fix what looks wrong or add stalls you missed.</p>
      <div class="cards2">
        <div class="box switch">
          <div class="code-big">1. First labelling</div>
          <p class="what">Lay out every stall on one SampleVid1 frame</p>
          <pre><code>venv\\Scripts\\python tools\\build_slot_grid.py</code></pre>
          <p class="why">This is how the course map was labelled first: measured row edges and stall pitch on frame 100, then a rectangle for each space — including empty ones. Writes <code>slots.json</code> and <code>slot_tops.json</code> ({slots} stalls) plus a preview under <code>.inspect/</code>.</p>
        </div>
        <div class="box switch">
          <div class="code-big">2. Tune in the editor</div>
          <p class="what">Nudge, resize, split, delete or draw your own</p>
          <pre><code>venv\\Scripts\\python tools\\review_slots.py</code></pre>
          <p class="why">After the first labelling, fix drift: select and nudge, Alt+drag to copy a group, <code>A</code> to draw a new stall, Enter to split one stall into N. Press <code>S</code> to save both JSON files.</p>
        </div>
      </div>
      <p class="caption">Prefer clicking corners from scratch instead of the grid? <code>venv\\Scripts\\python utils\\select_slot_points.py</code> — then still use the editor to tidy.</p>

      <h2 class="section">Where the {slots} slots come from</h2>
      <p class="hint">SampleVid1 is a fixed overhead camera. We mark every stall once and save the polygons. Capacity readout only needs the count; Phase 2 uses the shapes.</p>
      <a href="images/p1s4_slots_map.jpg"><img class="shot" src="images/p1s4_slots_map.jpg" width="1280" height="720" alt="All {slots} stall polygons outlined in yellow on SampleVid1 frame 100."></a>
      <p class="caption">Every stall outline on frame 100 after the grid + editor workflow.</p>

      <h2 class="section">How the stalls are placed</h2>
      <p class="hint">From above the lot is a near-regular grid. We measure each row once, then step along it by stall pitch.</p>
      <div class="cards2">
        <div class="box switch">
          <div class="code-big">7 horizontal rows</div>
          <p class="what">cy, x0, x1, pitch, depth</p>
          <p class="why">Each row is one line of stalls. <code>cy</code> is the middle of the row, <code>x0…x1</code> the left and right edge, <code>pitch</code> the stall width (from car-centre spacing), <code>depth</code> the stall height — measured on SampleVid1 frame 100.</p>
        </div>
        <div class="box switch">
          <div class="code-big">1 left column</div>
          <p class="what">End-on stalls by the wall</p>
          <p class="why">Cars parked nose-in along the left edge are wider than tall. A vertical column with its own <code>cx</code>, <code>pitch</code> and <code>width</code> covers them.</p>
        </div>
      </div>
      <div class="cards3">
        <div class="box switch"><div class="code-big">slots.json</div><p class="what">Occupancy polygons</p><p class="why">Four corners per stall. Phase 2 asks “is the car centre inside?”</p></div>
        <div class="box switch"><div class="code-big">slot_tops.json</div><p class="what">Tint outlines</p><p class="why">Same shapes here — used to paint red/green on the video.</p></div>
        <div class="box switch"><div class="code-big">{slots} stalls</div><p class="what">Shipped with the course</p><p class="why">Regenerate or nudge them any time; the capacity script just does <code>len(slots)</code>.</p></div>
      </div>
      <a href="images/p1s4_slots_closeup.jpg"><img class="shot" src="images/p1s4_slots_closeup.jpg" width="800" height="500" alt="Close-up of one block of stall outlines from the slot map."></a>
      <p class="caption">Close-up of one block. Neighbouring stalls share a pitch so empty spaces still get a polygon.</p>

      <h2 class="section">The scripts that build the map</h2>
      <p class="hint">Three tools. Start with the grid; finish by hand if a row is off.</p>
      <div class="box table-wrap"><table>
        <thead><tr><th>Script</th><th>What it does</th><th>When to run it</th></tr></thead>
        <tbody>
          <tr>
            <td class="mono">tools/build_slot_grid.py</td>
            <td>Writes <code>slots.json</code> and <code>slot_tops.json</code> from the measured <code>ROWS</code> and <code>LEFT_COLUMN</code>. Also saves a preview under <code>.inspect/</code>.</td>
            <td>First map for SampleVid1, or after you change pitch / row edges</td>
          </tr>
          <tr>
            <td class="mono">tools/review_slots.py</td>
            <td>Interactive editor: select, nudge, resize, rotate, split a lane into N stalls, Alt+drag to copy a group. Saves both JSON files.</td>
            <td>When a few stalls need aligning after the grid</td>
          </tr>
          <tr>
            <td class="mono">utils/select_slot_points.py</td>
            <td>Click the 4 corners of each stall on the first frame of any video: <code>select_slot_points.py MyVideo.mp4</code>. Saves to the <code>slots</code> folder.</td>
            <td>When you want to use a different video</td>
          </tr>
        </tbody>
      </table></div>

      <h2 class="section">Inside tools/build_slot_grid.py</h2>
      <div class="walk">
        <pre><code>ROWS = [
    <span class="c"># (cy, x0, x1, pitch, depth)  — measured on frame 100</span>
    (135, 640, 1020, 24.5, 56),   <span class="c"># top-right short row</span>
    (256, 165, 1030, 24.8, 54),   <span class="c"># upper block, north-facing</span>
    …
]

LEFT_COLUMN = {{"cx": 95, "y0": 200, "y1": 680, "pitch": 28.0, "width": 70}}</code></pre>
        <div class="note"><b>1. Measure the lot once</b>Each number is in video pixels. Change a row here if that line of stalls drifts.</div>
        <pre><code>x = x0 + pitch / 2
<span class="k">while</span> x &lt;= x1 - pitch / 2:
    slots[f<span class="s">"Slot {{n}}"</span>] = rect(x, cy, pitch * 0.92, depth * 0.92)
    x += pitch</code></pre>
        <div class="note"><b>2. Step across the row</b>The first centre sits half a pitch in from the left edge. Empty stalls appear automatically because we do not look for cars here — only geometry.</div>
        <pre><code>venv\\Scripts\\python tools\\build_slot_grid.py
venv\\Scripts\\python tools\\review_slots.py</code></pre>
        <div class="note"><b>3. Build, then tidy</b>The grid writes the JSON files. The editor is for the stalls that still sit a few pixels off.</div>
      </div>

      <h2 class="section">The capacity idea</h2>
      <div class="walk">
        <pre><code>TOTAL_SLOTS = len(json.load(open(<span class="s">"slots.json"</span>)))
percent_full = min(car_count / TOTAL_SLOTS, 1.0) * 100</code></pre>
        <div class="note"><b>Denominator from the map</b>Phase 1 only needs how many stalls exist. It does not yet test which ones are occupied.</div>
      </div>
      <h2 class="section">Run it</h2>
      <p class="hint">Map once (skip if <code>slots.json</code> is already good), then run the capacity script.</p>
      <pre><code>venv\\Scripts\\python tools\\build_slot_grid.py
venv\\Scripts\\python tools\\review_slots.py
venv\\Scripts\\python phase_1\\04_capacity_readout.py</code></pre>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">Once</b><div class="title">Slots are not re-detected</div><span>Fixed camera → fixed map. YOLO only tracks cars.</span></div>
        <div class="box good"><b class="big">{slots}</b><div class="title">A real lot size</div><span>The fill bar finally has a denominator that matches this camera.</span></div>
        <div class="box warn"><b class="big">Aisle cars</b><div class="title">Still in the count</div><span>Cars driving between stalls inflate “% full”. We need per-slot occupancy.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">It counts every car in the frame, not which slots are taken.</p>
        <p class="fix">Phase 2 puts each car centre into a stall polygon and colours the stall.</p></div>
        <figure><img src="images/p1s4_problem.jpg" width="800" height="500" alt="Aisle area where driving cars still count."><figcaption>Driving cars still look “parked” in the %.</figcaption></figure>
      </div>
      <a class="box next" href="p2-5-slot-timer.html"><div><small>Next · Phase 2</small><b>Slot timer</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p2-5 ----------
    write("p2-5-slot-timer.html", "Slot timer", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-2.html">Phase 2</a><span class="sep">›</span>Step 1</p>
      <p class="eyebrow">Phase 2 · Step 1 of 1 · The finished Python app</p>
      <h1>Slot timer</h1>
      <p class="lead">Remove duplicate boxes, map every stall, colour occupied/free with a short wait, and show how long each occupied stall has been taken — then export the result video.</p>
      <ul class="chips">
        <li><b>Script</b> phase_2/05_slot_timer.py</li>
        <li><b>Helpers</b> utils/cars.py, duplicates.py, slots.py</li>
        <li><b>Files</b> slots.json, slot_tops.json</li>
        <li><b>Output</b> videos/car_parking_output.mp4</li>
      </ul>
      <a href="images/p2s5_timers.jpg"><img class="shot" src="images/p2s5_timers.jpg" width="1280" height="720" alt="Hero frame with {p2.get('occupied','?')} red occupied stalls and timers."></a>
      <p class="caption">Frame {m['hero_frame']}: <b>{p2.get('occupied','?')} / {slots}</b> occupied ({p2.get('percent','?')}%), {p2.get('cars','?')} cars seen.</p>
      <div class="tiles">
        <div class="box tile hot"><b>{p2.get('occupied','?')}</b><span>occupied stalls</span></div>
        <div class="box tile"><b>{p2.get('free','?')}</b><span>free stalls</span></div>
        <div class="box tile"><b>{dup.get('removed', 0)}</b><span>duplicate boxes removed</span></div>
        <div class="box tile"><b>0.7 / 1.0 s</b><span>occupy / free wait</span></div>
      </div>

      <h2 class="section">Four ideas in one script</h2>
      <div class="cards2">
        <div class="box pic-card"><span class="when">Duplicates</span>
          <img src="images/p2s1_duplicates.jpg" width="1280" height="720" alt="Raw red boxes vs kept green boxes.">
          <div class="result">{dup.get('raw','?')} raw → {dup.get('clean','?')} clean</div></div>
        <div class="box pic-card"><span class="when">Occupancy + timers</span>
          <img src="images/p2s2_occupancy.jpg" width="1280" height="720" alt="Red and green slot tints.">
          <div class="result">Centre inside polygon → red</div></div>
      </div>
      <div class="cards3">
        <div class="box switch"><div class="code-big">remove_duplicates</div><p class="what">utils/duplicates.py</p><p class="why">Keep the higher-confidence box when two overlap more than 0.7.</p></div>
        <div class="box switch"><div class="code-big">cars_in_slot</div><p class="what">utils/slots.py</p><p class="why">A car is in a stall when its box centre is inside the polygon. Aisle cars never flip a stall.</p></div>
        <div class="box switch"><div class="code-big">0.7 s / 1.0 s</div><p class="what">Occupy / free wait</p><p class="why">Brief passers and one-frame misses no longer flicker the colour.</p></div>
      </div>

      <h2 class="section">System accuracy (ground truth vs system)</h2>
      <p class="hint">On labeled frame <code>{acc.get('label_file','SampleVid1_0300')}</code> we compare hand labels to the system.</p>
      <div class="tiles">
        <div class="box tile"><b>{acc.get('gt_cars','?')}</b><span>labeled cars (GT)</span></div>
        <div class="box tile"><b>{acc.get('system_cars','?')}</b><span>system cars</span></div>
        <div class="box tile hot"><b>{acc.get('cars_accuracy_pct','?')}%</b><span>car-count agreement</span></div>
        <div class="box tile"><b>{acc.get('slots_accuracy_pct','?')}%</b><span>occupied-slot agreement</span></div>
      </div>
      <div class="box table-wrap"><table>
        <thead><tr><th></th><th>Ground truth</th><th>System</th><th>Missed</th><th>Extra</th></tr></thead>
        <tbody>
          <tr><td>Cars</td><td>{acc.get('gt_cars','?')}</td><td>{acc.get('system_cars','?')}</td><td>{acc.get('cars_missed','?')}</td><td>{acc.get('cars_extra','?')}</td></tr>
          <tr><td>Occupied slots</td><td>{acc.get('gt_occupied_slots','?')}</td><td>{acc.get('system_occupied_slots','?')}</td><td>{acc.get('slots_missed','?')}</td><td>{acc.get('slots_extra','?')}</td></tr>
        </tbody>
      </table></div>
      <a href="images/p2s5_accuracy.jpg"><img class="shot" src="images/p2s5_accuracy.jpg" width="1280" height="360" alt="Ground-truth centres vs system boxes on the labeled frame."></a>
      <p class="caption">Left: ground-truth centres. Right: system boxes on the same labeled image.</p>

      <h2 class="section">Exported final result video</h2>
      <p class="hint">The script always writes <code>videos/car_parking_output.mp4</code> while it plays. <code>tools/capture_guide.py</code> regenerates or reuses it and copies it into <code>guide/images/</code>.</p>
      <div class="walk">
        <pre><code>OUTPUT_PATH = <span class="s">"videos/car_parking_output.mp4"</span>
writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*<span class="s">"mp4v"</span>), fps, (width, height))
…
writer.write(frame)</code></pre>
        <div class="note"><b>Save every annotated frame</b>So you can share the result without re-running YOLO.</div>
      </div>

      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_2\\05_slot_timer.py</code></pre>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">{p2.get('occupied','?')} / {slots}</b><div class="title">Per-stall occupancy</div><span>Aisle cars no longer inflate every stall.</span></div>
        <div class="box warn"><b class="big">One window</b><div class="title">Nothing is remembered</div><span>Close OpenCV and the visit history is gone. Phase 3 fixes that.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">It lives in one OpenCV window on one computer.</p>
        <p class="fix">Phase 3 streams the same pipeline into a browser.</p></div>
        <figure><img src="images/p2s5_problem.jpg" width="800" height="500" alt="Desktop-only OpenCV result."><figcaption>Fine for building. Not fine for sharing.</figcaption></figure>
      </div>
      <a class="box next" href="p3-1-video-in-browser.html"><div><small>Next · Phase 3</small><b>Video in browser</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p3-1 ----------
    write("p3-1-video-in-browser.html", "Video in browser", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-3.html">Phase 3</a><span class="sep">›</span>Step 1</p>
      <p class="eyebrow">Phase 3 · Step 1 of 2</p>
      <h1>Video in browser</h1>
      <p class="lead">Run the Phase 2 pipeline as a FastAPI MJPEG stream so the annotated lot plays in any browser on the Wi-Fi.</p>
      <ul class="chips">
        <li><b>Script</b> phase_3/01_video_in_browser.py</li>
        <li><b>Helper</b> utils/pipeline.py</li>
        <li><b>Page</b> phase_3/web/step_1</li>
        <li><b>Port</b> 8020</li>
      </ul>
      <a href="images/p3s1_stream.jpg"><img class="shot" src="images/p3s1_stream.jpg" width="1280" height="720" alt="Annotated parking lot frame as served to the browser."></a>
      <p class="caption">Same red/green lot, now at <code>http://localhost:8020</code>.</p>
      <div class="tiles">
        <div class="box tile hot"><b>8020</b><span>local port</span></div>
        <div class="box tile"><b>MJPEG</b><span>stream type</span></div>
        <div class="box tile"><b>1</b><span>pipeline generator</span></div>
        <div class="box tile"><b>0</b><span>OpenCV window needed</span></div>
      </div>
      <h2 class="section">The idea</h2>
      <div class="walk">
        <pre><code><span class="k">for</span> frame, info <span class="k">in</span> run_pipeline(VIDEO_PATH):
    ok, jpeg = cv2.imencode(<span class="s">".jpg"</span>, frame, …)
    latest[<span class="s">"jpeg"</span>] = jpeg.tobytes()</code></pre>
        <div class="note"><b>Background thread</b>Encodes each finished frame. The browser hits <code>/video</code> and keeps the picture.</div>
      </div>
      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_3\\01_video_in_browser.py</code></pre>
      <p class="caption">Open <code>http://localhost:8020</code>.</p>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">Any device</b><div class="title">Same Wi-Fi</div><span>Phone or laptop can watch the lot.</span></div>
        <div class="box warn"><b class="big">Video only</b><div class="title">Not a dashboard yet</div><span>No KPIs, history or settings.</span></div>
      </div>
      <div class="problem"><div><span class="kicker">Next problem</span>
        <p class="headline">A video alone is not enough for a manager.</p>
        <p class="fix">The full dashboard adds live numbers, charts, SQLite history and settings.</p></div>
        <figure><img src="images/p3s1_stream.jpg" width="800" height="500" alt="Stream without dashboard chrome."><figcaption>We still need cards, history and a log.</figcaption></figure>
      </div>
      <a class="box next" href="p3-4-full-dashboard.html"><div><small>Next step</small><b>Full dashboard</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    # ---------- p3-4 ----------
    write("p3-4-full-dashboard.html", "Full dashboard", f"""
    <article>
      <p class="crumbs"><a href="index.html">Course map</a><span class="sep">›</span><a href="phase-3.html">Phase 3</a><span class="sep">›</span>Step 2</p>
      <p class="eyebrow">Phase 3 · Step 2 of 2 · The final result</p>
      <h1>Full dashboard</h1>
      <p class="lead">Everything from the course in one app — Live Lot, Analytics, History and Settings — with visits saved in SQLite.</p>
      <ul class="chips">
        <li><b>Script</b> phase_3/full_dashboard.py</li>
        <li><b>Page</b> phase_3/web/full_dashboard</li>
        <li><b>Files</b> parking.db, settings.json</li>
        <li><b>Port</b> 8000</li>
      </ul>
      <a href="images/p3s4_floor.jpg"><img class="shot" src="images/p3s4_floor.jpg" width="1280" height="720" alt="Annotated lot used by the LotPulse Live Lot page."></a>
      <p class="caption">LotPulse serves this stream plus KPIs, a slot map, charts and history.</p>
      <div class="tiles">
        <div class="box tile hot"><b>4</b><span>pages in one app</span></div>
        <div class="box tile"><b>{slots}</b><span>slots on the map</span></div>
        <div class="box tile"><b>1</b><span>database: parking.db</span></div>
        <div class="box tile"><b>0</b><span>restarts to change a setting</span></div>
      </div>
      <h2 class="section">Four pages</h2>
      <div class="cards2">
        <div class="box switch"><div class="code-big">Live Lot</div><p class="what">Video + KPIs + slot map</p><p class="why">Occupied slots, cars detected, utilisation, average park time.</p></div>
        <div class="box switch"><div class="code-big">Analytics</div><p class="what">Last 5 minutes</p><p class="why">Cars and occupied-slot charts plus the activity log.</p></div>
        <div class="box switch"><div class="code-big">History</div><p class="what">SQLite visits</p><p class="why">Survives a restart. Per-slot averages and recent visits.</p></div>
        <div class="box switch"><div class="code-big">Settings</div><p class="what">Live controls</p><p class="why">Video, JPEG quality, occupy/free seconds, confidence, imgsz.</p></div>
      </div>
      <h2 class="section">Run it</h2>
      <pre><code>venv\\Scripts\\python phase_3\\full_dashboard.py</code></pre>
      <p class="caption">Open <code>http://localhost:8000</code>. On the same Wi-Fi, use the address printed in the terminal.</p>
      <h2 class="section">What to notice</h2>
      <div class="notice">
        <div class="box good"><b class="big">Done</b><div class="title">Course complete</div><span>From a raw overhead clip to a shareable live lot dashboard.</span></div>
        <div class="box good"><b class="big">parking.db</b><div class="title">Visits stick around</div><span>A finished park visit is written when a stall goes free.</span></div>
      </div>
      <a class="box next" href="index.html"><div><small>Back to the map</small><b>Course map</b></div><span class="go" aria-hidden="true">→</span></a>
    </article>
""")

    print("All guide pages built.")


if __name__ == "__main__":
    main()
