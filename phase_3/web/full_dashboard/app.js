// ============================================================
// Small helpers
// ============================================================

const $ = id => document.getElementById(id);

// Text that came from a file (like a slot name) is made safe before it goes into the page.
function safe(text) {
  return String(text).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// 42 -> "42s", 312 -> "5m 12s", 4320 -> "1h 12m"
function duration(seconds) {
  seconds = Math.floor(seconds);
  if (seconds < 60) return seconds + "s";
  if (seconds < 3600) return Math.floor(seconds / 60) + "m " + (seconds % 60) + "s";
  return Math.floor(seconds / 3600) + "h " + Math.floor((seconds % 3600) / 60) + "m";
}

// "Slot 3" / "slot_12" -> "03"
function slotNumber(name) {
  const digits = name.replace(/\D/g, "");
  return digits ? digits.padStart(2, "0") : name.slice(0, 2).toUpperCase();
}

function clockTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString([], { hour12: false });
}


// ============================================================
// 1. Switching between Live Lot, Analytics, History and Settings
// ============================================================
// All four pages are in index.html. The part of the address after # says which one to show.

const views = ["floor", "analytics", "history", "settings"];

function showView() {
  const name = views.includes(location.hash.slice(1)) ? location.hash.slice(1) : "floor";
  for (const view of views) $("view-" + view).hidden = view !== name;
  for (const link of document.querySelectorAll(".nav a")) {
    if (link.dataset.view === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
  if (name === "analytics") redrawCharts();
  if (name === "history") refreshHistory();
}
window.addEventListener("hashchange", showView);


// ============================================================
// 2. Live numbers: ask the server once a second
// ============================================================

let stats = null;        // the newest answer from the server

function setLive(isLive, text) {
  $("live-pill").className = "live-pill" + (isLive ? "" : " offline");
  $("live-text").textContent = text;
}

async function refresh() {
  try {
    stats = await (await fetch("/stats")).json();
  } catch {
    setLive(false, "Offline");
    return;
  }
  if (!stats.ready) { setLive(true, "Starting"); return; }

  setLive(true, "Live " + stats.processing_fps + "fps");
  $("uptime").textContent = "Running: " + duration(stats.uptime);
  $("camera-source").textContent = "• " + stats.video;
  $("footer-left").textContent = "LotPulse Live Lot • " + stats.video;

  drawSummary();
  drawFloorPlan();
  drawLatestEvent();
  drawLog();
  redrawCharts();
}

function drawSummary() {
  const slots = Object.entries(stats.slots);
  const occupied = slots.filter(([, slot]) => slot.occupied);
  const free = stats.total_slots - stats.occupied_slots;
  const usage = stats.total_slots ? 100 * stats.occupied_slots / stats.total_slots : 0;

  $("kpi-occupied").textContent = stats.occupied_slots;
  $("kpi-occupied-unit").textContent = "of " + stats.total_slots + " slots";
  $("kpi-occupied-sub").textContent = free + " free now";

  $("kpi-cars").textContent = stats.cars;
  $("kpi-cars-unit").textContent = "cars";
  $("kpi-cars-sub").textContent = "detected in this frame";

  $("kpi-usage").textContent = Math.round(usage) + "%";
  const before = stats.history.filter(point => point.time <= stats.now - 60).pop();
  const change = before && stats.total_slots
    ? Math.round(usage - 100 * before.occupied / stats.total_slots)
    : 0;
  $("kpi-usage-delta").textContent = change ? (change > 0 ? "+" : "−") + Math.abs(change) + "% in 1 min" : "";
  $("kpi-usage-sub").textContent = free + " slots free";

  if (occupied.length) {
    const average = occupied.reduce((sum, [, slot]) => sum + slot.seconds, 0) / occupied.length;
    const [longestName, longest] = occupied.reduce((a, b) => (b[1].seconds > a[1].seconds ? b : a));
    const inMinutes = average >= 60;
    $("kpi-time").textContent = inMinutes ? Math.floor(average / 60) + ":" + String(Math.floor(average % 60)).padStart(2, "0") : Math.floor(average);
    $("kpi-time-unit").textContent = inMinutes ? "min" : "sec";
    $("kpi-time-sub").textContent = "Longest: " + longestName + " • " + duration(longest.seconds);
  } else {
    $("kpi-time").textContent = "–";
    $("kpi-time-unit").textContent = "";
    $("kpi-time-sub").textContent = "No cars parked";
  }
}


// ============================================================
// 3. The video card
// ============================================================
// Slot colours and timers on the video are drawn by Python (utils/pipeline.py),
// so the page only has to show the picture.

$("snapshot").addEventListener("click", () => {
  $("viewport").classList.remove("flash");
  void $("viewport").offsetWidth;
  $("viewport").classList.add("flash");
});

$("restart").addEventListener("click", async () => {
  $("restart").disabled = true;
  try { await fetch("/restart", { method: "POST" }); } catch {}
  $("restart").disabled = false;
});

$("fullscreen").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("viewport").requestFullscreen();
});

$("stream").addEventListener("error", () => {
  setTimeout(() => { $("stream").src = "/video?retry=" + Date.now(); }, 2000);
});

setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString([], { hour12: false }); }, 1000);


// ============================================================
// 4. Slot map: compact grid of every stall
// ============================================================

function drawFloorPlan() {
  const slots = Object.entries(stats.slots);
  $("slots-total").textContent = "(" + stats.total_slots + " slots)";

  const width = $("plan").clientWidth - 24, height = $("plan").clientHeight - 24;
  let columns = 1, cell = 0;
  for (let perRow = 1; perRow <= slots.length; perRow++) {
    const rows = Math.ceil(slots.length / perRow);
    const size = Math.min(width / perRow, height / rows);
    if (size > cell) { columns = perRow; cell = size; }
  }
  $("plan").style.setProperty("--columns", columns);
  $("plan").style.setProperty("--cell", cell + "px");

  $("plan").innerHTML = slots.map(([name, slot]) => {
    const state = slot.occupied ? "occupied" : "free";
    const summary = slot.occupied
      ? `occupied for ${duration(slot.seconds)}`
      : `free for ${duration(slot.seconds)}`;

    return `
      <div class="plan-table plan-slot ${state}"
           role="img" aria-label="Slot ${safe(slotNumber(name))}, ${summary}">
        <div class="top">
          <b>${safe(slotNumber(name))}</b>
          ${slot.occupied
            ? `<span class="time">${duration(slot.seconds)}</span>`
            : `<span>Free</span>`}
        </div>
      </div>`;
  }).join("");
}


// ============================================================
// 5. Activity: the newest event under the video, and the full log
// ============================================================

function describe(event) {
  const slot = "Slot " + slotNumber(event.slot);
  if (event.type === "occupied") return [slot + " occupied", "car parked"];
  return [slot + " is free again", "parked " + duration(event.seconds)];
}

function drawLatestEvent() {
  const event = stats.events[0];
  if (!event) return;
  const [title, detail] = describe(event);
  $("event-dot").className = "dot" + (event.type === "occupied" ? " occupied" : "");
  $("event-text").textContent = title;
  $("event-detail").textContent = "• " + detail + " • " + clockTime(event.time);
}

function drawLog() {
  $("log-body").innerHTML = stats.events.map(event => `
    <tr>
      <td class="when">${clockTime(event.time)}</td>
      <td>Slot ${safe(slotNumber(event.slot))}</td>
      <td><span class="pill ${event.type === "occupied" ? "occupied" : "ready"}">${event.type === "occupied" ? "Occupied" : "Left"}</span></td>
      <td class="num">${event.cars}</td>
      <td class="num">${event.type === "left" ? duration(event.seconds) : "–"}</td>
    </tr>`).join("") || `<tr><td colspan="5" class="empty-note">Nothing has happened yet.</td></tr>`;
}


// ============================================================
// 6. Graphs, drawn by hand as SVG (no library needed)
// ============================================================

const charts = [
  { element: $("chart-cars"), key: "cars", unit: "cars", live: true, hoverX: null },
  { element: $("chart-occupied"), key: "occupied", unit: "slots", live: true, hoverX: null },
  { element: $("history-cars"), key: "cars", unit: "cars", live: false, hoverX: null },
  { element: $("history-occupied"), key: "occupied", unit: "slots", live: false, hoverX: null },
];

function redrawCharts() {
  if (!stats || !stats.ready) return;
  for (const chart of charts) drawChart(chart);
}

function drawChart(chart) {
  const padding = 16;
  const width = chart.element.clientWidth - padding * 2;
  if (width <= 0) return;
  const height = 180;
  const left = 26, right = 34, top = 10, bottom = 22;
  const plotWidth = width - left - right, plotHeight = height - top - bottom;

  let start, end, source;
  if (chart.live) {
    end = stats.now;
    start = end - stats.history_seconds;
    source = stats.history;
  } else {
    end = Date.now() / 1000;
    start = historyMinutes ? end - historyMinutes * 60 : (snapshots.length ? snapshots[0].time : end - 300);
    source = snapshots;
  }
  const points = source.filter(point => point.time >= start);

  const biggest = Math.max(0, ...points.map(point => point[chart.key]));
  const yMax = chart.key === "occupied" ? stats.total_slots || 1 : Math.max(4, Math.ceil(biggest / 4) * 4);

  const x = time => left + plotWidth * (time - start) / Math.max(1, end - start);
  const y = value => top + plotHeight * (1 - value / yMax);

  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${chart.unit} over time">`;

  for (const value of [0, yMax / 2, yMax]) {
    svg += `<line class="${value === 0 ? "baseline" : "gridline"}" x1="${left}" x2="${left + plotWidth}" y1="${y(value)}" y2="${y(value)}"/>`;
    svg += `<text class="tick" x="${left - 8}" y="${y(value) + 3}" text-anchor="end">${value}</text>`;
  }
  svg += `<text class="tick" x="${left}" y="${height - 4}">${chart.live ? "5 min" : duration(end - start)} ago</text>`;
  svg += `<text class="tick" x="${left + plotWidth}" y="${height - 4}" text-anchor="end">now</text>`;

  if (points.length < 2) {
    svg += `<text class="empty" x="${left + plotWidth / 2}" y="${top + plotHeight / 2}" text-anchor="middle">${chart.live ? "Collecting data…" : "Not enough saved yet for this period"}</text></svg>`;
    chart.element.innerHTML = svg;
    return;
  }

  let path = `M${x(points[0].time)},${y(points[0][chart.key])}`;
  for (const point of points.slice(1)) path += ` H${x(point.time)} V${y(point[chart.key])}`;
  const last = points[points.length - 1];

  svg += `<path class="area" d="${path} V${y(0)} H${x(points[0].time)} Z"/>`;
  svg += `<path class="line" d="${path}"/>`;
  svg += `<circle class="end-dot" cx="${x(last.time)}" cy="${y(last[chart.key])}" r="4"/>`;
  svg += `<text class="end-label" x="${x(last.time) + 9}" y="${y(last[chart.key]) + 4}">${last[chart.key]}</text>`;

  let tooltip = "";
  if (chart.hoverX !== null) {
    const time = start + (end - start) * (chart.hoverX - left) / plotWidth;
    const nearest = points.reduce((best, point) => Math.abs(point.time - time) < Math.abs(best.time - time) ? point : best);
    svg += `<line class="crosshair" x1="${x(nearest.time)}" x2="${x(nearest.time)}" y1="${top}" y2="${y(0)}"/>`;
    svg += `<circle class="hover-dot" cx="${x(nearest.time)}" cy="${y(nearest[chart.key])}" r="4"/>`;
    const onRight = x(nearest.time) > width / 2;
    const offset = (onRight ? width - x(nearest.time) : x(nearest.time)) + padding + 10;
    tooltip = `<div class="tooltip" style="${onRight ? "right" : "left"}:${offset}px">
      <b>${nearest[chart.key]}</b> ${chart.unit} • ${chart.live ? duration(end - nearest.time) + " ago" : clockTime(nearest.time)}</div>`;
  }

  chart.element.innerHTML = svg + "</svg>" + tooltip;
}

for (const chart of charts) {
  chart.element.addEventListener("mousemove", event => {
    chart.hoverX = event.clientX - chart.element.getBoundingClientRect().left - 16;
    if (stats && stats.ready) drawChart(chart);
  });
  chart.element.addEventListener("mouseleave", () => {
    chart.hoverX = null;
    if (stats && stats.ready) drawChart(chart);
  });
}
window.addEventListener("resize", () => {
  redrawCharts();
  if (stats && stats.ready) drawFloorPlan();
});


// ============================================================
// 7. History page, read from the database
// ============================================================

let historyMinutes = 5;
let snapshots = [];

function toSeconds(text) {
  return new Date(text.replace(" ", "T")).getTime() / 1000;
}

async function refreshHistory() {
  if ($("view-history").hidden) return;

  let visits, history;
  try {
    visits = await (await fetch("/visits")).json();
    history = await (await fetch("/history?minutes=" + historyMinutes)).json();
  } catch {
    return;
  }

  $("saved-count").textContent =
    `Saved in the database: ${visits.saved.visits} visits and ${visits.saved.snapshots} snapshots`;

  $("summary-body").innerHTML = visits.summary.map(row => `
    <tr>
      <td>Slot ${safe(slotNumber(row.slot_name))}</td>
      <td class="num">${row.visits}</td>
      <td class="num">${duration(row.average_seconds)}</td>
      <td class="num">${duration(row.longest_seconds)}</td>
    </tr>`).join("") || `<tr><td colspan="4" class="empty-note">No visits saved yet. A visit is saved when the car leaves the slot.</td></tr>`;

  $("visits-body").innerHTML = visits.visits.map(visit => `
    <tr>
      <td class="when">${safe(visit.ended)}</td>
      <td>Slot ${safe(slotNumber(visit.slot_name))}</td>
      <td class="num">${duration(visit.seconds)}</td>
    </tr>`).join("") || `<tr><td colspan="3" class="empty-note">No visits saved yet.</td></tr>`;

  snapshots = history.snapshots.map(row => ({ time: toSeconds(row.time), cars: row.cars, occupied: row.occupied_slots }));
  redrawCharts();
}

$("ranges").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  historyMinutes = Number(button.dataset.minutes);
  for (const other of $("ranges").children) other.classList.toggle("active", other === button);
  $("range-label").textContent = historyMinutes ? "Last " + button.textContent : "Everything saved";
  refreshHistory();
});


// ============================================================
// 8. Settings page
// ============================================================

const form = $("settings-form");
const message = $("settings-message");
let defaults = {};

function fillForm(values) {
  for (const [name, value] of Object.entries(values)) {
    if (form.elements[name]) form.elements[name].value = value;
  }
}

async function loadSettings() {
  const data = await (await fetch("/settings")).json();
  defaults = data.defaults;
  $("video-select").innerHTML = data.videos.map(video => `<option>${safe(video)}</option>`).join("");
  $("address").textContent = data.address;
  fillForm(data.settings);
}

form.addEventListener("submit", async event => {
  event.preventDefault();

  const values = {};
  for (const field of form.querySelectorAll("[name]")) {
    values[field.name] = field.name === "video" ? field.value : Number(field.value);
  }

  const response = await fetch("/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
  });

  if (response.ok) {
    message.className = "sub";
    message.textContent = "Saved. The changes are already in effect.";
  } else {
    const problem = (await response.json()).detail;
    message.className = "sub error";
    message.textContent = typeof problem === "string" ? problem
      : "Not saved: " + problem.map(item => item.loc[item.loc.length - 1].replaceAll("_", " ") + " – " + item.msg.toLowerCase()).join("; ");
  }
});

$("reset-defaults").addEventListener("click", () => {
  fillForm(defaults);
  message.className = "sub";
  message.textContent = "Defaults filled in. Press Save changes to apply them.";
});


// ============================================================
// Start everything
// ============================================================

showView();
loadSettings();
refresh();
setInterval(refresh, 1000);
setInterval(refreshHistory, 5000);
