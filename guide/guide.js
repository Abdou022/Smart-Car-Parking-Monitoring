// Shared by every page of the guide: the side menu, the picture pop-up, and optional graphs.

const COURSE = [
  { title: "Phase 1 · Python basics", page: "phase-1.html", steps: [
    { title: "YOLO basics", page: "p1-1-yolo-basics.html" },
    { title: "Car detection", page: "p1-2-car-detection.html" },
    { title: "Car counting", page: "p1-3-car-counting.html" },
    { title: "Capacity readout", page: "p1-4-capacity-readout.html" },
  ]},
  { title: "Phase 2 · Slot logic", page: "phase-2.html", steps: [
    { title: "Slot timer", page: "p2-5-slot-timer.html" },
  ]},
  { title: "Phase 3 · Browser dashboard", page: "phase-3.html", steps: [
    { title: "Video in browser", page: "p3-1-video-in-browser.html" },
    { title: "Full dashboard", page: "p3-4-full-dashboard.html" },
  ]},
];


const thisPage = document.body.dataset.page;
const menu = document.getElementById("contents");

function menuLink(title, page, className) {
  if (!page) return `<span class="${className}">${title}</span>`;
  const current = page === thisPage ? ' aria-current="page"' : "";
  return `<a class="${className}" href="${page}"${current}>${title}</a>`;
}

menu.innerHTML = `
  <button type="button" class="menu-button" id="hide-menu">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 6l-6 6 6 6"/></svg>
    Hide menu
  </button>
  <p class="course-name">Car Parking Analysis with YOLO</p>
  <p class="course-sub">Course guide</p>
  ${menuLink("Course map", "index.html", "map-link")}
  ${menuLink("At a glance", "overview.html", "map-link")}
  ${menuLink("Setup", "setup.html", "map-link")}
  ${COURSE.map(phase => `
    <h2>${menuLink(phase.title, phase.page, "phase-link")}</h2>
    <ol>${phase.steps.map(step => `<li>${menuLink(step.title, step.page, "")}</li>`).join("")}</ol>
  `).join("")}`;

const layout = document.querySelector(".layout");

function setMenuHidden(hidden) {
  layout.classList.toggle("menu-hidden", hidden);
  try { localStorage.setItem("guide-menu-hidden", hidden ? "1" : "0"); } catch {}
}

document.getElementById("hide-menu").addEventListener("click", () => {
  setMenuHidden(true);
  document.getElementById("show-menu").focus();
});
document.getElementById("show-menu").addEventListener("click", () => {
  setMenuHidden(false);
  document.getElementById("hide-menu").focus();
});

try {
  if (localStorage.getItem("guide-menu-hidden") === "1") layout.classList.add("menu-hidden");
} catch {}


const zoom = document.getElementById("zoom");

function openZoom(image) {
  document.getElementById("zoom-image").src = image.src;
  document.getElementById("zoom-image").alt = image.alt;
  document.getElementById("zoom-caption").textContent = image.alt;
  zoom.showModal();
}

for (const image of document.querySelectorAll(".guide img:not(.anatomy img):not(.step-card img)")) {
  image.classList.add("zoomable");
  image.tabIndex = 0;
  image.setAttribute("role", "button");
  image.setAttribute("aria-label", "Enlarge picture: " + image.alt);
  image.addEventListener("click", event => {
    event.preventDefault();
    openZoom(image);
  });
  image.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openZoom(image); }
  });
}

zoom.addEventListener("click", () => zoom.close());
