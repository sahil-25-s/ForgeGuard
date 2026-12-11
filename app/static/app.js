const app = {
  machineId: null,
  samples: [],
  bins: [],
  segments: [],
  index: 0,
  playing: false,
  ready: false,
  timer: null,
  activeStart: null,
  incident: null,
  explainRequest: 0,
  liveMode: false,
  liveSamples: [],
  liveTimer: null,
};

const play = document.getElementById("play");
const liveButton = document.getElementById("live");
const liveStatus = document.getElementById("live-status");
const liveAge = document.getElementById("live-age");
const rate = document.getElementById("rate");
const scrub = document.getElementById("scrub");
const clock = document.getElementById("clock");
const kind = document.getElementById("kind");
const readings = document.getElementById("readings");
const model = document.getElementById("model");
const events = document.getElementById("events");
const eventCount = document.getElementById("event-count");
const frame = document.getElementById("machine");
const strip = document.getElementById("strip");
const incidentTitle = document.getElementById("incident-title");
const incidentRange = document.getElementById("incident-range");
const incidentSentence = document.getElementById("incident-sentence");
const incidentExplanation = document.getElementById("incident-explanation");
const incidentActions = document.getElementById("incident-actions");
const incidentBack = document.getElementById("incident-back");

const CHARTS = [
  { id: "chart-temp", key: "motor_temperature_c", color: "#e08a2c" },
  { id: "chart-vib", key: "vibration_g", color: "#c084fc" },
  { id: "chart-current", key: "motor_current_a", color: "#7aa2f7" },
  { id: "chart-glue", key: "glue_temperature_c", color: "#3dbeb6" },
];

const LABELS = {
  NONE: "Running",
  MOTOR_OVERLOAD: "Motor overload",
  HIGH_VIBRATION: "High vibration",
  OVERHEATING: "Overheating",
  JAM: "Jam",
  GLUE_ABNORMALITY: "Glue fault",
};

const COLORS = {
  NONE: "#3d4a38",
  MOTOR_OVERLOAD: "#e08a2c",
  HIGH_VIBRATION: "#c084fc",
  OVERHEATING: "#e15b3a",
  JAM: "#d6a35c",
  GLUE_ABNORMALITY: "#3dbeb6",
};

function labelOf(code) {
  return LABELS[code] || code;
}

function show(sample) {
  const fault = sample.predicted && sample.predicted !== "NONE";
  kind.textContent = app.liveMode && !fault ? "Live" : labelOf(sample.predicted);
  kind.classList.toggle("fault", fault);
  clock.textContent = sample.t.slice(11);
  readings.textContent = [
    `${sample.feeder_speed_mpm.toFixed(0)} m/min`,
    `${sample.motor_temperature_c.toFixed(1)} °C`,
    `${sample.vibration_g.toFixed(2)} g`,
    `${sample.motor_current_a.toFixed(1)} A`,
    `${sample.production_rate.toFixed(0)} /min`,
  ].join("   ");
  scrub.value = String(app.index);
  if (app.ready && frame.contentWindow) {
    frame.contentWindow.postMessage({ type: "forgeguard-sample", sample }, "*");
  }
}

function chartRows() {
  return app.liveMode ? app.liveSamples : app.samples;
}

function windowBounds() {
  if (app.liveMode) {
    const last = Math.max(0, app.liveSamples.length - 1);
    return [0, last];
  }
  if (app.incident) return [app.incident.from, app.incident.to];
  const last = app.samples.length - 1;
  let from = app.index - 300;
  let to = app.index + 300;
  if (from < 0) {
    to -= from;
    from = 0;
  }
  if (to > last) {
    from -= to - last;
    to = last;
  }
  return [Math.max(0, from), to];
}

function drawCharts() {
  const rows = chartRows();
  if (!rows.length) return;
  const [from, to] = windowBounds();
  const count = to - from + 1;
  for (const spec of CHARTS) {
    const canvas = document.getElementById(spec.id);
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) continue;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    let min = Infinity;
    let max = -Infinity;
    for (let i = from; i <= to; i += 1) {
      const value = rows[i][spec.key];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    const span = max - min || 1;
    const yOf = (value) => 6 + (1 - (value - min) / span) * (height - 12);
    const xOf = (index) => ((index - from) / Math.max(1, count - 1)) * width;

    let bandStart = from;
    let bandLabel = rows[from].predicted;
    for (let i = from + 1; i <= to + 1; i += 1) {
      const next = i <= to ? rows[i].predicted : null;
      if (next === bandLabel) continue;
      if (bandLabel && bandLabel !== "NONE") {
        ctx.fillStyle = COLORS[bandLabel] || "#888";
        ctx.globalAlpha = 0.22;
        ctx.fillRect(xOf(bandStart), 0, Math.max(1, xOf(i - 1) - xOf(bandStart)), height);
        ctx.globalAlpha = 1;
      }
      bandStart = i;
      bandLabel = next;
    }

    ctx.beginPath();
    ctx.strokeStyle = spec.color;
    ctx.lineWidth = 1.5;
    for (let i = from; i <= to; i += 1) {
      const x = xOf(i);
      const y = yOf(rows[i][spec.key]);
      if (i === from) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const cursor = xOf(app.liveMode ? rows.length - 1 : app.index);
    ctx.strokeStyle = "#f4efe6";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cursor, 0);
    ctx.lineTo(cursor, height);
    ctx.stroke();
  }
}

function drawStrip() {
  const width = strip.clientWidth;
  const height = strip.clientHeight;
  if (!width || !app.bins.length) return;
  const ratio = window.devicePixelRatio || 1;
  strip.width = Math.round(width * ratio);
  strip.height = Math.round(height * ratio);
  const ctx = strip.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const slot = width / app.bins.length;
  for (let i = 0; i < app.bins.length; i += 1) {
    ctx.fillStyle = COLORS[app.bins[i].predicted] || "#3d4a38";
    ctx.fillRect(i * slot, 0, Math.ceil(slot), height);
  }
  const last = Math.max(1, app.samples.length - 1);
  if (app.incident) {
    const x0 = (app.incident.from / last) * width;
    const x1 = (app.incident.to / last) * width;
    ctx.strokeStyle = "#f4efe6";
    ctx.strokeRect(x0, 1, Math.max(2, x1 - x0), height - 2);
  }
  const x = (app.index / last) * width;
  ctx.fillStyle = "#f4efe6";
  ctx.fillRect(x - 1, 0, 2, height);
}

function markActive() {
  const stamp = app.samples[app.index].t;
  let current = null;
  for (const row of events.querySelectorAll("button")) {
    const on = row.dataset.start <= stamp && stamp <= row.dataset.end;
    row.classList.toggle("on", on);
    if (on) current = row;
  }
  if (current && current.dataset.start !== app.activeStart) {
    app.activeStart = current.dataset.start;
    current.scrollIntoView({ block: "nearest" });
  }
  if (!current) app.activeStart = null;
}

function sync() {
  if (!app.samples.length) return;
  show(app.samples[app.index]);
  drawCharts();
  drawStrip();
  markActive();
}

function stop() {
  app.playing = false;
  play.textContent = "Play";
  if (app.timer) {
    clearInterval(app.timer);
    app.timer = null;
  }
}

function playbackEnd() {
  return app.incident ? app.incident.to : app.samples.length - 1;
}

function start() {
  if (!app.samples.length) return;
  if (app.index >= playbackEnd()) app.index = app.incident ? app.incident.from : 0;
  app.playing = true;
  play.textContent = "Pause";
  const stepMs = 100;
  app.timer = setInterval(() => {
    const step = Math.max(1, Math.round(Number(rate.value) * (stepMs / 1000)));
    app.index = Math.min(playbackEnd(), app.index + step);
    sync();
    if (app.index >= playbackEnd()) stop();
  }, stepMs);
}

function seekStamp(stamp) {
  let lo = 0;
  let hi = app.samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (app.samples[mid].t < stamp) lo = mid + 1;
    else hi = mid;
  }
  app.index = lo;
  sync();
}

function applyScrubRange() {
  if (!app.samples.length) return;
  if (app.incident) {
    scrub.min = String(app.incident.from);
    scrub.max = String(app.incident.to);
    return;
  }
  scrub.min = "0";
  scrub.max = String(app.samples.length - 1);
}

function indexAt(stamp) {
  let lo = 0;
  let hi = app.samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (app.samples[mid].t < stamp) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function describeIncident(segment, from, to) {
  const slice = app.samples.slice(from, to + 1).filter((row) => row.predicted === segment.type);
  const focus = slice.length ? slice : app.samples.slice(from, to + 1);
  const first = focus[0];
  const feederMin = Math.min(...focus.map((row) => row.feeder_speed_mpm));
  const prodMin = Math.min(...focus.map((row) => row.production_rate));
  const tempStart = focus[0].motor_temperature_c;
  const tempEnd = focus[focus.length - 1].motor_temperature_c;
  const tempMax = Math.max(...focus.map((row) => row.motor_temperature_c));
  const vibMax = Math.max(...focus.map((row) => row.vibration_g));
  const ampMax = Math.max(...focus.map((row) => row.motor_current_a));
  const glueMin = Math.min(...focus.map((row) => row.glue_temperature_c));
  const glueMax = Math.max(...focus.map((row) => row.glue_temperature_c));
  const seconds = segment.seconds;
  if (segment.type === "JAM") {
    return `Feeder speed fell from ${first.feeder_speed_mpm.toFixed(0)} to ${feederMin.toFixed(0)} m/min and output dropped to ${prodMin.toFixed(0)} a minute. The model called this a jam for ${seconds} seconds.`;
  }
  if (segment.type === "OVERHEATING") {
    return `Motor temperature moved from ${tempStart.toFixed(1)} °C to ${tempEnd.toFixed(1)} °C and peaked at ${tempMax.toFixed(1)} °C. The model called this overheating for ${seconds} seconds.`;
  }
  if (segment.type === "HIGH_VIBRATION") {
    return `Vibration reached ${vibMax.toFixed(2)} g while the feeder was near ${first.feeder_speed_mpm.toFixed(0)} m/min. The model called this high vibration for ${seconds} seconds.`;
  }
  if (segment.type === "MOTOR_OVERLOAD") {
    return `Motor current peaked at ${ampMax.toFixed(1)} A from ${first.motor_current_a.toFixed(1)} A at the start of the call. The model called this a motor overload for ${seconds} seconds.`;
  }
  if (segment.type === "GLUE_ABNORMALITY") {
    return `Glue temperature swung between ${glueMin.toFixed(1)} °C and ${glueMax.toFixed(1)} °C, away from the 166 °C running point. The model called this a glue fault for ${seconds} seconds.`;
  }
  return `The model called ${labelOf(segment.type)} for ${seconds} seconds.`;
}

function closeIncident() {
  app.incident = null;
  app.explainRequest += 1;
  document.body.classList.remove("incident");
  document.getElementById("incident").hidden = true;
  applyScrubRange();
}

async function loadExplanation(segment, requestId) {
  incidentExplanation.textContent = "Asking Gemini 3.1 Flash Lite…";
  incidentActions.replaceChildren();
  const response = await fetch("/api/incident", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      machine_id: app.machineId,
      start: segment.start,
      type: segment.type,
    }),
  });
  if (requestId !== app.explainRequest) return;
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    incidentExplanation.textContent = payload.detail || "Gemini could not explain this incident.";
    return;
  }
  incidentExplanation.textContent = payload.explanation;
  for (const item of payload.recommendations || []) {
    const line = document.createElement("li");
    line.textContent = item;
    incidentActions.appendChild(line);
  }
}

function openIncident(segment) {
  stop();
  const origin = indexAt(segment.start);
  const from = Math.max(0, origin - 10);
  const to = Math.min(app.samples.length - 1, from + 59);
  app.incident = { from, to, segment };
  app.index = origin;
  if (app.liveMode) stopLive();
  document.body.classList.add("incident");
  document.getElementById("incident").hidden = false;
  incidentTitle.textContent = labelOf(segment.type);
  incidentRange.textContent = `${app.samples[from].t.slice(11)} – ${app.samples[to].t.slice(11)}`;
  incidentSentence.textContent = describeIncident(segment, from, to);
  applyScrubRange();
  sync();
  const requestId = ++app.explainRequest;
  loadExplanation(segment, requestId).catch((error) => {
    if (requestId !== app.explainRequest) return;
    incidentExplanation.textContent = error.message;
  });
}

function renderEvents() {
  events.replaceChildren();
  eventCount.textContent = String(app.segments.length);
  for (const segment of app.segments) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.start = segment.start;
    button.dataset.end = segment.end;
    const name = document.createElement("span");
    name.textContent = labelOf(segment.type);
    name.style.color = COLORS[segment.type] || "#f4efe6";
    const when = document.createElement("span");
    when.className = "when";
    when.textContent = `${segment.start.slice(11, 16)} · ${segment.seconds}s`;
    button.append(name, when);
    button.addEventListener("click", () => openIncident(segment));
    events.appendChild(button);
  }
}

async function selectMachine(id) {
  stop();
  closeIncident();
  app.machineId = id;
  app.index = 0;
  app.activeStart = null;
  const [playback, timeline] = await Promise.all([
    fetch(`/api/playback?machine_id=${encodeURIComponent(id)}`).then((response) => {
      if (!response.ok) throw new Error("Could not load this line");
      return response.json();
    }),
    fetch(`/api/timeline?machine_id=${encodeURIComponent(id)}`).then((response) => {
      if (!response.ok) throw new Error("Could not load detections");
      return response.json();
    }),
  ]);
  app.samples = playback.samples;
  app.bins = timeline.bins;
  app.segments = timeline.segments;
  applyScrubRange();
  renderEvents();
  sync();
}

function stopLive() {
  app.liveMode = false;
  liveButton.classList.remove("active");
  liveButton.textContent = "Live";
  document.body.classList.remove("live");
  document.getElementById("live-panel").hidden = true;
  if (app.liveTimer) {
    clearInterval(app.liveTimer);
    app.liveTimer = null;
  }
}

async function pollLive() {
  const response = await fetch("/api/live");
  if (!app.liveMode) return;
  const payload = await response.json();
  if (!payload.sample) {
    liveStatus.textContent = "Waiting for the board";
    liveAge.textContent = "No reading yet";
    return;
  }
  const fresh = payload.age_seconds < 30;
  liveStatus.textContent = fresh ? "Receiving" : "Board is quiet";
  liveAge.textContent = `Updated ${payload.age_seconds}s ago`;
  if (!fresh) return;
  app.liveSamples.push(payload.sample);
  if (app.liveSamples.length > 60) app.liveSamples.shift();
  show(payload.sample);
  drawCharts();
}

function startLive() {
  stop();
  closeIncident();
  app.liveMode = true;
  app.liveSamples = [];
  liveButton.classList.add("active");
  liveButton.textContent = "Recorded";
  document.body.classList.add("live");
  document.getElementById("live-panel").hidden = false;
  liveStatus.textContent = "Waiting for the board";
  liveAge.textContent = "No reading yet";
  pollLive().catch((error) => {
    liveStatus.textContent = error.message;
  });
  app.liveTimer = setInterval(() => {
    pollLive().catch((error) => {
      liveStatus.textContent = error.message;
    });
  }, 700);
}

play.addEventListener("click", () => {
  if (app.liveMode) return;
  if (app.playing) stop();
  else start();
});

liveButton.addEventListener("click", () => {
  if (app.liveMode) {
    stopLive();
    sync();
    return;
  }
  startLive();
});

rate.addEventListener("change", () => {
  if (!app.playing) return;
  stop();
  start();
});

scrub.addEventListener("input", () => {
  app.index = Number(scrub.value);
  sync();
});

incidentBack.addEventListener("click", () => {
  closeIncident();
  sync();
});

strip.addEventListener("click", (event) => {
  if (!app.samples.length) return;
  const bounds = strip.getBoundingClientRect();
  const ratio = (event.clientX - bounds.left) / bounds.width;
  app.index = Math.round(Math.min(1, Math.max(0, ratio)) * (app.samples.length - 1));
  sync();
});

window.addEventListener("resize", () => {
  drawCharts();
  drawStrip();
});

window.addEventListener("message", (event) => {
  if (!event.data || event.data.type !== "forgeguard-ready") return;
  app.ready = true;
  sync();
});

async function boot() {
  const response = await fetch("/api/overview");
  if (!response.ok) throw new Error("Could not load the lines");
  const overview = await response.json();
  const name = String(overview.model_name || "model").replaceAll("_", " ");
  model.textContent = name;
  const machine = overview.machines[0];
  if (!machine) throw new Error("No line is loaded");
  await selectMachine(machine.id);
}

boot().catch((error) => {
  kind.textContent = error.message;
  kind.classList.add("fault");
});
