import { engine } from "./engine.mjs";
import { makeGrid, surface } from "./surface.mjs";

const $ = (id) => document.getElementById(id);
const info = $("info");
for (const id of ["about", "explain"]) $(id).onclick = () => info.showModal();
$("close").onclick = () => info.close();
info.addEventListener("click", (event) => {
  if (event.target !== info) return;
  const r = info.getBoundingClientRect();
  if (
    event.clientX < r.left ||
    event.clientX > r.right ||
    event.clientY < r.top ||
    event.clientY > r.bottom
  )
    info.close();
});

function frequencies(drum) {
  return [196, ...drum.pitches.map((c) => 196 * 2 ** (c / 1200))];
}
let audio;
function play(drum, offset) {
  audio ??= new AudioContext();
  if (audio.state === "suspended") audio.resume();
  const t = audio.currentTime + offset + 0.012;
  frequencies(drum).forEach((f, i) => {
    const oscillator = audio.createOscillator(),
      gain = audio.createGain();
    oscillator.frequency.value = f;
    const length = 1.35 / (1 + 0.12 * i);
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.18 / (1 + 0.38 * i), t + 0.003);
    gain.gain.exponentialRampToValueAtTime(0.00001, t + length);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(t);
    oscillator.stop(t + length + 0.02);
  });
}

async function load(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error("Failed to load " + name);
  return response.json();
}

async function init() {
  const [model, k] = await Promise.all([
    load("model.json"),
    load("solver.json"),
  ]);
  const solver = engine(model, k),
    grid = makeGrid(k);
  const plots = [
    surface($("left"), grid, "warm"),
    surface($("right"), grid, "cool"),
  ];
  const buttons = [...document.querySelectorAll("#candidates button")];
  let source,
    matches,
    selected = 0,
    mode = 5;
  function current() {
    return $("refine").getAttribute("aria-checked") === "true"
      ? matches[selected]
      : matches[selected].raw;
  }
  $("refine").onclick = () => {
    $("refine").setAttribute(
      "aria-checked",
      $("refine").getAttribute("aria-checked") !== "true",
    );
    render();
  };
  function render() {
    const design = current();
    plots[0].update(source, mode);
    plots[1].update(design, mode);
    $("freqA").textContent = frequencies(source)[mode].toFixed(2);
    $("freqB").textContent = frequencies(design)[mode].toFixed(2);
    $("error").textContent =
      design.error < 0.001 ? "<0.001" : design.error.toFixed(3);
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === selected));
    [...$("modes").children].forEach((b, i) =>
      b.setAttribute("aria-pressed", i === mode),
    );
  }
  function generate(x) {
    source = solver.solve(solver.project(x));
    matches = solver.design(source.pitches);
    selected = 0;
    render();
  }
  buttons.forEach(
    (b, i) =>
      (b.onclick = () => {
        selected = i;
        render();
      }),
  );
  for (let i = 0; i < 8; i++) {
    const b = document.createElement("button");
    b.textContent = i + 1;
    b.setAttribute("aria-label", "Mode " + (i + 1));
    b.onclick = () => {
      mode = i;
      render();
    };
    $("modes").append(b);
  }
  $("generate").onclick = () => {
    const x = k.powers.map((p) => (Math.random() - 0.5) * (2 / p) ** 0.85);
    const s = (0.53 + 0.37 * Math.random()) / Math.max(1e-9, solver.bound(x));
    generate(x.map((v) => v * s));
  };
  const playButtons = document.querySelectorAll(".play"),
    timers = [];
  function strike(index, delay = 0) {
    play(index === 0 ? source : current(), delay);
    plots[index].strike(delay * 1000);
    clearTimeout(timers[index]);
    const btn = playButtons[index];
    const highlight = () => {
      btn.classList.add("active");
      timers[index] = setTimeout(() => btn.classList.remove("active"), 650);
    };
    timers[index] = setTimeout(highlight, delay * 1000);
  }
  document
    .querySelectorAll("[data-strike]")
    .forEach((b) => (b.onclick = () => strike(+b.dataset.strike)));
  $("compare").onclick = () => {
    strike(0);
    strike(1, 1.1);
  };
  document.addEventListener("keydown", (event) => {
    if (
      info.open ||
      event.repeat ||
      event.metaKey ||
      event.ctrlKey ||
      event.altKey
    )
      return;
    const key = event.key.toLowerCase();
    if (key === "a" || key === "b") strike(key === "a" ? 0 : 1);
  });
  generate([
    0.37432, 0.1412, 0.0628, -0.31639, 0.24669, -0.06644, 0.13955, 0.0656,
    0.07125,
  ]);
  $("lab").setAttribute("aria-busy", "false");
  $("status").textContent = "";
  $("generate").disabled = $("compare").disabled = $("refine").disabled = false;
}
init().catch((error) => {
  console.error(error);
  $("status").textContent =
    "Couldn’t start the simulation. Reload this page over HTTP or HTTPS.";
});
