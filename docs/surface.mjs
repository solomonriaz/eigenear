// A ruled surface sampled on the unit disk. Every vertex is transformed by
// the same analytic map used by the solver. Height is the selected mode,
// normalized for display. No prerecorded images or animation frames.
const nx = 144,
  ny = 100;
const count = (nx + 1) * (ny + 1);
const array = () => new Float32Array(count);
const tilt = 0.52,
  amplitude = 0.42;

export function makeGrid(k) {
  const x = array(),
    y = array();
  const basis = k.radial.map(() => array());
  const angle = -0.32,
    c = Math.cos(angle),
    s = Math.sin(angle);
  let index = 0;
  for (let j = 0; j <= ny; j++) {
    const v = (2 * j) / ny - 1,
      half = Math.sqrt(1 - v * v);
    for (let i = 0; i <= nx; i++, index++) {
      const u = ((2 * i) / nx - 1) * half;
      x[index] = u * c - v * s;
      y[index] = v * c + u * s;
      const theta = Math.atan2(y[index], x[index]);
      const r = Math.min(1, Math.hypot(u, v)) * 128;
      const h = Math.min(127, Math.floor(r)),
        t = r - h;
      k.radial.forEach(([order, sine, radial], l) => {
        const trig = sine ? Math.sin(order * theta) : Math.cos(order * theta);
        basis[l][index] = (radial[h] * (1 - t) + radial[h + 1] * t) * trig;
      });
    }
  }
  function geometry(shape) {
    const X = array(),
      Y = array();
    for (let i = 0; i < count; i++) {
      const a = x[i],
        b = y[i];
      let re = a * a - b * b,
        im = 2 * a * b,
        xx = a,
        yy = b;
      for (let l = 2; l <= 6; l++) {
        [re, im] = [a * re - b * im, a * im + b * re];
        const cr = l === 2 ? shape[0] : shape[2 * l - 5];
        const ci = l === 2 ? 0 : shape[2 * l - 4];
        xx += (cr * re - ci * im) / (l + 1);
        yy += (ci * re + cr * im) / (l + 1);
      }
      X[i] = xx * c + yy * s;
      Y[i] = (yy * c - xx * s) * tilt;
    }
    return { X, Y };
  }
  function height(mode) {
    const z = array();
    let max = 0;
    for (let i = 0; i < count; i++) {
      let value = 0;
      for (let j = 0; j < basis.length; j++)
        value += basis[j][i] * mode.vector[j];
      z[i] = value;
      if (Math.abs(value) > Math.abs(max)) max = value;
    }
    // Sign is arbitrary. Choose a consistent crest so a recompute never
    // flips a mode just because an eigenvector's sign changed.
    return z.map((z) => (z * amplitude) / max);
  }
  return { geometry, height };
}

export function surface(canvas, grid, hue) {
  const ctx = canvas.getContext("2d");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const warm = hue === "warm";
  const colors = warm
    ? ["#ff7142", "#ff9a60", "#ffcca0", "#ff8652", "#fb693b"]
    : ["#7581ff", "#9f9aff", "#dcd6ff", "#9991ff", "#817aff"];
  let X, Y, z, state, mode, frame, start;
  function draw(scaleZ = 1) {
    if (!state) return;
    const rect = canvas.getBoundingClientRect();
    const density = Math.max(1.5, Math.min(2.5, window.devicePixelRatio));
    const width = Math.round(rect.width * density),
      height = Math.round(rect.height * density);
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const w = width / density,
      h = height / density;
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const xmin = Math.min(...X),
      xmax = Math.max(...X);
    const depth = Y.map((v, i) => v - z[i]);
    const ymin = Math.min(...depth),
      ymax = Math.max(...depth);
    const size = Math.min(
      (w * 0.86) / (xmax - xmin),
      (h * 0.88) / (ymax - ymin),
    );
    const cx = w / 2 - (size * (xmin + xmax)) / 2,
      cy = h / 2 - (size * (ymin + ymax)) / 2;
    const px = X.map((x) => cx + x * size),
      py = Y.map((y, i) => cy + (y - z[i] * scaleZ) * size);
    const ink = ctx.createLinearGradient(0, 0, 0, h);
    colors.forEach((color, i) =>
      ink.addColorStop(i / (colors.length - 1), color),
    );
    ctx.lineJoin = "round";
    // Paint far-to-near strips with partial occlusion at folds.
    ctx.strokeStyle = ink;
    const thin = Math.min(0.94, Math.max(0.62, w / 550));
    for (let row = 1; row <= ny; row++) {
      const i = row * (nx + 1),
        last = i + nx;
      ctx.beginPath();
      ctx.moveTo(px[i], py[i]);
      for (let j = i + 1; j <= last; j++) ctx.lineTo(px[j], py[j]);
      for (let j = i - 1; j >= i - nx - 1; j--) ctx.lineTo(px[j], py[j]);
      ctx.closePath();
      ctx.fillStyle = warm ? "rgba(46,20,11,.68)" : "rgba(27,23,56,.68)";
      ctx.fill();
      ctx.lineWidth = thin;
      ctx.globalAlpha = 0.87;
      ctx.beginPath();
      ctx.moveTo(px[i], py[i]);
      for (let j = i + 1; j <= last; j++) ctx.lineTo(px[j], py[j]);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    ctx.globalCompositeOperation = "lighter";
    ctx.lineWidth = 0.58;
    ctx.globalAlpha = 0.39;
    ctx.beginPath();
    for (let i = 1; i < nx; i += 2) {
      ctx.moveTo(px[i], py[i]);
      for (let j = i + nx + 1; j < count; j += nx + 1) ctx.lineTo(px[j], py[j]);
    }
    ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < count; i += nx + 1) ctx.lineTo(px[i], py[i]);
    for (let i = count - 1; i >= 0; i -= nx + 1) ctx.lineTo(px[i], py[i]);
    ctx.closePath();
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 1.3;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }
  function update(drum, selected) {
    if (state !== drum || selected !== mode) {
      cancelAnimationFrame(frame);
      if (state !== drum) ({ X, Y } = grid.geometry(drum.x));
      state = drum;
      mode = selected;
      z = grid.height(drum.modes[selected]);
      draw();
    }
  }
  function strike(delay = 0) {
    if (reduced.matches) return;
    cancelAnimationFrame(frame);
    start = performance.now() + delay;
    function vibrate(t) {
      const dt = (t - start) / 1000;
      if (dt > 1.12) return draw();
      if (dt >= 0) draw(1 - 0.8 * Math.sin(27 * dt) * Math.exp(-4.6 * dt));
      frame = requestAnimationFrame(vibrate);
    }
    frame = requestAnimationFrame(vibrate);
  }
  new ResizeObserver(() => draw()).observe(canvas);
  return { update, strike };
}
