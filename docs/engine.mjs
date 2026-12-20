// The browser and Python share model weights, the same 55 quadratic mass
// matrices and the same trust region. Only the eigensolver is different.
const zeros = (n) => new Float64Array(n);
const cents = 600 / Math.LN2;

// Cyclic Jacobi diagonalization of a small real symmetric matrix. Columns of
// U accumulate the same rotations, so the mode shapes are available too.
export function diagonalize(A, n) {
  const U = zeros(n * n);
  for (let i = 0; i < n; i++) U[i * n + i] = 1;
  for (let sweep = 0; sweep < 30; sweep++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = i * n,
          b = j * n;
        const off = A[a + j];
        if (Math.abs(off) < 2e-16) continue;
        changed = true;
        const tau = (A[b + j] - A[a + i]) / (2 * off);
        const t =
          (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t),
          s = t * c;
        A[a + i] -= t * off;
        A[b + j] += t * off;
        A[a + j] = A[b + i] = 0;
        for (let k = 0; k < n; k++) {
          const h = k * n;
          if (k !== i && k !== j) {
            const x = A[a + k],
              y = A[b + k];
            A[a + k] = A[h + i] = c * x - s * y;
            A[b + k] = A[h + j] = s * x + c * y;
          }
          const u = U[h + i],
            v = U[h + j];
          U[h + i] = c * u - s * v;
          U[h + j] = s * u + c * v;
        }
      }
    }
    if (!changed) break;
    if (sweep === 29) throw new Error("Jacobi iteration failed to converge");
  }
  const order = Array.from({ length: n }, (_, i) => i).sort(
    (i, j) => A[j * n + j] - A[i * n + i],
  );
  return order.slice(0, 8).map((i) => ({
    value: A[i * n + i],
    vector: zeros(n).map((_, k) => U[k * n + i]),
  }));
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// Solve the positive definite dual system (JJᵀ + λ²I)w = residual.
function step(J, residual, lambda, maxMove) {
  const L = J.map(() => zeros(J.length)),
    w = zeros(J.length);
  for (let i = 0; i < J.length; i++) {
    for (let j = 0; j <= i; j++) {
      const v = dot(J[i], J[j]) - dot(L[i], L[j]);
      L[i][j] = i === j ? Math.sqrt(v + lambda * lambda) : v / L[j][j];
    }
    w[i] = (residual[i] - dot(L[i], w)) / L[i][i];
  }
  for (let i = J.length - 1; i >= 0; i--) {
    for (let j = i + 1; j < J.length; j++) w[i] -= L[j][i] * w[j];
    w[i] /= L[i][i];
  }
  const dx = zeros(J[0].length);
  for (let i = 0; i < J.length; i++)
    for (let j = 0; j < dx.length; j++) dx[j] += J[i][j] * w[i];
  const factor = Math.max(1, Math.sqrt(dot(dx, dx)) / maxMove);
  return dx.map((v) => v / factor);
}

export function engine(net, k) {
  const { n, row, col, block, index, data, powers, angles } = k;
  const dim = powers.length;
  const grid = Array.from({ length: angles }, (_, j) =>
    powers.map((p, i) => {
      const t = (p * 2 * Math.PI * j) / angles;
      return i && i % 2 === 0 ? -Math.sin(t) : Math.cos(t);
    }),
  );
  const curvature = powers.map((p) => 0.5 * ((Math.PI * p) / angles) ** 2);
  const ii = index.map((v) => Math.floor(v / n)),
    jj = index.map((v) => v % n);
  const weight = data.map((a, h) => (ii[h] === jj[h] ? a : 2 * a));

  function bound(x) {
    return (
      dot(curvature, x.map(Math.abs)) - Math.min(...grid.map((g) => dot(g, x)))
    );
  }
  function project(x) {
    const scale = Math.max(1, bound(x) / k.limit);
    return x.map((v) => v / scale);
  }
  function propose(target) {
    let z = net.mean.map((m, i) => (target[i] - m) / net.scale[i]);
    net.layers.forEach(({ w, b }, i) => {
      if (i)
        z = z.map((v) => v / (1 + Math.exp(-Math.max(-80, Math.min(80, v)))));
      z = w.map((r, j) => dot(r, z) + b[j]);
    });
    return Array.from({ length: z.length / dim }, (_, i) =>
      project(z.slice(i * dim, (i + 1) * dim)),
    );
  }
  function solve(x) {
    const v = [1, ...x];
    const q = row.map((a, i) => v[a] * v[col[i]]);
    const A = zeros(n * n);
    for (let h = 0; h < index.length; h++) A[index[h]] += data[h] * q[block[h]];
    for (let i = 1; i < n; i++)
      for (let j = 0; j < i; j++) A[i * n + j] = A[j * n + i];
    const modes = diagonalize(A, n);
    const pitches = modes
      .slice(1)
      .map((m) => cents * Math.log(modes[0].value / m.value));
    const gradients = modes.map(({ value, vector: u }) => {
      const d = zeros(q.length),
        grad = zeros(dim);
      for (let h = 0; h < index.length; h++)
        d[block[h]] += u[ii[h]] * u[jj[h]] * weight[h];
      for (let i = 1; i < q.length; i++) {
        if (row[i]) grad[row[i] - 1] += (d[i] * v[col[i]]) / value;
        grad[col[i] - 1] += (d[i] * v[row[i]]) / value;
      }
      return grad;
    });
    const J = gradients
      .slice(1)
      .map((g) => g.map((a, i) => cents * (gradients[0][i] - a)));
    return { x, pitches, modes, J };
  }
  function refine(target, initial) {
    let x = initial,
      lambda = k.damping,
      best = null,
      raw;
    const history = [];
    for (let it = 0; it <= k.steps; it++) {
      const state = solve(x);
      const r = target.map((v, i) => v - state.pitches[i]);
      const error = Math.sqrt(dot(r, r) / r.length);
      const keep = !best || error < best.error;
      if (keep) best = { ...state, error, r };
      if (!it) raw = best;
      history.push(best.error);
      if (it === k.steps) break;
      if (it) lambda = Math.min(512, Math.max(0.5, lambda * (keep ? 0.6 : 3)));
      const dx = step(best.J, best.r, lambda, k.maxMove);
      x = project(best.x.map((v, i) => v + dx[i]));
    }
    return { ...best, history, raw };
  }
  function design(target) {
    return propose(target)
      .map((x) => refine(target, x))
      .sort((a, b) => a.error - b.error);
  }
  return { bound, project, solve, propose, design };
}
