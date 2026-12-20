# From eight pitches to a drumhead

A frequency spectrum can be ambiguous. Gordon, Webb and Wolpert constructed [different planar domains with identical Dirichlet spectra](https://arxiv.org/abs/math/9207215). Eigenear asks a narrower design question. Given just the first eight frequencies of an ideal membrane, how close can a second membrane get within a small number of simulations?

A small residual only establishes a match on those seven normalized intervals at the chosen solver resolution. The model makes no uniqueness claim. Multiple proposals can even converge to equivalent shapes.

## Geometry

The unknown outline is the image of the unit circle under a polynomial map with nine real degrees of freedom.

$$
f(z)=z+\sum_{k=2}^{6}\frac{a_k}{k+1}z^{k+1},
\qquad a_2\in\mathbb R,\quad a_3,\ldots,a_6\in\mathbb C.
$$

The coefficient vector stores $a_2$ followed by the real and imaginary parts of each subsequent coefficient. The linear term fixes the conformal scale and the real $a_2$ fixes a rotation. For generating data, we also fold the signs of the first three real coordinates using rotations and reflections.

Every generated or predicted map must satisfy $\mathrm{Re}\, f'(z)\geq 0.06$ on the disk. To see why this prevents self-intersections, take any two distinct points. The divided difference of their images is the average derivative along the segment between them. Its real part is positive, so the images differ.

The maximum of $1-\mathrm{Re}\, f'$ occurs on the boundary. The code samples 128 equally spaced angles. It adds a bound on the interpolation error from the nearest sample to a true maximum, where the first angular derivative vanishes.

$$
b(x)=\max_j (1-\mathrm{Re}\, f'(e^{i\theta_j}))
+\frac12\left(\frac{\pi}{128}\right)^2\sum_l k_l^2 |x_l|.
$$

Here $k_l$ is the power associated with real coordinate $x_l$. Scaling the vector by $1/\max(1,b(x)/0.94)$ enforces the constraint between grid points too. This sufficient condition excludes some valid shapes.

## Forward problem

A uniform fixed membrane satisfies $-\Delta u=\lambda u$ with zero boundary values. Under a conformal change of variables the Dirichlet energy stays unchanged, while the mass integral acquires a factor $|f'|^2$. Use real [circular drum modes](https://math.iit.edu/~fass/Notes461_Ch7Print.pdf) on the unit disk.

$$
\phi_{mn}=C_{mn}J_m(j_{mn} r)\cos(m\theta)
$$

Include the sine partner for $m>0$. Each $j_{mn}$ is a positive zero of the Bessel function $J_m$. Scale the functions so their gradients are orthonormal. In these coordinates the stiffness matrix is the identity and the mass matrix is

$$
M_{ij}(x)=\int_D\phi_i\phi_j\, |f'(z)|^2\,dA.
$$

The largest eigenvalues $\mu_i$ of $M$ give the smallest approximate membrane eigenvalues $1/\mu_i$. The model sees seven relative pitches in cents.

$$
y_i=1200\log_2(\nu_i/\nu_1)=600\log_2(\mu_1/\mu_i),\quad i=2,\ldots,8.
$$

**Precomputation.** The mass matrix depends quadratically on the augmented vector $[1,x]$. Integrate the 55 distinct products once using radial Gauss–Legendre quadrature and a periodic angular rule that covers the full Fourier bandwidth. A matrix assembly then reduces to a weighted sum. The cutoff $j_{mn}\leq13$ gives 34 basis functions. The accuracy check uses $j_{mn}\leq21$ and 100 functions.

[Python implementation](eigenear/physics.py) · [Browser implementation](docs/engine.mjs) · [Precomputed sparse matrices and radial tables](docs/solver.json)

## Inverse model

The network standardizes inputs using training statistics. It has three hidden layers of 96 units with SiLU activations, then a linear output with three groups of nine coordinates. For each candidate, project the coordinates into the valid region and compute its pitch residual $r_h$ through the solver.

$$
d_h=\sqrt{1+\frac{1}{7}\sum_i r_{hi}^2},\qquad
L=\mathrm{mean}_h(d_h)+0.5\min_h d_h+20\,\mathrm{mean}_h[\max(0,b(x_h)-0.94)^2].
$$

The last term uses the unprojected coefficients. The mean term trains all three proposals, while the minimum rewards whichever head fits a target best. No shape labels enter this loss. The supervised baseline uses the same hidden layers, a single nine-coordinate output, mean squared coefficient error and a unit-weight bound penalty.

**Local refinement.** For simple eigenvalues with unit eigenvectors $u_i$, the derivative is $d\mu_i=u_i^T(dM)u_i$. Applying the log-ratio derivative gives a $7\times9$ Jacobian $J$. Each proposal takes four damped updates of the form

$$
\Delta x=J^T(JJ^T+\alpha^2I)^{-1}(y_{\rm target}-y_{\rm current}).
$$

Solve the seven-dimensional system directly, cap the step norm at 0.24 and project the result. Damping starts at 12 and changes by a factor of 0.6 on improvement or 3 on rejection, clipped to [0.5, 512]. Rejected steps count toward the budget. The best state is retained. Repeated eigenvalues can make the sorted derivative undefined. Asymmetric starting points reduce this risk.

[Training loop](eigenear/train.py) · [Inference and refinement](eigenear/inverse.py)

## Reproducibility

For a direction, draw independent standard normal coordinates weighted by $(2/k_l)^{0.85}$ and apply the sign convention above. Scale it to a uniform draw of $b(x)$ in the indicated range. Each split has its own NumPy random generator.

| Split | Draws | Seed | Deformation range |
| --- | ---: | ---: | --- |
| Training and retrieval library | 50,000 | 101 | 0.25–0.90 |
| Validation | 256 | 102 | 0.25–0.90 |
| Held-out test | 1,024 | 2001 | 0.25–0.90 |
| Stronger deformations | 1,024 | 2002 | 0.90–0.94 |

- Training uses PyTorch seed 7, AdamW, 4,000 updates of 64 examples sampled with replacement, weight decay 0.001, gradient norm limit 5 and a cosine schedule from 0.003 to 0.0001. The lowest validation mean pitch error selects the checkpoint. Evaluation runs at step 1 and every 250 steps. The spectral model selected step 4,000 and the supervised model selected step 3,750.
- The reference run used Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.16.0 on an arm64 CPU. Training uses float32. NumPy evaluation and the JavaScript eigensolver use double precision. The published model is checked by digest in the test suite.
- Nearest neighbors minimize Euclidean distance in raw cents over the training library. Random starts draw from the training distribution with the evaluation seed plus 10,000. Each three-start method spends 3, 6, 9, 12 or 15 eigensolves. This budget excludes training, library construction, neighbor search and network inference. Wall-clock speed requires a separate benchmark.
- Each bootstrap draw resamples target indices with replacement while retaining the pairing between methods. The percentile intervals use 2,000 draws. They quantify variation across simulated targets for the saved models. They omit variation across training runs.
- Higher-resolution evaluation rescored the first 256 targets in each split and their already-selected matches without changing the rankings or retraining. The 100-function calculation is a convergence check. It still approximates the same idealized physical model.

## Interpretation

The 50,000-row library needs 16 numbers per row to retain both coefficients and pitches. The neural network needs 22,011 parameters plus 14 normalization values. The network trades offline training for a smaller representation and strong first guesses. A library remains useful when memory is plentiful and more solver calls are available.

In the demo, both drums are tuned to a first mode of 196 Hz. Playback gives corresponding modes the same amplitudes and decay envelopes to isolate differences in pitch. The grid shows the normalized spatial eigenfunction of one mode with an illustrative slow pulse. Real materials, rim compliance, air loading, strike position, microphone response and noise are outside the model.
