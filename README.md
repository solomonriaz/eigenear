# Eigenear

**Can you hear the shape of a drum?** Give Eigenear the first eight resonant frequencies of a simulated drum. A neural network proposes three outlines, then a physics solver tunes each one. You can play the drums side by side and see where their vibration patterns differ.

**[Play the live demo](https://solomonriaz.github.io/eigenear/)** · [Results](#results) · [Run locally](#run-locally) · [Math and training](METHOD.md)

[![Two different simulated drumheads vibrating at 460.98 Hz in their sixth mode. Open the interactive demo.](results/preview.png)](https://solomonriaz.github.io/eigenear/)

Try **A** and **B** on your keyboard. Switch off **Physics refinement** to inspect the raw network prediction. Choose **1**, **2** or **3** above the purple drum to compare candidate shapes. The browser runs the network, eigensolver, renderer and audio synthesis locally.

## Results

**The network helps most when solver calls are scarce.** With three candidates and one evaluation each, Eigenear reduced mean pitch error by **70.2%** versus the three nearest examples in a 50,000-drum library. With four updates per candidate, the library pulled ahead.

| Starting shapes | Candidates | Initial error ↓ | After 4 updates ↓ | Final error under 1 cent ↑ |
| --- | ---: | ---: | ---: | ---: |
| Random shapes | 3 | 24.999 | 2.144 | 77.4% |
| Supervised network trained on shapes | 1 | 10.260 | 0.417 | 90.5% |
| Nearest neighbors | 3 | 2.266 | **0.079** | **98.9%** |
| Eigenear trained on pitches | 3 | **0.675** | 0.117 | 97.9% |

Each row uses the same 1,024 held-out simulated drums. The score for one target is the best candidate’s root mean square error across seven pitch intervals, in cents. The table averages those scores. One semitone is 100 cents. The single-output supervised model is a diagnostic and uses one third as many evaluations.

![The network leads nearest neighbors through nine eigensolves. Nearest neighbors finish slightly ahead at fifteen.](results/convergence.svg)

- **How certain is the difference?** At three solves, the mean advantage was 1.591 cents (paired 95% bootstrap interval 1.523 to 1.660). At fifteen, nearest neighbors led by 0.038 cents (0.014 to 0.061).
- **What if the outlines are more distorted?** On a separate 1,024-target stress test, initial error rose to 1.988 cents for Eigenear and 4.896 for lookup. After refinement, the two errors were 0.541 and 0.356.
- **How much precision survives a finer simulation?** Recomputing both drums with 100 basis functions instead of 34 gave Eigenear a mean final error of 0.266 cents on the first 256 test pairs. Tiny errors in the demo describe the finite model.

[Full benchmark data](results/benchmark.json) · [Evaluation code](eigenear/benchmark.py) · [Solver and model tests](tests/)

## Method

1. **Simulate.** Deform the unit disk with a complex polynomial. A Rayleigh–Ritz solver computes eight natural frequencies of a uniform membrane with a fixed edge. Dividing by the first frequency removes the overall pitch.
2. **Learn.** A 22,011-parameter PyTorch network maps seven pitch intervals to three sets of nine shape coefficients. Training differentiates through the symmetric eigensolver. Different outlines can score well for the same sound.
3. **Refine.** An analytic Jacobian drives four damped Gauss–Newton updates per outline. Every proposal stays inside a family of maps that cannot fold over themselves.
4. **Listen.** A second implementation in JavaScript reconstructs the mode surfaces and plays an eight-tone synthesis with Web Audio. A cross-language test compares pitches, derivatives, proposed designs and error histories.

This is inverse design for an ideal membrane. It takes frequencies as input and makes no claim to identify a unique outline, transcribe recordings or reproduce the full timbre of a physical drum. [Derivation, training settings and limitations](METHOD.md)

## Run locally

The demo needs a static server and a modern browser. No build step or API key is required.

~~~sh
git clone https://github.com/solomonriaz/eigenear.git
cd eigenear
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
~~~

Open [localhost:8000](http://127.0.0.1:8000). To design a drum from your own frequencies, use Python 3.11+ in a separate terminal at the repository root.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m eigenear 196 293.202 325.623 391.778 413.801 460.977 499.632 503.879 --out build/demo
~~~

The command prints all three designs, their frequencies and the error after each solve. Open `build/demo/outline.svg` for the highest-ranked outline and `build/demo/comparison.wav` for the target followed by the match. Arbitrary frequency sets can be unreachable.

## Reproduce

The trained weights are included. The benchmark regenerates the lookup bank and both test sets from seeds. Restricting BLAS threads avoids overhead on the small matrices.

~~~sh
python -m pip install -e ".[test]"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
python -m eigenear.benchmark --output build/benchmark.json
~~~

Node.js runs the browser parity test. PyTorch enables the gradient and training tests. To train both models from scratch and rebuild the checked-in results, run the following in a fresh checkout.

~~~sh
python -m pip install -e ".[train,test]"
python -m eigenear.train
python -m eigenear.train --loss supervised --output build/supervised.json
python -m eigenear.export
python -m eigenear.benchmark
python scripts/plot.py
python -m pytest -q
~~~

The [reference environment and seeds](METHOD.md#reproducibility) describe the published run. Training results can vary across linear algebra libraries.

## License

The code, trained parameters and generated benchmark are available under [MIT](LICENSE). DM Sans, IBM Plex Mono and Instrument Serif retain their [SIL Open Font Licenses](docs/assets/).
