# Quantum Error Mitigation 🌀

![Cover](./assets/cover.png)

**Prevent cascading noise errors across qubits** — a pure-Python simulation of the full error-mitigation stack: noise channels on density matrices, readout calibration with matrix inversion, and zero-noise extrapolation (linear + Richardson), plus a Shor circuit-prep step. No quantum hardware. No dependencies. Just the math, done by hand.

[![CI](https://github.com/kimanicollier44-cmyk/quantum-error-mitigation/actions/workflows/ci.yml/badge.svg)](https://github.com/kimanicollier44-cmyk/quantum-error-mitigation/actions/workflows/ci.yml)
[![Docker Publish](https://github.com/kimanicollier44-cmyk/quantum-error-mitigation/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/kimanicollier44-cmyk/quantum-error-mitigation/actions/workflows/docker-publish.yml)

---

## 🧰 Tech Stack

**Language & Runtime**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Standard Library Only](https://img.shields.io/badge/Dependencies-Zero-brightgreen)
![Deterministic](https://img.shields.io/badge/Randomness-None-blue)

**Math**

![Linear Algebra](https://img.shields.io/badge/Linear_Algebra-Hand--rolled-orange)
![Complex Numbers](https://img.shields.io/badge/Complex-Math-purple)
![Density Matrices](https://img.shields.io/badge/State-Density_Matrices-red)

**Testing & Quality**

![pytest](https://img.shields.io/badge/pytest-35_passed-0A9EDC?logo=pytest&logoColor=white)
![Self Checks](https://img.shields.io/badge/Self_Checks-20%2F20-success)
![Gaussian Elimination](https://img.shields.io/badge/Solver-Gaussian_Elimination-yellow)

**Packaging**

![Docker](https://img.shields.io/badge/Docker-python%3A3.12--slim-2496ED?logo=docker&logoColor=white)
![JSON Config](https://img.shields.io/badge/Config-JSON-black?logo=json&logoColor=white)

**Domain**

![Quantum](https://img.shields.io/badge/Quantum-Error_Mitigation-blueviolet)
![ZNE](https://img.shields.io/badge/Method-Zero--Noise_Extrapolation-teal)
![Shor](https://img.shields.io/badge/Circuit_Prep-Shor_Period_Finding-darkgreen)

---

## 🎯 What It Does — Step by Step

1. **Builds a density matrix** for a small register (up to ~4 qubits) using hand-rolled complex matrix math — multiply, Kronecker product, dagger, trace.
2. **Prepares a circuit** — Ry rotation, Hadamards, and a CNOT that builds a real Bell state (|00⟩ + |11⟩)/√2.
3. **Injects realistic noise** — depolarizing, bit-flip, phase-flip, and amplitude-damping channels, each applied as a proper Kraus map, so one qubit's error visibly cascades into the entangled partner.
4. **Calibrates the readout** — builds the full readout confusion matrix from per-qubit error rates (Kronecker product of 2×2 blocks) and shows exactly how the device would misreport the true distribution.
5. **Mitigates the readout** — inverts the confusion matrix with hand-written Gaussian elimination and recovers the true distribution (total-variation error 0.015000 → 0.000000 in the demo).
6. **Runs zero-noise extrapolation** — re-runs the circuit at noise scale factors 1, 1.5, 2, 2.5, 3 (the continuous analogue of unitary folding) and watches ⟨Z⟩ decay: 0.774513 → 0.618361 against an ideal of 0.891207.
7. **Extrapolates back to zero noise** — a least-squares linear fit recovers 0.846836; Richardson (Lagrange polynomial) extrapolation recovers **0.891162** — within 0.00005 of the noiseless answer.
8. **Preps a Shor circuit** — finds the period the quantum subroutine exists to find (N=15, a=7 → r=4; N=21, a=2 → r=6) and runs the standard gcd post-processing to split 15 = 3 × 5 and 21 = 3 × 7.
9. **Self-verifies** — 20 built-in checks (trace preservation, Hermiticity, calibration recovery, ZNE beating raw, Shor periods, Bell state) plus a 35-test pytest suite.

---

## 🗂️ The Design, Mapped to `main.py`

The original design splits the work into folders. This build keeps **one `main.py`** (the house pattern) with one clearly-marked section per design file:

| Design file | `main.py` section | What lives there |
|---|---|---|
| `qiskit-noise/noise_model.py` | Section 1 | `NoiseModel`, Kraus channels |
| `qiskit-noise/calibration.py` | Section 2 | `ReadoutCalibration`, confusion matrix + inversion |
| `error-mitigation/zero_noise_extrap.py` | Section 3 | `ZeroNoiseExtrapolator`, scaled-noise runs |
| `error-mitigation/richardson.py` | Section 3 | `richardson_extrapolation`, `linear_extrapolation` |
| `error-mitigation/config.json` | Section 4 | `load_config` / `save_config` + design defaults |
| `quantum-circuit/shor_algorithm.py` | Section 5 | `find_period`, `shor_factor` |
| `quantum-circuit/requirements.txt` | repo root | comment only — stdlib only |

---

## 🔊 Section 1 — Noise Model (`noise_model.py`)

Four Kraus channels act on the density matrix, one qubit at a time. A scale factor *s* remaps every error rate p → 1 − (1 − p)^s, which is what ZNE later exploits.

```mermaid
flowchart TD
    A[Density matrix rho] --> B[Depolarizing channel]
    B --> C[Bit-flip channel]
    C --> D[Phase-flip channel]
    D --> E[Amplitude damping channel]
    E --> F[Noisy rho: trace still 1, still Hermitian]
    F --> G[Expectation values decay toward noise]
```

## 🎛️ Section 2 — Calibration (`calibration.py`)

```mermaid
flowchart LR
    A[Per-qubit readout errors e0, e1] --> B[Kronecker product]
    B --> C[Confusion matrix M]
    C --> D[measured = M x true]
    D --> E[Gaussian elimination: solve M x = measured]
    E --> F[Clip negatives, renormalise]
    F --> G[Recovered true distribution]
```

## 📉 Section 3 — Zero-Noise Extrapolation (`zero_noise_extrap.py` + `richardson.py`)

```mermaid
flowchart TD
    A[Demo circuit] --> B[Run at scale 1.0]
    A --> C[Run at scale 1.5]
    A --> D[Run at scale 2.0]
    A --> E[Run at scale 2.5]
    A --> F[Run at scale 3.0]
    B --> G[Decay curve of expectation values]
    C --> G
    D --> G
    E --> G
    F --> G
    G --> H[Linear fit at scale 0]
    G --> I[Richardson / Lagrange at scale 0]
    I --> J[Mitigated value near the ideal]
```

## ⚙️ Section 4 — Config (`config.json`)

```mermaid
flowchart LR
    A[config.json on disk] --> B[load_config]
    B --> C[Deep-merge over design defaults]
    C --> D[Noise rates, readout errors, ZNE scales, Shor defaults]
    D --> E[Every CLI command reads the same config]
```

## 🔢 Section 5 — Shor Circuit Prep (`shor_algorithm.py`)

```mermaid
flowchart TD
    A[Pick N and a with gcd a N = 1] --> B[Period finding: smallest r with a^r = 1 mod N]
    B --> C{r even and a^(r/2) not = -1 mod N?}
    C -->|yes| D[gcd split: gcd of a^(r/2) - 1 and N, gcd of a^(r/2) + 1 and N]
    C -->|no| E[Try another a]
    D --> F[Factors of N]
```

---

## 😎 10 Reasons This Is Cool

1. **Real density-matrix physics** — not a toy coin flip; Kraus maps on complex matrices, exactly like the textbooks.
2. **Richardson extrapolation nails it** — 0.891162 recovered vs 0.891207 ideal, from data that started at 0.774513.
3. **Calibration fully recovers the truth** — matrix inversion takes readout error from 0.015 TV distance to exactly 0.
4. **Zero dependencies** — no qiskit, no numpy. Every matrix operation is written out by hand and readable.
5. **Fully deterministic** — no randomness anywhere; the same run always prints the same numbers.
6. **Cascading errors are visible** — entangle two qubits, add noise to one, watch the shared state degrade.
7. **Honest Shor** — the period-finding is labelled as the classical simulation of the quantum subroutine, and the gcd post-processing is the real algorithm.
8. **One file, whole stack** — noise, calibration, mitigation, config, and circuit prep in a single readable `main.py`.
9. **Verified two ways** — 20 self-checks inside the program plus 35 pytest tests outside it.
10. **Config-driven** — every rate, scale factor, and default lives in `config.json`, merged over design defaults.

## 🛠️ 10 Problems → 10 Solutions

| # | Problem | Solution |
|---|---|---|
| 1 | Qubit errors cascade through entangled states | Density-matrix simulation makes the cascade measurable, gate by gate |
| 2 | Raw noisy results drift far from the true answer | ZNE measures the drift at 5 noise scales and extrapolates it away |
| 3 | A straight-line fit still leaves error on the table | Richardson polynomial extrapolation recovers the zero-noise value to ~5 decimal places |
| 4 | Readout itself lies — the device misreports results | Confusion-matrix calibration + inversion recovers the true distribution |
| 5 | Inverting a matrix usually means pulling in numpy | Hand-rolled Gaussian elimination with partial pivoting does it in pure Python |
| 6 | Quantum SDKs are heavy and version-fragile | Pure standard library: nothing to install, nothing to break |
| 7 | Random simulators give different answers every run | Fully deterministic math — identical output on every run, on any machine |
| 8 | Noise models are usually a black box | Four named channels with explicit rates, each applied as an inspectable Kraus map |
| 9 | "Shor's algorithm" demos often fake the factoring | Period + gcd split are computed for real, and the simulation boundary is stated in the open |
| 10 | Settings scattered across code | One `config.json`, deep-merged over the design defaults, shared by every command |

---

## 🚀 Install & Run

```bash
# 1. Clone
git clone https://github.com/kimanicollier44-cmyk/quantum-error-mitigation.git
cd quantum-error-mitigation

# 2. Nothing to install — Python 3.12 standard library only

# 3. Run the demo
python main.py demo

# 4. Run the self-checks (must print CHECKS 20/20)
python main.py checks

# 5. Run one module at a time
python main.py noise
python main.py calibrate
python main.py zne
python main.py shor              # N=15, a=7
python main.py shor --n 21 --a 2

# 6. Run the test suite
pip install pytest
pytest -q
```

**Docker:**

```bash
docker build -t credkellar/quantum-error-mitigation:latest .
docker run --rm credkellar/quantum-error-mitigation:latest
```

## 📋 Requirements

- Python 3.12 (any 3.10+ works — standard library only)
- pytest (tests only, not needed to run the program)
- Docker (optional, for the container run)
- No quantum hardware, no network, no API keys

---

## 🌳 Full Tree

```text
quantum-error-mitigation/
├── README.md                  # Architecture & deployment guide (this file)
├── ABOUT.txt                  # Exactly-350-character description
├── main.py                    # The whole stack, one file
│   ├── Section 0              # Hand-rolled complex linear algebra
│   ├── Section 1              # = qiskit-noise/noise_model.py
│   ├── Section 2              # = qiskit-noise/calibration.py
│   ├── Section 3              # = error-mitigation/zero_noise_extrap.py + richardson.py
│   ├── Section 4              # = error-mitigation/config.json handling
│   └── Section 5              # = quantum-circuit/shor_algorithm.py
├── config.json                # = error-mitigation/config.json (design defaults)
├── conftest.py                # Root conftest so bare `pytest` works
├── tests/
│   └── test_main.py           # 35 tests
├── requirements.txt           # = quantum-circuit/requirements.txt (comment only, stdlib)
├── Dockerfile
├── .dockerignore
├── .gitignore
└── assets/
    └── cover.png              # Cover image (upload here)
```

---

## 📊 Verified Results (this build)

```text
pytest -q            -> 35 passed
python main.py checks -> CHECKS 20/20

ZNE:  raw (scale 1)  = +0.774513
      linear         = +0.846836
      Richardson     = +0.891162
      ideal          = +0.891207

Shor: N=15, a=7 -> period 4 -> 15 = 3 x 5
      N=21, a=2 -> period 6 -> 21 = 3 x 7
```

## ⚠️ Honest Status

- **Simulation only.** No quantum hardware is touched and no qiskit code runs — the design's qiskit folders are re-implemented as explicit Python math.
- The Shor step finds periods by classical modular arithmetic — the same answer the quantum circuit is built to produce — and says so in its own output.
- Noise scaling for ZNE uses the continuous channel-strength analogue of unitary folding; the extrapolation methods (linear + Richardson) are the real ones used on hardware.
- Density matrices cap the register at ~4 qubits. This is a teaching-and-verification build, not a hardware driver.

## 🧒 In Plain English (5th-Grade Level)

Imagine you write a message, but every time you copy it, a few letters get smudged. That is what happens to qubits — tiny computer bits that get "smudged" by noise, and when qubits are linked together, one smudge can mess up all of them.

This project practices fixing that on a normal computer. First it pretends to be a tiny quantum computer and adds fake smudges on purpose. Then it plays a clever trick: it makes the smudges *worse* on purpose — a little worse, then more, then even more — and watches how the answer changes each time. By following that pattern backwards, it can guess what the answer would have been with **no smudges at all**. That guess is almost exactly right.

It also fixes a second problem: sometimes the machine reads the answer wrong, like reading a 0 as a 1. The project learns how often the machine misreads, then un-scrambles the answers.

Everything here is pretend — a practice model on a regular computer, no real quantum machine — but the math tricks are the real tricks scientists use.
