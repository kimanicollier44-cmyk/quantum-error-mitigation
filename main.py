#!/usr/bin/env python3
"""Quantum Error Mitigation — prevent cascading noise errors across qubits.

A pure-standard-library *simulation* of a quantum error-mitigation stack.
No quantum hardware, no qiskit — the linear algebra is done by hand with
Python complex numbers on small density matrices (up to ~4 qubits).

The module is organised to mirror the design folders:

    qiskit-noise/
        noise_model.py    -> section 1: noise channels on density matrices
        calibration.py    -> section 2: readout calibration + inversion
    error-mitigation/
        zero_noise_extrap.py -> section 3: ZNE expectation runs
        richardson.py        -> section 3: linear + Richardson extrapolation
        config.json          -> section 4: config load / save with defaults
    quantum-circuit/
        shor_algorithm.py -> section 5: circuit-prep period finding (sim)

CLI modes:
    python main.py demo
    python main.py checks
    python main.py noise
    python main.py calibrate
    python main.py zne
    python main.py shor [--n 21 --a 2]

Everything is deterministic: no randomness is used anywhere in the math.
"""

from __future__ import annotations

import json
import math
import os
import sys
from math import gcd

# =====================================================================
# Section 0 — tiny complex linear-algebra helpers (hand-rolled)
# =====================================================================

I2 = [[1.0 + 0.0j, 0.0j], [0.0j, 1.0 + 0.0j]]
X_GATE = [[0.0j, 1.0 + 0.0j], [1.0 + 0.0j, 0.0j]]
Y_GATE = [[0.0j, -1.0j], [1.0j, 0.0j]]
Z_GATE = [[1.0 + 0.0j, 0.0j], [0.0j, -1.0 + 0.0j]]
H_GATE = [
    [math.sqrt(0.5) + 0.0j, math.sqrt(0.5) + 0.0j],
    [math.sqrt(0.5) + 0.0j, -math.sqrt(0.5) + 0.0j],
]


def mat_mul(a, b):
    """Multiply two complex matrices given as lists of lists."""
    rows, inner, cols = len(a), len(b), len(b[0])
    out = [[0.0j] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            if aik == 0:
                continue
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def mat_add(a, b):
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_scale(a, s):
    return [[a[i][j] * s for j in range(len(a[0]))] for i in range(len(a))]


def mat_dagger(a):
    return [[a[j][i].conjugate() for j in range(len(a))] for i in range(len(a[0]))]


def mat_trace(a):
    return sum(a[i][i] for i in range(len(a)))


def mat_kron(a, b):
    """Kronecker product a (x) b."""
    out = []
    for i in range(len(a)):
        for k in range(len(b)):
            row = []
            for j in range(len(a[0])):
                for l in range(len(b[0])):
                    row.append(a[i][j] * b[k][l])
            out.append(row)
    return out


def identity(n):
    return [[1.0 + 0.0j if i == j else 0.0j for j in range(n)] for i in range(n)]


def expand_single(op, qubit, n_qubits):
    """Expand a 1-qubit operator to the full Hilbert space.

    Qubit 0 is the least-significant bit of the basis index.
    """
    result = [[1.0 + 0.0j]]
    for q in range(n_qubits - 1, -1, -1):
        result = mat_kron(result, op if q == qubit else I2)
    return result


def zero_density(n_qubits):
    """Density matrix of |0...0><0...0|."""
    dim = 2 ** n_qubits
    rho = [[0.0j] * dim for _ in range(dim)]
    rho[0][0] = 1.0 + 0.0j
    return rho


def apply_unitary(rho, unitary_full):
    """rho -> U rho U-dagger."""
    return mat_mul(mat_mul(unitary_full, rho), mat_dagger(unitary_full))


def apply_single(rho, gate, qubit, n_qubits):
    return apply_unitary(rho, expand_single(gate, qubit, n_qubits))


def cnot_matrix(control, target, n_qubits):
    """Full CNOT permutation matrix for the given control/target qubits."""
    dim = 2 ** n_qubits
    m = [[0.0j] * dim for _ in range(dim)]
    for col in range(dim):
        row = col
        if (col >> control) & 1:
            row = col ^ (1 << target)
        m[row][col] = 1.0 + 0.0j
    return m


def apply_cnot(rho, control, target, n_qubits):
    return apply_unitary(rho, cnot_matrix(control, target, n_qubits))


def ry_gate(theta):
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return [[c + 0.0j, -s + 0.0j], [s + 0.0j, c + 0.0j]]


def expectation_z(rho, qubit, n_qubits):
    """Expectation value of Pauli Z on one qubit, from the diagonal."""
    total = 0.0
    for i in range(2 ** n_qubits):
        bit = (i >> qubit) & 1
        total += rho[i][i].real * (1.0 if bit == 0 else -1.0)
    return total


def probabilities(rho):
    """Measurement probabilities (diagonal of the density matrix)."""
    return [rho[i][i].real for i in range(len(rho))]


def solve_linear(matrix, vector):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(matrix)
    aug = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col] != 0:
                factor = aug[row][col]
                aug[row] = [v - factor * w for v, w in zip(aug[row], aug[col])]
    return [aug[i][n] for i in range(n)]


def invert_matrix(matrix):
    """Invert a small square matrix via Gauss-Jordan elimination."""
    n = len(matrix)
    cols = []
    for j in range(n):
        unit = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_linear(matrix, unit))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


# =====================================================================
# Section 1 — qiskit-noise/noise_model.py
# Noise simulation: Kraus channels on density matrices.
# =====================================================================


def kraus_apply(rho, kraus_ops_full):
    """rho -> sum_k K_k rho K_k-dagger."""
    out = [[0.0j] * len(rho) for _ in range(len(rho))]
    for k in kraus_ops_full:
        out = mat_add(out, mat_mul(mat_mul(k, rho), mat_dagger(k)))
    return out


def _scale_prob(p, scale):
    """Scale a per-gate error probability by a noise scale factor."""
    if p <= 0.0:
        return 0.0
    return min(1.0, 1.0 - (1.0 - p) ** scale)


class NoiseModel:
    """Per-qubit noise channels with independent error rates.

    Channels (all applied as Kraus maps to the density matrix):
      * depolarizing    — rho -> (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z)
      * bit_flip        — rho -> (1-p) rho + p X rho X
      * phase_flip      — rho -> (1-p) rho + p Z rho Z
      * amplitude_damping — energy relaxation toward |0> with rate gamma
    """

    def __init__(
        self,
        depolarizing=0.02,
        bit_flip=0.01,
        phase_flip=0.01,
        amplitude_damping=0.03,
    ):
        self.depolarizing = float(depolarizing)
        self.bit_flip = float(bit_flip)
        self.phase_flip = float(phase_flip)
        self.amplitude_damping = float(amplitude_damping)

    def to_dict(self):
        return {
            "depolarizing": self.depolarizing,
            "bit_flip": self.bit_flip,
            "phase_flip": self.phase_flip,
            "amplitude_damping": self.amplitude_damping,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            depolarizing=data.get("depolarizing", 0.02),
            bit_flip=data.get("bit_flip", 0.01),
            phase_flip=data.get("phase_flip", 0.01),
            amplitude_damping=data.get("amplitude_damping", 0.03),
        )

    def _apply_kraus_single(self, rho, kraus_1q, qubit, n_qubits):
        full = [expand_single(k, qubit, n_qubits) for k in kraus_1q]
        return kraus_apply(rho, full)

    def depolarizing_channel(self, rho, qubit, n_qubits, scale=1.0):
        p = _scale_prob(self.depolarizing, scale)
        if p == 0.0:
            return rho
        ident = mat_scale(expand_single(I2, qubit, n_qubits), math.sqrt(1.0 - p))
        ops = [ident]
        for gate in (X_GATE, Y_GATE, Z_GATE):
            ops.append(
                mat_scale(expand_single(gate, qubit, n_qubits), math.sqrt(p / 3.0))
            )
        return kraus_apply(rho, ops)

    def bit_flip_channel(self, rho, qubit, n_qubits, scale=1.0):
        p = _scale_prob(self.bit_flip, scale)
        if p == 0.0:
            return rho
        ops = [
            [[math.sqrt(1.0 - p) + 0.0j, 0.0j], [0.0j, math.sqrt(1.0 - p) + 0.0j]],
            mat_scale(X_GATE, math.sqrt(p)),
        ]
        return self._apply_kraus_single(rho, ops, qubit, n_qubits)

    def phase_flip_channel(self, rho, qubit, n_qubits, scale=1.0):
        p = _scale_prob(self.phase_flip, scale)
        if p == 0.0:
            return rho
        ops = [
            [[math.sqrt(1.0 - p) + 0.0j, 0.0j], [0.0j, math.sqrt(1.0 - p) + 0.0j]],
            mat_scale(Z_GATE, math.sqrt(p)),
        ]
        return self._apply_kraus_single(rho, ops, qubit, n_qubits)

    def amplitude_damping_channel(self, rho, qubit, n_qubits, scale=1.0):
        gamma = _scale_prob(self.amplitude_damping, scale)
        if gamma == 0.0:
            return rho
        e0 = [[1.0 + 0.0j, 0.0j], [0.0j, math.sqrt(1.0 - gamma) + 0.0j]]
        e1 = [[0.0j, math.sqrt(gamma) + 0.0j], [0.0j, 0.0j]]
        return self._apply_kraus_single(rho, [e0, e1], qubit, n_qubits)

    def apply(self, rho, qubit, n_qubits, scale=1.0):
        """Apply every enabled channel once to one qubit."""
        rho = self.depolarizing_channel(rho, qubit, n_qubits, scale)
        rho = self.bit_flip_channel(rho, qubit, n_qubits, scale)
        rho = self.phase_flip_channel(rho, qubit, n_qubits, scale)
        rho = self.amplitude_damping_channel(rho, qubit, n_qubits, scale)
        return rho

    def apply_all_qubits(self, rho, n_qubits, scale=1.0):
        for q in range(n_qubits):
            rho = self.apply(rho, q, n_qubits, scale)
        return rho


# =====================================================================
# Section 2 — qiskit-noise/calibration.py
# Readout calibration: confusion matrix + inversion mitigation.
# =====================================================================


class ReadoutCalibration:
    """Readout error calibration for a register of qubits.

    Each qubit q has two classical readout error rates:
      e0[q] = P(report 1 | qubit was 0),  e1[q] = P(report 0 | qubit was 1).
    The full confusion matrix M[measured][true] is the Kronecker product
    of the per-qubit 2x2 matrices.  Mitigation solves M x = measured for
    the corrected distribution x (matrix-inversion mitigation).
    """

    def __init__(self, e0, e1):
        if len(e0) != len(e1):
            raise ValueError("e0 and e1 must have the same length")
        self.e0 = [float(v) for v in e0]
        self.e1 = [float(v) for v in e1]
        self.n_qubits = len(e0)
        self.matrix = self._build_matrix()

    def _build_matrix(self):
        result = [[1.0]]
        for q in range(self.n_qubits - 1, -1, -1):
            single = [
                [1.0 - self.e0[q], self.e1[q]],
                [self.e0[q], 1.0 - self.e1[q]],
            ]
            result = mat_kron(
                [[complex(v) for v in row] for row in result],
                [[complex(v) for v in row] for row in single],
            )
        return [[v.real for v in row] for row in result]

    def corrupt(self, true_probs):
        """Apply the confusion matrix: what the device would report."""
        return [
            sum(self.matrix[m][t] * true_probs[t] for t in range(len(true_probs)))
            for m in range(len(true_probs))
        ]

    def mitigate(self, measured_probs):
        """Invert the confusion matrix to recover corrected probabilities.

        Small negative entries from the inversion are clipped to zero and
        the result is renormalised — the standard practical fix.
        """
        raw = solve_linear(self.matrix, list(measured_probs))
        clipped = [max(0.0, v) for v in raw]
        total = sum(clipped)
        if total <= 0:
            raise ValueError("mitigation produced an empty distribution")
        return [v / total for v in clipped]


def total_variation(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


# =====================================================================
# Section 3 — error-mitigation/zero_noise_extrap.py + richardson.py
# Zero-noise extrapolation on a small noisy circuit.
# =====================================================================

DEFAULT_SCALE_FACTORS = [1.0, 1.5, 2.0, 2.5, 3.0]


def demo_circuit_expectation(noise, scale, theta=1.1, n_qubits=2):
    """Run the demo circuit at a given noise scale, return <Z> of qubit 0.

    Circuit (circuit-prep for the mitigation demo):
        q0: Ry(theta) — H — noise after each gate layer
        q1: H, then CNOT(q0 -> q1), noise after each gate layer
    Noise is applied with the given scale factor, which simulates unitary
    folding (folding a gate U -> U U-dagger U multiplies its noise by an
    odd factor; here the channel strength is scaled continuously, which
    is the standard continuous analogue used for extrapolation).
    """
    rho = zero_density(n_qubits)
    if scale == 0.0:
        rho = apply_single(rho, ry_gate(theta), 0, n_qubits)
        rho = apply_single(rho, H_GATE, 0, n_qubits)
        rho = apply_single(rho, H_GATE, 1, n_qubits)
        rho = apply_cnot(rho, 0, 1, n_qubits)
        return expectation_z(rho, 0, n_qubits)
    rho = apply_single(rho, ry_gate(theta), 0, n_qubits)
    rho = noise.apply_all_qubits(rho, n_qubits, scale)
    rho = apply_single(rho, H_GATE, 0, n_qubits)
    rho = apply_single(rho, H_GATE, 1, n_qubits)
    rho = noise.apply_all_qubits(rho, n_qubits, scale)
    rho = apply_cnot(rho, 0, 1, n_qubits)
    rho = noise.apply_all_qubits(rho, n_qubits, scale)
    return expectation_z(rho, 0, n_qubits)


def linear_extrapolation(scales, values):
    """Least-squares straight line through (scale, value), read at 0."""
    n = len(scales)
    sx = sum(scales)
    sy = sum(values)
    sxx = sum(s * s for s in scales)
    sxy = sum(s * v for s, v in zip(scales, values))
    denom = n * sxx - sx * sx
    if denom == 0:
        raise ValueError("degenerate scale factors")
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    return intercept


def richardson_extrapolation(scales, values):
    """Richardson (polynomial / Lagrange) extrapolation to scale 0.

    Fits the unique polynomial through all (scale, value) points and
    evaluates it at 0 via the Lagrange basis — the classic Richardson
    zero-noise estimate.
    """
    total = 0.0
    n = len(scales)
    for i in range(n):
        term = values[i]
        for j in range(n):
            if j != i:
                term *= (0.0 - scales[j]) / (scales[i] - scales[j])
        total += term
    return total


class ZeroNoiseExtrapolator:
    """Run a circuit at several noise scales and extrapolate to zero."""

    def __init__(self, noise, scale_factors=None, theta=1.1):
        self.noise = noise
        self.scale_factors = list(scale_factors or DEFAULT_SCALE_FACTORS)
        self.theta = theta

    def run(self):
        ideal = demo_circuit_expectation(self.noise, 0.0, self.theta)
        points = [
            (s, demo_circuit_expectation(self.noise, s, self.theta))
            for s in self.scale_factors
        ]
        scales = [p[0] for p in points]
        values = [p[1] for p in points]
        return {
            "ideal": ideal,
            "points": points,
            "raw": values[0],
            "linear": linear_extrapolation(scales, values),
            "richardson": richardson_extrapolation(scales, values),
        }


# =====================================================================
# Section 4 — error-mitigation/config.json
# Configuration load / save with design defaults.
# =====================================================================

CONFIG_FILENAME = "config.json"

DEFAULT_CONFIG = {
    "noise": {
        "depolarizing": 0.02,
        "bit_flip": 0.01,
        "phase_flip": 0.01,
        "amplitude_damping": 0.03,
    },
    "readout": {
        "e0": [0.03, 0.04],
        "e1": [0.05, 0.06],
    },
    "zne": {
        "scale_factors": [1.0, 1.5, 2.0, 2.5, 3.0],
        "methods": ["linear", "richardson"],
        "theta": 1.1,
    },
    "shor": {
        "default_n": 15,
        "default_a": 7,
    },
}


def default_config_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_FILENAME)


def _deep_merge(base, override):
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None):
    """Load config.json, falling back to (and merged over) the defaults."""
    path = path or default_config_path()
    if not os.path.exists(path):
        return json.loads(json.dumps(DEFAULT_CONFIG))
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return _deep_merge(json.loads(json.dumps(DEFAULT_CONFIG)), data)


def save_config(config, path=None):
    path = path or default_config_path()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return path


def noise_from_config(config):
    return NoiseModel.from_dict(config["noise"])


# =====================================================================
# Section 5 — quantum-circuit/shor_algorithm.py
# Circuit-prep step: classical period finding for small N (simulation).
# =====================================================================


def find_period(a, n):
    """Smallest r > 0 with a**r = 1 (mod n). Classical simulation of the
    period-finding subroutine that a Shor circuit would run."""
    if gcd(a, n) != 1:
        raise ValueError("a and n must be coprime")
    value = a % n
    r = 1
    while value != 1:
        value = (value * a) % n
        r += 1
        if r > n * n:  # safety net; never reached for coprime a
            raise ValueError("period search did not converge")
    return r


def shor_factor(n, a):
    """Simulated Shor factorisation for small n.

    Honestly labelled: the period is found by classical modular
    arithmetic — exactly the answer the quantum period-finding circuit
    is designed to produce — then the standard classical post-processing
    (gcd split) runs unchanged.
    """
    common = gcd(a, n)
    if common != 1:
        return {
            "n": n,
            "a": a,
            "period": None,
            "factors": sorted({common, n // common}),
            "note": "a shares a factor with n directly",
        }
    r = find_period(a, n)
    factors = []
    note = "period found by classical simulation of the quantum subroutine"
    if r % 2 == 0:
        half = pow(a, r // 2, n)
        if half != n - 1:
            f1 = gcd(half - 1, n)
            f2 = gcd(half + 1, n)
            factors = sorted({f for f in (f1, f2) if 1 < f < n})
    return {"n": n, "a": a, "period": r, "factors": factors, "note": note}


# =====================================================================
# CLI — demo / checks / noise / calibrate / zne / shor
# =====================================================================


def cmd_noise(config):
    noise = noise_from_config(config)
    rho = zero_density(1)
    rho = apply_single(rho, ry_gate(1.1), 0, 1)
    ideal = expectation_z(rho, 0, 1)
    noisy = noise.apply(rho, 0, 1, 1.0)
    print("Noise model (1 qubit, Ry(1.1) then one noise layer):")
    print(f"  ideal  <Z> = {ideal:+.6f}")
    print(f"  noisy  <Z> = {expectation_z(noisy, 0, 1):+.6f}")
    print(f"  trace(noisy rho) = {mat_trace(noisy).real:.6f}")
    print(f"  channels: {noise.to_dict()}")
    return 0


def cmd_calibrate(config):
    cal = ReadoutCalibration(config["readout"]["e0"], config["readout"]["e1"])
    true_probs = [0.50, 0.25, 0.15, 0.10]
    measured = cal.corrupt(true_probs)
    fixed = cal.mitigate(measured)
    print("Readout calibration (2 qubits):")
    print(f"  true      = {[round(v, 4) for v in true_probs]}")
    print(f"  measured  = {[round(v, 4) for v in measured]}")
    print(f"  mitigated = {[round(v, 4) for v in fixed]}")
    print(f"  TV error before = {total_variation(true_probs, measured):.6f}")
    print(f"  TV error after  = {total_variation(true_probs, fixed):.6f}")
    return 0


def cmd_zne(config):
    noise = noise_from_config(config)
    zne = ZeroNoiseExtrapolator(
        noise,
        scale_factors=config["zne"]["scale_factors"],
        theta=config["zne"]["theta"],
    )
    result = zne.run()
    print("Zero-noise extrapolation:")
    for scale, value in result["points"]:
        print(f"  scale {scale:>4}: <Z> = {value:+.6f}")
    print(f"  ideal (noiseless) = {result['ideal']:+.6f}")
    print(f"  raw (scale 1)     = {result['raw']:+.6f}")
    print(f"  linear estimate   = {result['linear']:+.6f}")
    print(f"  Richardson est.   = {result['richardson']:+.6f}")
    return 0


def cmd_shor(config, n=None, a=None):
    n = n if n is not None else config["shor"]["default_n"]
    a = a if a is not None else config["shor"]["default_a"]
    result = shor_factor(n, a)
    print(f"Shor circuit-prep simulation for N = {n}, a = {a}:")
    print(f"  period r = {result['period']}")
    print(f"  factors  = {result['factors']}")
    print(f"  note     = {result['note']}")
    return 0


def cmd_demo(config):
    print("=== Quantum Error Mitigation — demo (simulation) ===")
    print()
    cmd_noise(config)
    print()
    cmd_calibrate(config)
    print()
    cmd_zne(config)
    print()
    cmd_shor(config)
    print()
    cmd_shor(config, 21, 2)
    return 0


# ---------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def run_checks(config):
    checks = []

    def check(name, fn):
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        checks.append((name, ok))

    noise = noise_from_config(config)

    def trace_preserved():
        rho = noise.apply_all_qubits(zero_density(2), 2, 1.0)
        return _close(mat_trace(rho).real, 1.0, 1e-9)

    def hermitian_after_noise():
        rho = noise.apply_all_qubits(zero_density(2), 2, 2.0)
        return all(
            _close(rho[i][j], rho[j][i].conjugate(), 1e-9)
            for i in range(4)
            for j in range(4)
        )

    def noise_shrinks_expectation():
        rho = apply_single(zero_density(1), ry_gate(1.1), 0, 1)
        ideal = expectation_z(rho, 0, 1)
        noisy = expectation_z(noise.apply(rho, 0, 1, 1.0), 0, 1)
        return abs(noisy) < abs(ideal)

    def stronger_noise_shrinks_more():
        rho = apply_single(zero_density(1), ry_gate(1.1), 0, 1)
        e1 = abs(expectation_z(noise.apply(rho, 0, 1, 1.0), 0, 1))
        e3 = abs(expectation_z(noise.apply(rho, 0, 1, 3.0), 0, 1))
        return e3 < e1

    def amplitude_damping_moves_population_to_zero():
        rho = zero_density(1)
        rho = apply_single(rho, X_GATE, 0, 1)  # |1>
        damped = NoiseModel(0.0, 0.0, 0.0, 0.5).apply(rho, 0, 1, 1.0)
        return _close(probabilities(damped)[0], 0.5, 1e-9)

    def calibration_matrix_invertible():
        cal = ReadoutCalibration([0.03, 0.04], [0.05, 0.06])
        inv = invert_matrix(cal.matrix)
        product = mat_mul(
            [[complex(v) for v in row] for row in cal.matrix],
            [[complex(v) for v in row] for row in inv],
        )
        return all(
            _close(product[i][j].real, 1.0 if i == j else 0.0, 1e-8)
            for i in range(4)
            for j in range(4)
        )

    def calibration_recovers_distribution():
        cal = ReadoutCalibration([0.03, 0.04], [0.05, 0.06])
        true_probs = [0.50, 0.25, 0.15, 0.10]
        fixed = cal.mitigate(cal.corrupt(true_probs))
        return total_variation(true_probs, fixed) < 1e-9

    def calibration_improves_over_raw():
        cal = ReadoutCalibration([0.10, 0.12], [0.14, 0.16])
        true_probs = [0.70, 0.10, 0.10, 0.10]
        measured = cal.corrupt(true_probs)
        fixed = cal.mitigate(measured)
        return total_variation(true_probs, fixed) < total_variation(
            true_probs, measured
        )

    def zne_points_decay():
        zne = ZeroNoiseExtrapolator(noise)
        result = zne.run()
        values = [v for _, v in result["points"]]
        return all(
            abs(values[i + 1]) <= abs(values[i]) + 1e-12
            for i in range(len(values) - 1)
        )

    def zne_linear_beats_raw():
        result = ZeroNoiseExtrapolator(noise).run()
        return abs(result["linear"] - result["ideal"]) < abs(
            result["raw"] - result["ideal"]
        )

    def zne_richardson_beats_raw():
        result = ZeroNoiseExtrapolator(noise).run()
        return abs(result["richardson"] - result["ideal"]) < abs(
            result["raw"] - result["ideal"]
        )

    def zne_richardson_close_to_ideal():
        result = ZeroNoiseExtrapolator(noise).run()
        return abs(result["richardson"] - result["ideal"]) < 0.05

    def richardson_exact_for_polynomial():
        # E(l) = 2 - 0.3 l + 0.02 l^2 -> E(0) = 2 exactly.
        scales = [1.0, 1.5, 2.0, 2.5, 3.0]
        values = [2.0 - 0.3 * s + 0.02 * s * s for s in scales]
        return _close(richardson_extrapolation(scales, values), 2.0, 1e-8)

    def config_defaults_match_design():
        cfg = load_config("/nonexistent/path/config.json")
        return (
            cfg["zne"]["scale_factors"] == [1.0, 1.5, 2.0, 2.5, 3.0]
            and cfg["shor"]["default_n"] == 15
            and cfg["shor"]["default_a"] == 7
        )

    def config_roundtrip(tmp_ok=[True]):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            save_config(DEFAULT_CONFIG, path)
            return load_config(path) == json.loads(json.dumps(DEFAULT_CONFIG))

    def shor_period_15():
        return find_period(7, 15) == 4

    def shor_period_21():
        return find_period(2, 21) == 6

    def shor_factors_15():
        return shor_factor(15, 7)["factors"] == [3, 5]

    def shor_factors_21():
        return shor_factor(21, 2)["factors"] == [3, 7]

    def cnot_entangles():
        rho = zero_density(2)
        rho = apply_single(rho, H_GATE, 0, 2)
        rho = apply_cnot(rho, 0, 1, 2)
        probs = probabilities(rho)
        return _close(probs[0], 0.5, 1e-9) and _close(probs[3], 0.5, 1e-9)

    check("density matrix trace preserved under noise", trace_preserved)
    check("density matrix stays Hermitian under noise", hermitian_after_noise)
    check("noise shrinks expectation value", noise_shrinks_expectation)
    check("stronger noise shrinks expectation more", stronger_noise_shrinks_more)
    check("amplitude damping moves population to |0>", amplitude_damping_moves_population_to_zero)
    check("calibration confusion matrix is invertible", calibration_matrix_invertible)
    check("calibration mitigation recovers true distribution", calibration_recovers_distribution)
    check("calibration mitigation beats raw readout", calibration_improves_over_raw)
    check("ZNE points decay with noise scale", zne_points_decay)
    check("ZNE linear extrapolation beats raw", zne_linear_beats_raw)
    check("ZNE Richardson extrapolation beats raw", zne_richardson_beats_raw)
    check("ZNE Richardson lands close to ideal", zne_richardson_close_to_ideal)
    check("Richardson is exact for a quadratic curve", richardson_exact_for_polynomial)
    check("config defaults match the design", config_defaults_match_design)
    check("config save/load roundtrip", config_roundtrip)
    check("Shor period for N=15, a=7 is 4", shor_period_15)
    check("Shor period for N=21, a=2 is 6", shor_period_21)
    check("Shor factors 15 = 3 x 5", shor_factors_15)
    check("Shor factors 21 = 3 x 7", shor_factors_21)
    check("CNOT builds a Bell state", cnot_entangles)

    passed = sum(1 for _, ok in checks if ok)
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"CHECKS {passed}/{len(checks)}")
    return 0 if passed == len(checks) else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    config = load_config()
    if not argv or argv[0] == "demo":
        return cmd_demo(config)
    cmd = argv[0]
    if cmd == "checks":
        return run_checks(config)
    if cmd == "noise":
        return cmd_noise(config)
    if cmd == "calibrate":
        return cmd_calibrate(config)
    if cmd == "zne":
        return cmd_zne(config)
    if cmd == "shor":
        n = a = None
        rest = argv[1:]
        for i, tok in enumerate(rest):
            if tok == "--n" and i + 1 < len(rest):
                n = int(rest[i + 1])
            if tok == "--a" and i + 1 < len(rest):
                a = int(rest[i + 1])
        return cmd_shor(config, n, a)
    print(f"unknown command: {cmd}", file=sys.stderr)
    print("usage: python main.py [demo|checks|noise|calibrate|zne|shor]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
