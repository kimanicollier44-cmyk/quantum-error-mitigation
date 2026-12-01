"""Tests for quantum-error-mitigation (pure stdlib simulation)."""

import json
import os

import pytest

import main as qem


@pytest.fixture()
def noise():
    return qem.NoiseModel()


@pytest.fixture()
def config():
    return qem.load_config()


# --- linear algebra -------------------------------------------------

def test_solve_linear_known_system():
    x = qem.solve_linear([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
    assert x == pytest.approx([1.0, 3.0], abs=1e-9)


def test_invert_matrix_roundtrip():
    m = [[4.0, 7.0], [2.0, 6.0]]
    inv = qem.invert_matrix(m)
    product = qem.mat_mul(
        [[complex(v) for v in row] for row in m],
        [[complex(v) for v in row] for row in inv],
    )
    assert product[0][0].real == pytest.approx(1.0, abs=1e-9)
    assert product[1][1].real == pytest.approx(1.0, abs=1e-9)
    assert product[0][1].real == pytest.approx(0.0, abs=1e-9)


def test_singular_matrix_raises():
    with pytest.raises(ValueError):
        qem.solve_linear([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


# --- noise model ----------------------------------------------------

def test_noise_preserves_trace(noise):
    rho = noise.apply_all_qubits(qem.zero_density(2), 2, 1.0)
    assert qem.mat_trace(rho).real == pytest.approx(1.0, abs=1e-9)


def test_noise_preserves_hermiticity(noise):
    rho = noise.apply_all_qubits(qem.zero_density(2), 2, 2.0)
    for i in range(4):
        for j in range(4):
            assert rho[i][j] == pytest.approx(rho[j][i].conjugate(), abs=1e-9)


def test_noise_shrinks_expectation(noise):
    rho = qem.apply_single(qem.zero_density(1), qem.ry_gate(1.1), 0, 1)
    ideal = qem.expectation_z(rho, 0, 1)
    noisy = qem.expectation_z(noise.apply(rho, 0, 1, 1.0), 0, 1)
    assert abs(noisy) < abs(ideal)


def test_more_noise_shrinks_more(noise):
    rho = qem.apply_single(qem.zero_density(1), qem.ry_gate(1.1), 0, 1)
    e1 = abs(qem.expectation_z(noise.apply(rho, 0, 1, 1.0), 0, 1))
    e3 = abs(qem.expectation_z(noise.apply(rho, 0, 1, 3.0), 0, 1))
    assert e3 < e1


def test_zero_noise_model_is_identity():
    clean = qem.NoiseModel(0.0, 0.0, 0.0, 0.0)
    rho = qem.apply_single(qem.zero_density(1), qem.ry_gate(0.7), 0, 1)
    after = clean.apply(rho, 0, 1, 1.0)
    assert qem.expectation_z(after, 0, 1) == pytest.approx(
        qem.expectation_z(rho, 0, 1), abs=1e-12
    )


def test_amplitude_damping_relaxes_to_zero():
    rho = qem.apply_single(qem.zero_density(1), qem.X_GATE, 0, 1)  # |1>
    damped = qem.NoiseModel(0.0, 0.0, 0.0, 0.5).apply(rho, 0, 1, 1.0)
    assert qem.probabilities(damped)[0] == pytest.approx(0.5, abs=1e-9)


def test_depolarizing_only_shrinks():
    rho = qem.apply_single(qem.zero_density(1), qem.ry_gate(1.1), 0, 1)
    dep = qem.NoiseModel(0.05, 0.0, 0.0, 0.0)
    assert abs(qem.expectation_z(dep.apply(rho, 0, 1, 1.0), 0, 1)) < abs(
        qem.expectation_z(rho, 0, 1)
    )


# --- calibration ----------------------------------------------------

def test_calibration_recovers_distribution():
    cal = qem.ReadoutCalibration([0.03, 0.04], [0.05, 0.06])
    true_probs = [0.50, 0.25, 0.15, 0.10]
    fixed = cal.mitigate(cal.corrupt(true_probs))
    assert qem.total_variation(true_probs, fixed) < 1e-9


def test_calibration_improves_strong_readout_error():
    cal = qem.ReadoutCalibration([0.10, 0.12], [0.14, 0.16])
    true_probs = [0.70, 0.10, 0.10, 0.10]
    measured = cal.corrupt(true_probs)
    fixed = cal.mitigate(measured)
    assert qem.total_variation(true_probs, fixed) < qem.total_variation(
        true_probs, measured
    )


def test_calibration_no_error_is_identity():
    cal = qem.ReadoutCalibration([0.0, 0.0], [0.0, 0.0])
    probs = [0.4, 0.3, 0.2, 0.1]
    assert cal.corrupt(probs) == pytest.approx(probs, abs=1e-12)
    assert cal.mitigate(probs) == pytest.approx(probs, abs=1e-9)


def test_calibration_matrix_rows_sum_to_one():
    cal = qem.ReadoutCalibration([0.03, 0.04], [0.05, 0.06])
    for t in range(4):
        col_sum = sum(cal.matrix[m][t] for m in range(4))
        assert col_sum == pytest.approx(1.0, abs=1e-9)


# --- zero-noise extrapolation ---------------------------------------

def test_zne_points_decay(noise):
    result = qem.ZeroNoiseExtrapolator(noise).run()
    values = [v for _, v in result["points"]]
    for i in range(len(values) - 1):
        assert abs(values[i + 1]) <= abs(values[i]) + 1e-12


def test_zne_linear_beats_raw(noise):
    result = qem.ZeroNoiseExtrapolator(noise).run()
    assert abs(result["linear"] - result["ideal"]) < abs(
        result["raw"] - result["ideal"]
    )


def test_zne_richardson_beats_raw(noise):
    result = qem.ZeroNoiseExtrapolator(noise).run()
    assert abs(result["richardson"] - result["ideal"]) < abs(
        result["raw"] - result["ideal"]
    )


def test_zne_richardson_close_to_ideal(noise):
    result = qem.ZeroNoiseExtrapolator(noise).run()
    assert abs(result["richardson"] - result["ideal"]) < 0.05


def test_zne_default_scales(noise):
    zne = qem.ZeroNoiseExtrapolator(noise)
    assert zne.scale_factors == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_richardson_exact_for_quadratic():
    scales = [1.0, 1.5, 2.0, 2.5, 3.0]
    values = [2.0 - 0.3 * s + 0.02 * s * s for s in scales]
    assert qem.richardson_extrapolation(scales, values) == pytest.approx(
        2.0, abs=1e-8
    )


def test_linear_extrapolation_exact_for_line():
    scales = [1.0, 2.0, 3.0]
    values = [5.0 - 2.0 * s for s in scales]
    assert qem.linear_extrapolation(scales, values) == pytest.approx(5.0, abs=1e-9)


# --- config ----------------------------------------------------------

def test_config_defaults():
    cfg = qem.load_config("/nonexistent/path/config.json")
    assert cfg["zne"]["scale_factors"] == [1.0, 1.5, 2.0, 2.5, 3.0]
    assert cfg["shor"]["default_n"] == 15
    assert cfg["shor"]["default_a"] == 7


def test_config_file_matches_defaults():
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "config.json"
    )
    with open(path, "r", encoding="utf-8") as fh:
        on_disk = json.load(fh)
    assert qem.load_config(path) == qem._deep_merge(
        json.loads(json.dumps(qem.DEFAULT_CONFIG)), on_disk
    )


def test_config_roundtrip(tmp_path):
    path = str(tmp_path / "config.json")
    qem.save_config(qem.DEFAULT_CONFIG, path)
    assert qem.load_config(path) == json.loads(json.dumps(qem.DEFAULT_CONFIG))


def test_config_partial_override_merges(tmp_path):
    path = str(tmp_path / "config.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"zne": {"theta": 0.5}}, fh)
    cfg = qem.load_config(path)
    assert cfg["zne"]["theta"] == 0.5
    assert cfg["zne"]["scale_factors"] == [1.0, 1.5, 2.0, 2.5, 3.0]


# --- Shor circuit-prep simulation ------------------------------------

def test_shor_period_15():
    assert qem.find_period(7, 15) == 4


def test_shor_period_21():
    assert qem.find_period(2, 21) == 6


def test_shor_factors_15():
    assert qem.shor_factor(15, 7)["factors"] == [3, 5]


def test_shor_factors_21():
    assert qem.shor_factor(21, 2)["factors"] == [3, 7]


def test_shor_rejects_non_coprime_period():
    with pytest.raises(ValueError):
        qem.find_period(3, 15)


def test_shor_shared_factor_shortcut():
    result = qem.shor_factor(15, 5)
    assert result["factors"] == [3, 5]


# --- circuits ---------------------------------------------------------

def test_cnot_makes_bell_state():
    rho = qem.zero_density(2)
    rho = qem.apply_single(rho, qem.H_GATE, 0, 2)
    rho = qem.apply_cnot(rho, 0, 1, 2)
    probs = qem.probabilities(rho)
    assert probs[0] == pytest.approx(0.5, abs=1e-9)
    assert probs[3] == pytest.approx(0.5, abs=1e-9)
    assert probs[1] == pytest.approx(0.0, abs=1e-9)


def test_ideal_demo_circuit_expectation(noise):
    ideal = qem.demo_circuit_expectation(noise, 0.0)
    assert ideal == pytest.approx(0.891207, abs=1e-5)  # sin(1.1)


# --- CLI ---------------------------------------------------------------

def test_cli_checks_pass(capsys):
    assert qem.main(["checks"]) == 0
    out = capsys.readouterr().out
    assert "CHECKS" in out


def test_cli_demo_runs(capsys):
    assert qem.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Zero-noise extrapolation" in out
    assert "period r = 4" in out
