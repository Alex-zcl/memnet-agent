"""Numerical checks for Spectral Memory, v0.1. Synthetic inputs only.
SPDX-License-Identifier: MIT
Run with Python 3.10+ and NumPy 1.24+. No downloads and no file writes.
"""
import json
import numpy as np


def projection(target, output):
    """Signed score along a unit vector. Imaginary components stay in output."""
    return float(np.vdot(target, output).real)


def main():
    rng = np.random.default_rng(20261223)
    n = 16
    f = np.fft.fft(np.eye(n), norm="ortho", axis=0)
    update = np.zeros((n, n))
    update[2, 5] = 1.0
    transformed = f @ update @ f.conj().T
    k, l = np.indices(update.shape)
    predicted = np.exp(-2j * np.pi * (2*k - 5*l) / n) / n
    np.testing.assert_allclose(transformed, predicted, atol=1e-12)
    np.testing.assert_allclose(f.conj().T @ transformed @ f, update, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(transformed), 1.0)

    # Real update in the original coordinates and a fixed, unrelated orthogonal basis.
    r, _ = np.linalg.qr(rng.normal(size=update.shape))
    ranks = [int(np.linalg.matrix_rank(a)) for a in (update, transformed, r @ update @ r.T)]
    np.testing.assert_equal(ranks, [1, 1, 1])

    # The minor vanishes for one outer product. Two independent writes break it.
    one = np.outer([1.0, 2.0], [0.002, 0.006])
    two = one + np.outer([0.0, 1.0], [0.004, 0.0])
    def complete(a):
        return a[1, 0] * a[0, 1] / a[0, 0]
    np.testing.assert_allclose(complete(one), one[1, 1])
    np.testing.assert_allclose(complete(two) - two[1, 1], 0.012)

    # Single association. Use a complex-linear readout and a fixed real projection.
    d = 64
    key, value = np.exp(2j*np.pi*rng.random((2, d))) / np.sqrt(d)
    matrix = np.outer(value, key.conj())
    np.testing.assert_allclose(matrix @ key, value, atol=1e-12)
    scores = []
    for deg in (0, 45, 90, 135, 180):
        rotation = np.exp(1j*np.deg2rad(deg))
        cue = key * rotation
        shifted = np.outer(value, cue.conj())
        out = matrix @ cue
        row = [projection(value, out), projection(value, shifted @ cue),
               float(abs(np.vdot(value, out)))]
        np.testing.assert_allclose(row, [rotation.real, 1, 1], atol=1e-12)
        scores.append([deg] + [round(x, 6) for x in row])

    # Each entire write has an additive effect on arbitrary probe vectors.
    probes = rng.standard_normal((d, 12)) + 1j*rng.standard_normal((d, 12))
    np.testing.assert_allclose(matrix @ probes, np.outer(value, key.conj() @ probes),
                               atol=1e-12)
    # H3. Identical values and keys for both memories, before any cleanup.
    # Average squared retrieval errors over independent value dictionaries.
    errors = []
    for count in (1, 2, 4, 8, 16):
        keys = f[:, :count]
        phases = keys * np.sqrt(n)
        values = rng.standard_normal((1024, n, count)) + 1j*rng.standard_normal((1024, n, count))
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        recovered = (values @ keys.conj().T) @ keys
        np.testing.assert_allclose(recovered, values, atol=1e-12)
        compact = (phases * values).sum(axis=2, keepdims=True)
        noise = compact * phases.conj() - values
        mse = float(np.mean(np.sum(abs(noise)**2, axis=1)))
        np.testing.assert_allclose(mse, count-1, rtol=0.05, atol=1e-12)
        errors.append([count, round(mse, 5), count-1])
    print(json.dumps({
        "h3_columns": ["pairs", "simulated_mse", "expected_mse"],
        "compact_pre_cleanup": errors,
        "synthetic": True,
        "nonzero_before_after": [int(np.count_nonzero(abs(a) > 1e-12))
                                 for a in (update, transformed)],
        "magnitude_per_fourier_entry": float(abs(transformed[0, 0])),
        "ranks_original_fourier_random": ranks,
        "completion_predicted_observed": [[round(float(complete(a)), 6), float(a[1, 1])]
                                          for a in (one, two)],
        "columns": ["degrees", "cue_only_signed", "cue_and_key_signed", "cue_only_magnitude"],
        "scores": scores
    }, indent=2))


if __name__ == "__main__":
    main()
