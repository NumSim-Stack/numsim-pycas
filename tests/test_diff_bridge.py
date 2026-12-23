"""One derivative per domain pair reachable through cas.diff.

Each value is checked against a central finite difference of the expression.
"""

import importlib.resources
import json
import math

import pytest
import numsim_cas as cas
from numsim_cas._core import _evaluate

# A well-conditioned, non-symmetric 3x3 point (row-major).
POINT = [2.0, 0.3, -0.1,
         0.5, 1.5, 0.2,
         -0.4, 0.1, 1.8]
STEP = 1e-6


def central_difference(function, point):
    """Partial derivatives of function, one list of components per entry."""
    columns = []
    for k in range(len(point)):
        plus, minus = list(point), list(point)
        plus[k] += STEP
        minus[k] -= STEP
        columns.append([(p - m) / (2 * STEP)
                        for p, m in zip(function(plus), function(minus))])
    return columns


def test_diff_scalar_by_scalar():
    x = cas.variable("x")
    expr = cas.sin(x * x)
    result = cas.diff(expr, x)

    assert isinstance(result, cas.ScalarExpr)
    assert "cos" in str(result)
    assert cas.evaluate(result, {x: 0.7}) == pytest.approx(
        2 * 0.7 * math.cos(0.7 * 0.7))


def test_diff_tensor_by_tensor():
    T = cas.tensor_variable("T", dim=3, rank=2)
    expr = T * T
    result = cas.diff(expr, T)

    assert isinstance(result, cas.TensorExpr)
    # Row-major: entry (ij, kl) is d(expr_ij)/dT_kl.
    value = _evaluate(result, {T: POINT})
    columns = central_difference(lambda p: _evaluate(expr, {T: p}), POINT)
    expected = [columns[kl][ij] for ij in range(9) for kl in range(9)]
    assert value == pytest.approx(expected, abs=1e-6)


def test_diff_tensor_to_scalar_by_tensor():
    T = cas.tensor_variable("T", dim=3, rank=2)
    expr = cas.trace(T * T)
    result = cas.diff(expr, T)

    assert isinstance(result, cas.TensorExpr)
    value = _evaluate(result, {T: POINT})
    columns = central_difference(lambda p: [_evaluate(expr, {T: p})], POINT)
    assert value == pytest.approx([c[0] for c in columns], abs=1e-6)
    # d tr(T^2)/dT = 2 T^T
    transposed = [POINT[3 * j + i] for i in range(3) for j in range(3)]
    assert value == pytest.approx([2 * v for v in transposed])


def test_diff_determinant_by_tensor():
    T = cas.tensor_variable("T", dim=3, rank=2)
    expr = cas.det(T)
    result = cas.diff(expr, T)

    assert isinstance(result, cas.TensorExpr)
    value = _evaluate(result, {T: POINT})
    columns = central_difference(lambda p: [_evaluate(expr, {T: p})], POINT)
    assert value == pytest.approx([c[0] for c in columns], abs=1e-6)


def test_diff_trace_is_identity():
    T = cas.tensor_variable("T", dim=3, rank=2)
    result = cas.diff(cas.trace(T), T)

    assert str(result) == "I"
    assert _evaluate(result, {T: POINT}) == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_diff_by_compound_raises():
    T = cas.tensor_variable("T", dim=3, rank=2)
    with pytest.raises(RuntimeError, match="must be a symbol"):
        cas.diff(cas.trace(T), T * T)
    with pytest.raises(RuntimeError, match="must be a symbol"):
        cas.diff(T, T * T)


def test_public_api_manifest_is_installed():
    manifest = importlib.resources.files("numsim_cas") / "public_api.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))
