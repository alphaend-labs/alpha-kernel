from __future__ import annotations

import sys
import types
from unittest.mock import Mock

import pytest

from factor_kernel.data import qlib as qlib_module


def _install_qlib_stub(monkeypatch: pytest.MonkeyPatch) -> Mock:
    init = Mock()
    qlib_stub = types.ModuleType("qlib")
    qlib_stub.init = init
    constants_stub = types.ModuleType("qlib.constant")
    constants_stub.REG_CN = "cn-region"
    constants_stub.REG_US = "us-region"
    monkeypatch.setitem(sys.modules, "qlib", qlib_stub)
    monkeypatch.setitem(sys.modules, "qlib.constant", constants_stub)
    monkeypatch.setattr(qlib_module.Path, "exists", lambda _: True)
    return init


@pytest.mark.parametrize(
    ("available_cpus", "expected"),
    [(1, 1), (2, 1), (8, 6), (32, 30), (34, 32), (96, 32), (None, 1)],
)
def test_resolve_qlib_kernels_bounds_default_to_host_and_cap(
    monkeypatch: pytest.MonkeyPatch, available_cpus: int | None, expected: int
) -> None:
    monkeypatch.setattr(qlib_module.os, "cpu_count", lambda: available_cpus)

    assert qlib_module.resolve_qlib_kernels() == expected


def test_init_qlib_passes_bounded_default_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    init = _install_qlib_stub(monkeypatch)
    monkeypatch.setattr(qlib_module.os, "cpu_count", lambda: 96)

    qlib_module.init_qlib("/provider")

    init.assert_called_once_with(provider_uri="/provider", region="cn-region", kernels=32)


def test_init_qlib_allows_explicit_kernel_override(monkeypatch: pytest.MonkeyPatch) -> None:
    init = _install_qlib_stub(monkeypatch)

    qlib_module.init_qlib("/provider", kernels=12)

    assert init.call_args.kwargs["kernels"] == 12


@pytest.mark.parametrize("kernels", [0, -1, True, 1.5])
def test_resolve_qlib_kernels_rejects_invalid_override(kernels: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        qlib_module.resolve_qlib_kernels(kernels)  # type: ignore[arg-type]
