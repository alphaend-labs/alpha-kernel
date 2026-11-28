"""The bundled DolphinDB sources must ship with their Apache-2.0 attribution."""

from __future__ import annotations

from pathlib import Path

import factor_kernel.data as kernel_data

SOURCES = Path(kernel_data.__file__).resolve().parent / "factor_sources"
DOS_FILES = ("wq101alpha.dos", "gtja191Alpha.dos", "gtja191Prepare.dos")


def test_upstream_license_and_notice_sit_next_to_the_sources() -> None:
    license_text = (SOURCES / "LICENSE-DolphinDBModules").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text

    notice = (SOURCES / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for name in DOS_FILES:
        assert f"`{name}`" in notice


def test_every_dos_file_points_to_the_notice_and_keeps_the_dolphindb_header() -> None:
    for name in DOS_FILES:
        head = (SOURCES / name).read_text(encoding="utf-8").splitlines()[:12]
        assert "THIRD_PARTY_NOTICES.md" in head[1], name
        assert any("@ Author: DolphinDB" in line for line in head), name
