"""Every model-bench test runs with the test path roots set (see ``repo_env.TEST_ROOTS``).

The checked-in configs no longer name a default data root, so resolving one needs a root from
the environment. Tests that exercise the unset case remove the variables themselves. The
ClickHouse address (``CH_HOST``) is the opposite: blank by default, set by the tests that read
the checked-in highfreq connection.
"""

from __future__ import annotations

import pytest

from repo_env import TEST_ROOTS


@pytest.fixture(autouse=True)
def _test_path_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in TEST_ROOTS.items():
        monkeypatch.setenv(name, value)
    # No ClickHouse address unless a test asks for one. An empty value also stops the
    # workspace ``.env`` from supplying the machine's real address (internal #466).
    monkeypatch.setenv("CH_HOST", "")
