#!/usr/bin/env bash
# Build one workspace member as a wheel, install it into a clean virtualenv
# from its own declared dependencies (not uv.lock, not the workspace), and run
# that package's tests against the installed copy (internal #410, internal #427).
#
#   scripts/ci/check_package_wheel.sh <package> <import-name> <extras> <test-path>...
#
#   scripts/ci/check_package_wheel.sh alphaend-factor-kernel factor_kernel "" packages/factor-kernel/tests
#   scripts/ci/check_package_wheel.sh alphaend-data-connector data_connector connectors packages/data-connector/tests
#
# The root pyproject's pytest config is bypassed on purpose: its `pythonpath`
# puts the source trees first, which would test the checkout instead of the
# wheel. The script fails if the package is not imported from the venv.
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 <package> <import-name> <extras> <test-path>..." >&2
  exit 2
fi
package=$1
module=$2
extras=$3
shift 3

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cd "$repo_root"
uv build --package "$package" --wheel --out-dir "$work/dist"
wheel=$(ls "$work"/dist/*.whl)

# The wheel declares Apache-2.0 and carries the repository LICENSE unchanged.
python3 - "$wheel" "$repo_root/LICENSE" <<'PY'
import sys
import zipfile

wheel, license_path = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    metadata = next(n for n in names if n.endswith(".dist-info/METADATA"))
    text = archive.read(metadata).decode()
    assert "License-Expression: Apache-2.0" in text.splitlines(), "missing License-Expression"
    bundled = next(n for n in names if n.endswith(".dist-info/licenses/LICENSE"))
    with open(license_path, "rb") as handle:
        assert archive.read(bundled) == handle.read(), "bundled LICENSE differs from the repository's"
print(f"license metadata ok: {bundled}")
PY
uv venv --python 3.11 "$work/venv"
python="$work/venv/bin/python"
requirement="$package"
if [[ -n "$extras" ]]; then
  requirement="$package[$extras]"
fi
uv pip install --python "$python" "$requirement @ file://$wheel" pytest

# -I: no cwd or user site on sys.path, so this sees only the installed copy.
"$python" -I - "$module" <<'PY'
import importlib
import sys
import sysconfig

name = sys.argv[1]
module = importlib.import_module(name)
site = sysconfig.get_paths()["purelib"]
assert module.__file__.startswith(site), f"{name} imported from {module.__file__}, not {site}"
print(f"{name} imported from {module.__file__}")
PY

cat > "$work/pytest.ini" <<'INI'
[pytest]
markers =
    spec(spec_id): the specs/ contract this test verifies
INI
"$python" -m pytest -q -p no:cacheprovider -c "$work/pytest.ini" --rootdir "$repo_root" "$@"
