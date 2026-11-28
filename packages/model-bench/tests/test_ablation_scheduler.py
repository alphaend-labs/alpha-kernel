"""Tests for device-aware ablation scheduling."""

import threading
import time
from pathlib import Path

import pytest

from model_bench.core.ablation import AblationDimension, AblationPlan
from model_bench.core.ablation_scheduler import (
    AblationDeviceScheduler,
    parse_device_slots,
)

ROOT = Path(__file__).parents[1]
PROFILE = ROOT / "configs/profiles/daily_alpha158_csi500_2018_2024_h123.yaml"


def _manifest(tmp_path: Path) -> Path:
    plan = AblationPlan(
        name="lookback",
        base_config=PROFILE,
        dimensions=(
            AblationDimension(
                name="lookback",
                values=({"dataset.lookback": 20}, {"dataset.lookback": 60}),
            ),
        ),
    )
    plan.materialize(tmp_path / "plan")
    return tmp_path / "plan" / "manifest.json"


def test_parse_device_slots_normalizes_and_rejects_duplicates() -> None:
    slots = parse_device_slots("cuda:1, cuda:5")
    assert [slot.name for slot in slots] == ["cuda:1", "cuda:5"]
    assert parse_device_slots("cuda")[0].name == "cuda:0"

    with pytest.raises(ValueError, match="duplicate"):
        parse_device_slots(["cuda:1", "cuda:1"])


def test_scheduler_acquires_any_compatible_cuda_device(tmp_path: Path) -> None:
    scheduler = AblationDeviceScheduler(_manifest(tmp_path), "cuda:1,cuda:5")

    slot = scheduler._acquire("cuda:5")
    assert slot.name in {"cuda:1", "cuda:5"}
    scheduler._release(slot)

    with pytest.raises(ValueError, match="No compatible device"):
        scheduler._acquire("cpu")


def test_scheduler_close_unblocks_waiting_acquire(tmp_path: Path) -> None:
    scheduler = AblationDeviceScheduler(_manifest(tmp_path), "cuda:1,cuda:5")
    held = [scheduler._acquire("cuda") for _ in range(2)]
    entered = threading.Event()
    errors: list[BaseException] = []

    def wait_for_slot() -> None:
        entered.set()
        try:
            scheduler._acquire("cuda")
        except BaseException as error:  # noqa: BLE001 - assert shutdown wakes waiters
            errors.append(error)

    thread = threading.Thread(target=wait_for_slot)
    thread.start()
    assert entered.wait(timeout=1)
    time.sleep(0.01)
    scheduler.close()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert errors and isinstance(errors[0], RuntimeError)
    for slot in held:
        scheduler._release(slot)


def test_scheduler_rejects_incompatible_preferences_without_waiting(tmp_path: Path) -> None:
    scheduler = AblationDeviceScheduler(_manifest(tmp_path), "cuda:1,cuda:5")
    slot = scheduler._acquire("cuda:0")
    assert slot.name in {"cuda:1", "cuda:5"}
    scheduler._release(slot)

    cpu_scheduler = AblationDeviceScheduler(_manifest(tmp_path), "cpu")
    with pytest.raises(ValueError, match="No compatible device"):
        cpu_scheduler._acquire("cuda")
