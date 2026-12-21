"""Unit-тести запобіжників і логера. Запуск: pytest test_safety.py -v"""

import json

from logger import TrajectoryLogger
from safety import LoopDetector, check_limits

TEST_CALL = {"ttn": "11110000000003"}


def test_limits_not_exceeded():
    reason = check_limits(step_count=2, elapsed=5, max_steps=10, timeout=60)
    assert reason == ""


def test_max_steps_reached():
    reason = check_limits(step_count=10, elapsed=5, max_steps=10, timeout=60)
    assert "ліміт кроків (10)" in reason


def test_timeout_exceeded():
    reason = check_limits(step_count=2, elapsed=61, max_steps=10, timeout=60)
    assert "тайм-аут (60 с)" in reason


def test_loop_detected_on_third_identical_call():
    detector = LoopDetector(max_repeats=3)
    assert detector.check("track_parcel", TEST_CALL) is False
    assert detector.check("track_parcel", TEST_CALL) is False
    assert detector.check("track_parcel", TEST_CALL) is True


def test_different_tools_are_not_a_loop():
    detector = LoopDetector(max_repeats=3)
    assert detector.check("track_parcel", TEST_CALL) is False
    assert detector.check("check_storage_fee", TEST_CALL) is False
    assert detector.check("track_parcel", TEST_CALL) is False


def test_same_tool_with_other_args_is_not_a_loop():
    detector = LoopDetector(max_repeats=3)
    assert detector.check("track_parcel", {"ttn": "11110000000001"}) is False
    assert detector.check("track_parcel", {"ttn": "11110000000002"}) is False
    assert detector.check("track_parcel", {"ttn": "11110000000003"}) is False


def test_loop_detected_across_steps():
    detector = LoopDetector(max_repeats=3)
    step = [{"name": "track_parcel", "args": TEST_CALL}]
    assert detector.check_step(step) == ""
    assert detector.check_step(step) == ""
    assert detector.check_step(step) == "track_parcel"


def test_duplicates_in_one_step_are_not_a_loop():
    detector = LoopDetector(max_repeats=3)
    call = {"name": "track_parcel", "args": TEST_CALL}
    assert detector.check_step([call, call, call, call]) == ""
    assert len(detector.recent_calls) == 1


def test_reset_clears_history():
    detector = LoopDetector(max_repeats=2)
    detector.check("track_parcel", TEST_CALL)
    detector.reset()
    assert detector.check("track_parcel", TEST_CALL) is False


def test_logger_saves_all_steps(tmp_path):
    logger = TrajectoryLogger()
    logger.start_run("тестовий запит")
    call = {"name": "track_parcel", "args": TEST_CALL}
    logger.log_step("agent", "тестовий запит", "", [call])
    logger.log_step("tools", "track_parcel", "результат" * 200, [call])

    path = tmp_path / "trajectory.json"
    logger.save(str(path))
    run = json.loads(path.read_text(encoding="utf-8"))[0]

    assert run["query"] == "тестовий запит"
    assert run["total_steps"] == 2
    assert [s["node"] for s in run["trajectory"]] == ["agent", "tools"]
    assert run["trajectory"][0]["tool_calls"] == [call]
    assert len(run["trajectory"][1]["output"]) == 500
    for field in ("step", "timestamp", "duration_ms", "elapsed_ms"):
        assert field in run["trajectory"][0]


def test_logger_keeps_runs_separately():
    logger = TrajectoryLogger()
    logger.start_run("перший запит")
    logger.log_step("agent", "перший запит", "відповідь")
    logger.start_run("другий запит")
    logger.log_step("agent", "другий запит", "")
    logger.log_step("tools", "track_parcel", "результат")

    assert [run["query"] for run in logger.runs] == [
        "перший запит",
        "другий запит",
    ]
    assert [run["total_steps"] for run in logger.runs] == [1, 2]
