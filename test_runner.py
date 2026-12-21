"""Прогін агента на тест-кейсах і збір результатів (Завдання 4).

П'ять тест-кейсів різної складності:
  TC-001 simple  - один виклик інструмента;
  TC-002 medium  - два виклики одного інструмента;
  TC-003 complex - план із двох інструментів: спершу список посилок,
                   потім плата за зберігання кожної з них;
  TC-004 simple  - помилка валідації: у номері ТТН 13 цифр замість 14;
  TC-005 complex - той самий запит, що й у TC-003, але з лімітом в один
                   крок: видно, як max_steps впливає на результат.

Тест-кейси працюють на власному наборі посилок TEST_PARCELS, а не на
робочих даних із tools.py. Результати зберігаються у test_results.json,
траєкторії всіх запусків - у trajectory.json.

Запуск: python test_runner.py
"""

import json
import time

import tools
from agent import get_tool_calls, logger, print_result, run_agent
from safety import MAX_STEPS
from tools import City, Status, days_ago

TEST_PARCELS = [
    {
        "ttn": "30100000000001",
        "status": Status.ON_THE_WAY,
        "city": City.DNIPRO,
        "branch": 4,
        "arrived_at": None,
    },
    {
        "ttn": "30100000000002",
        "status": Status.IN_BRANCH,
        "city": City.KYIV,
        "branch": 8,
        "arrived_at": days_ago(4),
    },
    {
        "ttn": "30100000000003",
        "status": Status.IN_BRANCH,
        "city": City.ODESA,
        "branch": 2,
        "arrived_at": days_ago(11),
    },
]

QUESTION = "Які мої посилки у відділенні і скільки я заплачу за їх зберігання?"

TEST_CASES = [
    {
        "id": "TC-001",
        "complexity": "simple",
        "query": "Де зараз моя посилка 30100000000001?",
        "expected": "Посилка в дорозі до Дніпра, відділення №4",
        "expected_tools": ["track_parcel"],
    },
    {
        "id": "TC-002",
        "complexity": "medium",
        "query": (
            "Скільки коштує відправити посилку 1.5 кг з Києва до Львова "
            "і посилку 8 кг з Києва до Одеси?"
        ),
        "expected": "Доставка: 70 грн до Львова і 110 грн до Одеси",
        "expected_tools": ["calculate_delivery_cost"] * 2,
    },
    {
        "id": "TC-003",
        "complexity": "complex",
        "query": QUESTION,
        "expected": "Дві посилки у відділенні: зберігання 0 і 80 грн",
        "expected_tools": ["list_parcels"] + ["check_storage_fee"] * 2,
    },
    {
        "id": "TC-004",
        "complexity": "simple",
        "query": "Де моя посилка 3010000000000?",
        "expected": "Пояснення, що номер ТТН має містити 14 цифр",
        "expected_tools": ["track_parcel"],
    },
    {
        "id": "TC-005",
        "complexity": "complex",
        "query": QUESTION,
        "max_steps": 1,
        "expected": "Часткова відповідь і повідомлення про ліміт кроків",
        "expected_tools": ["list_parcels"],
    },
]


def run_test_case(tc: dict) -> dict:
    """Запускає агента на одному тест-кейсі та збирає результат.

    Якщо під час запуску сталася помилка, вона не зупиняє решту
    тест-кейсів: у результат записується статус "error".

    Args:
        tc: Тест-кейс зі списку TEST_CASES. Необов'язковий ключ
            max_steps зменшує ліміт кроків для цього запуску.

    Returns:
        Запис для test_results.json: запит, очікуваний і фактичний
        результат, статус (success, partial або error), кількість
        кроків, виклики інструментів, час виконання і те, чи
        спрацювали ліміти max_steps та timeout.
    """
    print(f"\n=== {tc['id']} ({tc['complexity']}) ===")
    print(f"[USER] {tc['query']}")
    start = time.monotonic()
    try:
        result = run_agent(tc["query"], tc.get("max_steps", MAX_STEPS))
        print_result(result)
        actual = result["final_answer"].answer
        confidence = result["final_answer"].confidence
        steps = result["step_count"]
        tool_calls = get_tool_calls(result["messages"])
        stop_reason = result["stop_reason"]
        status = "partial" if stop_reason else "success"
    except Exception as error:
        actual = f"Error: {error}"
        confidence = 0.0
        steps = -1
        tool_calls = []
        stop_reason = ""
        status = "error"
    elapsed_ms = int((time.monotonic() - start) * 1000)

    return {
        "test_id": tc["id"],
        "complexity": tc["complexity"],
        "query": tc["query"],
        "expected": tc["expected"],
        "actual": actual,
        "status": status,
        "confidence": confidence,
        "steps": steps,
        "expected_tools": tc["expected_tools"],
        "tool_calls": tool_calls,
        "tools_ok": sorted(tool_calls) == sorted(tc["expected_tools"]),
        "elapsed_ms": elapsed_ms,
        "max_steps_reached": "ліміт кроків" in stop_reason,
        "timeout_reached": "тайм-аут" in stop_reason,
        "stop_reason": stop_reason,
    }


if __name__ == "__main__":
    tools.PARCELS = TEST_PARCELS
    results = [run_test_case(tc) for tc in TEST_CASES]

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультати збережено: test_results.json ({len(results)} кейсів)")
    logger.save("trajectory.json")

    for r in results:
        summary = f"кроків: {r['steps']}, час: {r['elapsed_ms']} мс"
        print(f"  {r['test_id']}: {r['status']} ({summary})")
