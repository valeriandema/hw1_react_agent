"""Захисні механізми агента (Завдання 3).

max_steps    - обмежує кількість кроків циклу LLM-tools-LLM;
timeout      - обмежує загальний час виконання одного запиту;
LoopDetector - зупиняє агента, якщо той самий виклик інструмента
               повторюється кілька разів поспіль.

Сам відлік часу (time.monotonic) і виклик цих перевірок - у вузлі
agent у файлі agent.py.
"""

import json

MAX_STEPS = 10
TIMEOUT_SECONDS = 60
MAX_REPEATS = 3


def check_limits(
    step_count: int,
    elapsed: float,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> str:
    """Перевіряє ліміт кроків і тайм-аут перед черговим викликом LLM.

    Args:
        step_count: Скільки кроків (викликів LLM) уже зроблено.
        elapsed: Скільки секунд минуло від початку запуску.
        max_steps: Дозволена кількість кроків.
        timeout: Дозволений час виконання в секундах.

    Returns:
        Причину зупинки або порожній рядок, якщо можна продовжувати.
    """
    if step_count >= max_steps:
        return f"досягнуто ліміт кроків ({max_steps})"
    if elapsed > timeout:
        return f"перевищено тайм-аут ({timeout} с)"
    return ""


class LoopDetector:
    """Виявляє зациклення: однакові виклики інструмента поспіль.

    Зберігає підписи викликів (назва + аргументи). Якщо останні
    max_repeats підписів однакові, модель ходить по колу: вона
    повторює той самий виклик і чекає на інший результат.
    """

    def __init__(self, max_repeats: int = MAX_REPEATS):
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []

    def reset(self) -> None:
        """Очищає історію викликів перед новим запуском агента."""
        self.recent_calls = []

    def check(self, tool_name: str, args: dict) -> bool:
        """Запам'ятовує виклик і перевіряє, чи він не повторюється.

        Args:
            tool_name: Назва інструмента, який просить модель.
            args: Аргументи цього виклику.

        Returns:
            True, якщо останні max_repeats викликів однакові.
        """
        arguments = json.dumps(args, sort_keys=True, ensure_ascii=False)
        self.recent_calls.append(f"{tool_name}:{arguments}")
        n = self.max_repeats
        last = self.recent_calls[-n:]
        return len(last) == n and len(set(last)) == 1

    def check_step(self, tool_calls: list) -> str:
        """Перевіряє всі виклики з однієї відповіді моделі.

        Однакові виклики в межах однієї відповіді рахуються один раз:
        модель ще не бачила їхнього результату, тож це не ходіння по
        колу (напр. вартість доставки трьох однакових посилок).

        Args:
            tool_calls: Виклики з відповіді моделі (name та args).

        Returns:
            Назву інструмента, на якому виявлено зациклення, або
            порожній рядок, якщо зациклення немає.
        """
        checked = []
        for call in tool_calls:
            signature = (call["name"], call["args"])
            if signature in checked:
                continue
            checked.append(signature)
            if self.check(call["name"], call["args"]):
                return call["name"]
        return ""
