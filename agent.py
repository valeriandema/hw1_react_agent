"""ReAct-агент служби доставки посилок на LangGraph (Завдання 2 і 3).

Граф складається з трьох вузлів:
  agent     -- LLM вирішує, викликати інструмент чи відповісти;
  tools     -- виконання інструментів із tools.py;
  formatter -- структурована фінальна відповідь (AgentAnswer).

Цикл ReAct: agent -> tools -> agent ..., поки модель просить
інструменти. Коли викликів більше немає: agent -> formatter -> END.

Вузол agent перевіряє запобіжники із safety.py: ліміт кроків, тайм-аут
і зациклення. Якщо один із них спрацював, цикл зупиняється, а formatter
повертає часткову відповідь із причиною зупинки. Кожен вузол записує
свій крок у траєкторію (logger.py).
"""

import json
import os
import time
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from logger import TrajectoryLogger
from pydantic import BaseModel, Field, ValidationError
from safety import MAX_STEPS, TIMEOUT_SECONDS, LoopDetector, check_limits
from tools import TOOLS

load_dotenv()

SYSTEM_PROMPT = """
Ти асистент служби доставки посилок. Відповідай українською.
МЕТА: відповідати на питання клієнта про його посилки, зберігання
у відділенні та вартість доставки.
ПОЛІТИКИ:
- дані бери лише з інструментів і нічого не вигадуй;
- якщо відповідь можна отримати інструментом, спершу виклич його,
  а не проси клієнта уточнити запит;
- плату за зберігання рахуй тільки через check_storage_fee,
  окремо для кожної посилки;
- якщо інструмент повернув помилку, поясни клієнту її причину.
ОБМЕЖЕННЯ: лише читання. Ти не можеш змінювати, переадресовувати чи
скасовувати посилки - якщо про це просять, поясни, що це поза твоїми
можливостями. Не радь інші служби доставки.
"""

FORMATTER_PROMPT = (
    "Оформи свою останню відповідь у структурованому вигляді. "
    "У answer перенеси текст цієї відповіді без змін і не згадуй "
    "у ньому інструменти. Під час роботи викликались інструменти: {tools}."
)

STOPPED_PROMPT = (
    "Роботу довелося зупинити достроково: {reason}. Склади часткову "
    "відповідь лише з уже отриманих даних. У answer спершу повідом про "
    "зупинку та її причину, далі напиши, що вдалося з'ясувати і чого "
    "для повної відповіді бракує. Не згадуй в answer інструменти. "
    "Якщо даних бракує, зменш confidence. Під час роботи викликались "
    "інструменти: {tools}."
)


class AgentAnswer(BaseModel):
    """Структурована відповідь агента, яку повертає вузол formatter."""

    answer: str = Field(description="Повна відповідь користувачу українською")
    confidence: float = Field(
        description=(
            "Впевненість у відповіді від 0 до 1: 1 - усі факти взято "
            "з інструментів, менше - якщо даних бракувало"
        )
    )
    sources: list[str] = Field(
        description=(
            "Назви інструментів, з яких взято дані для відповіді; "
            "порожній список, якщо інструменти не викликались"
        )
    )


class AgentState(TypedDict):
    """Стан графа, який передається між вузлами.

    messages: історія діалогу (add_messages дописує нові повідомлення);
    step_count: скільки разів викликано LLM у вузлі agent;
    start_time: момент запуску (time.monotonic) для відліку тайм-ауту;
    max_steps: ліміт кроків для цього запуску;
    timeout: ліміт часу для цього запуску в секундах;
    stop_reason: причина зупинки запобіжником ("" - не спрацював);
    final_answer: структурована відповідь, яку заповнює formatter.
    """

    messages: Annotated[list, add_messages]
    step_count: int
    start_time: float
    max_steps: int
    timeout: float
    stop_reason: str
    final_answer: AgentAnswer


llm = ChatOpenAI(
    model=os.environ["LLM_MODEL"],
    temperature=0,
    timeout=TIMEOUT_SECONDS,
)
llm_with_tools = llm.bind_tools(TOOLS)
formatter_llm = llm.with_structured_output(AgentAnswer)
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
logger = TrajectoryLogger()
loop_detector = LoopDetector()


def stop_agent(reason: str, step_count: int) -> dict:
    """Зупиняє ReAct-цикл, коли спрацював один із запобіжників.

    Замість відповіді моделі в історію додається повідомлення про
    зупинку. У ньому немає tool_calls, тому router веде до formatter,
    а той складає часткову відповідь з уже зібраних даних.

    Args:
        reason: Причина зупинки (ліміт кроків, тайм-аут, зациклення).
        step_count: Скільки викликів LLM уже зроблено.

    Returns:
        Оновлення стану: повідомлення про зупинку в messages,
        step_count і stop_reason.
    """
    print(f"[STOPPED] {reason}")
    notice = f"Роботу зупинено: {reason}."
    logger.log_step("agent", "перевірка запобіжників", notice)
    return {
        "messages": [AIMessage(notice)],
        "step_count": step_count,
        "stop_reason": reason,
    }


def agent_node(state: AgentState) -> dict:
    """Вузол agent: крок міркування (Reasoning) у ReAct-циклі.

    Перед викликом LLM перевіряє ліміт кроків і тайм-аут. Якщо все
    гаразд, передає моделі системний промпт та історію повідомлень:
    модель або просить викликати інструменти (tool_calls), або дає
    фінальну відповідь звичайним текстом. Після відповіді перевіряє
    зациклення: чи не просить модель той самий виклик третій крок
    поспіль.

    Returns:
        Оновлення стану: відповідь моделі в messages і step_count + 1,
        або результат stop_agent(), якщо спрацював запобіжник.
    """
    step_count = state["step_count"]
    elapsed = time.monotonic() - state["start_time"]
    max_steps, timeout = state["max_steps"], state["timeout"]
    reason = check_limits(step_count, elapsed, max_steps, timeout)
    if reason:
        return stop_agent(reason, step_count)

    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    step_count += 1
    incoming = state["messages"][-1].content
    logger.log_step("agent", incoming, response.content, response.tool_calls)

    for call in response.tool_calls:
        print(f"[TOOL_CALL] {call['name']}({call['args']})")
    looped_tool = loop_detector.check_step(response.tool_calls)
    if looped_tool:
        reason = f"виявлено зациклення на виклику {looped_tool}"
        return stop_agent(reason, step_count)
    return {"messages": [response], "step_count": step_count}


def tool_node(state: AgentState) -> dict:
    """Вузол tools: крок дії (Acting) у ReAct-циклі.

    Виконує всі інструменти, які модель запросила в останньому
    повідомленні. Помилка інструмента не зупиняє граф: її текст
    повертається моделі як результат, щоб вона могла виправитись.

    Returns:
        Оновлення стану: по одному ToolMessage на кожен виклик.
    """
    calls = state["messages"][-1].tool_calls
    results = []
    for call in calls:
        try:
            output = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
            content = json.dumps(output, ensure_ascii=False)
        except ValidationError as error:
            problems = "; ".join(e["msg"] for e in error.errors())
            content = f"Помилка валідації: {problems}"
        except Exception as error:
            content = f"Помилка: {error}"
        print(f"[TOOL_CALL_RESULT] {content[:200]}")
        results.append(ToolMessage(content=content, tool_call_id=call["id"]))

    called = "; ".join(f"{c['name']}({c['args']})" for c in calls)
    outputs = "\n".join(r.content for r in results)
    logger.log_step("tools", called, outputs, calls)
    return {"messages": results}


def should_continue(state: AgentState) -> str:
    """Router (conditional edge): куди йти після вузла agent.

    Returns:
        "tools", якщо модель запросила інструменти (цикл триває);
        "formatter", якщо модель дала фінальну відповідь або цикл
        зупинив запобіжник.
    """
    if state["messages"][-1].tool_calls:
        return "tools"
    return "formatter"


def get_tool_calls(messages: list) -> list[str]:
    """Збирає назви інструментів, які модель викликала в діалозі.

    Args:
        messages: Історія повідомлень зі стану агента.

    Returns:
        Назви інструментів у порядку викликів (із повторами).
    """
    names = []
    for message in messages:
        for call in getattr(message, "tool_calls", []):
            names.append(call["name"])
    return names


def formatter_node(state: AgentState) -> dict:
    """Вузол formatter: структурований вивід після завершення циклу.

    Просить модель оформити фінальну відповідь як AgentAnswer
    (answer, confidence, sources) через with_structured_output.
    Список реально викликаних інструментів передається у промпті,
    щоб модель не вигадувала джерела. Якщо цикл зупинив запобіжник,
    модель складає часткову відповідь і називає причину зупинки.

    Returns:
        Оновлення стану: final_answer з об'єктом AgentAnswer.
    """
    used_tools = sorted(set(get_tool_calls(state["messages"])))
    reason = state["stop_reason"]
    if reason:
        prompt = STOPPED_PROMPT.format(reason=reason, tools=used_tools)
    else:
        prompt = FORMATTER_PROMPT.format(tools=used_tools)
    history = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    answer = formatter_llm.invoke(history + [HumanMessage(prompt)])
    logger.log_step("formatter", prompt, str(answer))
    return {"final_answer": answer}


graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_node("formatter", formatter_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, ["tools", "formatter"])
graph.add_edge("tools", "agent")
graph.add_edge("formatter", END)
app = graph.compile()


def run_agent(
    question: str,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
) -> dict:
    """Запускає агента на одному запиті користувача.

    Перед запуском очищає детектор зациклення і починає нову
    траєкторію в логері.

    Args:
        question: Текст запиту.
        max_steps: Скільки викликів LLM дозволено в циклі.
        timeout: Скільки секунд дозволено на весь запуск.

    Returns:
        Фінальний стан графа: messages (уся історія діалогу),
        step_count (кількість викликів LLM у циклі), stop_reason
        (причина зупинки запобіжником або "") та final_answer
        (структурована відповідь AgentAnswer).
    """
    loop_detector.reset()
    logger.start_run(question)
    state = {
        "messages": [HumanMessage(question)],
        "step_count": 0,
        "start_time": time.monotonic(),
        "max_steps": max_steps,
        "timeout": timeout,
        "stop_reason": "",
    }
    return app.invoke(state)


def print_result(result: dict) -> None:
    """Друкує фінальну відповідь агента і службові поля запуску.

    Args:
        result: Фінальний стан графа, який повертає run_agent().
    """
    answer = result["final_answer"]
    print(f"[FINAL_ANSWER] {answer.answer}")
    print(f"[CONFIDENCE] {answer.confidence} [SOURCES] {answer.sources}")
    print(f"[STEPS] {result['step_count']}")


if __name__ == "__main__":
    print(app.get_graph().draw_mermaid())

    questions = [
        "Де зараз моя посилка 20450000001003?",
        "Скільки коштує відправити посилку 1.5 кг з Києва до Львова "
        "і посилку 8 кг з Києва до Одеси?",
        "Які мої посилки у відділенні і скільки я заплачу за їх зберігання?",
    ]
    for question in questions:
        print(f"\n[USER] {question}")
        print_result(run_agent(question))
