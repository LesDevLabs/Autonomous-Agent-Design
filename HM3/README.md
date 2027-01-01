# Автономний агент для географічних запитів

Агент відповідає на питання про координати міст, відстані між ними та висоту гір, шукає факти в базі знань і бронює перельоти з підтвердженням людини. Побудований на LangGraph з LLM через OpenRouter (ChatOpenAI).

## Структура

```
main.py                   демонстраційні запуски
geo_agent/
  data.py                 міста, відстані, гори, документи бази знань
  knowledge.py            ChromaDB
  tools.py                Pydantic-схеми і tools
  llm.py                  модель через OpenRouter
  react.py                ReAct-агент
  plan_execute.py         Plan-and-Execute
  hitl.py                 граф з підтвердженням ризикових дій
tests/                    pytest
```

## Tools

Кожен tool має Pydantic-схему і повертає JSON-рядок `{status, data}` або `{status, error}`.
- `get_city_coordinates` - координати міста
- `calculate_distance` - пряма відстань між двома містами, км
- `get_mountain_height` - висота гори, м
- `search_knowledge` - пошук у базі знань (RAG)
- `web_search` - пошук в інтернеті якщо база не має відповіді
- `book_flight` - бронювання перельоту (ризиковий, потребує підтвердження)

## Архітектура

**ReAct-агент:** цикл LLM > tools > LLM. Зупиняється за `max_steps=10`, `timeout=120 с` або після трьох однакових викликів поспіль. Кожен запуск пишеться в `trajectory.json`.

**Plan-and-Execute:** `planner > executor > replanner > (executor або END)`.
- **planner** - складає план (`Plan`) через `with_structured_output`.
- **executor** - виконує один крок плану вкладеним ReAct-агентом.
- **replanner** - після кожного кроку повертає `ReplanDecision`: `continue`, `replan` або `finish`.

**Checkpointer:** `SqliteSaver` зберігає стан у файл `agent_state.db`. Після зупинки посередині плану виконання продовжується з того самого місця за `thread_id`.

**RAG:** ChromaDB, 10 документів англійською. Агент сам вирішує, коли звертатися до бази знань.

**HITL:** `book_flight` винесено в окремий вузол `risky_tools`, перед яким граф зупиняється через `interrupt_before`. Approve: бронювання виконується. Reject: замість результату tool записується відмова, і агент повідомляє причину.

## Запуск

1. Активувати venv і встановити залежності: `uv pip install -r ../requirements.txt`.
2. Скопіювати `../.env.example` у `../.env` і вписати `OPENROUTER_API_KEY` (ключ OpenRouter).
3. Запустити потрібне демо: `python main.py react`, `plan`, `checkpoint` або `hitl`.
4. Тести (ключ не потрібен): `python -m pytest -v`.

## Приклади запитів

- Що вище: Еверест чи K2, і на скільки метрів?
- Чим відома Говерла і де вона знаходиться?
- Забронюй переліт з Києва до Варшави на 2027-01-15.
