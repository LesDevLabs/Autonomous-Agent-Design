# ReAct-агент для географічних запитів

Агент відповідає на питання про координати міст, відстані між ними та висоту гір.
Побудований на LangGraph з LLM через OpenRouter (ChatOpenAI).

Tools:
- `get_city_coordinates` — координати міста
- `calculate_distance` — пряма відстань між двома містами, км
- `get_mountain_height` — висота гори, м

## Архітектура
Граф agent → tools → agent з conditional edge; після циклу вузол formatter повертає
структуровану відповідь (answer, confidence, sources).
Захист: max_steps = 10, timeout = 60 с, зупинка після 3 однакових tool calls поспіль.

## Запуск
1. Активувати venv і встановити залежності: `uv pip install -r ../requirements.txt`.
2. Скопіювати `../.env.example` у `../.env` і вписати `OPENROUTER_API_KEY` (ключ OpenRouter).
3. Запустити демо: `python main.py tools`, `react`, `limits` або `cases`. Результати: `trajectory.json`, а після `cases` ще й `test_results.json`.

## Обмеження
Дані mock: відстані є лише для кількох пар міст, для інших tool повертає not found.

## Висновок
Агент правильно обирає tools і бере числа з їхніх результатів. Кількість кроків майже не залежить від складності, бо незалежні виклики модель робить паралельно за один крок. У тестах агент не доходив до лімітів max_steps і timeout. Для неіснуючих місць модель може відповісти без tool.
