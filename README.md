# Autonomous-Agent-Design
Autonomous Agent Design home work and tasks

## Структура

```
.env.example        ключі: скопіювати у .env
requirements.txt    спільні залежності
.vscode/            запуск, дебаг і налаштування редактора
HM1/ ... HM4/       домашні завдання, у кожного свій README
```

## Запуск

```
uv venv --python 3.13
.venv\Scripts\activate
uv pip install -r requirements.txt
```

Скопіювати `.env.example` у `.env` і вписати ключі. Тести запускати з папки завдання: `cd HM4`, потім `python -m pytest -v`.
