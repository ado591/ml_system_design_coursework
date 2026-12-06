# Определение типа поверхности по данным IMU-датчиков робота

Курсовой проект по ML System Design. Цель — по одному окну измерений IMU определить
тип поверхности и воспроизводимо сравнить модели по качеству и стоимости инференса.
Источник данных — [Kaggle CareerCon 2019](https://www.kaggle.com/competitions/career-con-2019/overview).

## Запуск текущей версии

Для локальной работы нужны Python 3.11, uv 0.11.3 и Make. Команды запускаются из корня проекта.
Системный Python 3.11 можно заменить управляемым окружением через `uv python install 3.11`.

```bash
make sync
make check
```

По отдельности доступны `make lint` (Ruff и проверка форматирования) и `make test` (Pytest).
Без Make используются `uv sync --locked`, `uv run --locked ruff check .`,
`uv run --locked ruff format --check .` и `uv run --locked pytest`.
Файл `uv.lock` фиксирует версии зависимостей. При добавлении зависимостей обновляйте его
через uv и проверяйте изменения в том же PR. Зависимости обучения, инференса и разработки
добавляются к своим этапам. Текущая установка включает пакет и инструменты проверок.

Доступные сейчас точки входа — импорт `imu_surface` и команды проверок. Загрузка данных,
обучение, API и деплой появятся на этапах, указанных в плане. Workflow запускает локальные
команды на Ubuntu с Python 3.11 при push и pull request.

## Навигация

- [Состояние и следующая задача](PROJECT_STATE.md)
- [План](PROJECT_PLAN.md) и [реестр задач](TASKS.md)
- [Требования](docs/requirements.md) и [методические указания](docs/reference/ML_System_Design_Final_Project.md)
- [Диаграммы](docs/architecture/diagrams/README.md) и [ADR](docs/architecture/adr/README.md)
- [Правила для агентов](AGENTS.md) и [журнал экспериментов](EXPERIMENTS.md)
