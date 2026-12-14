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
Без Make используются `uv sync --locked --group train --group serve`, `uv run --locked ruff check .`,
`uv run --locked ruff format --check .` и `uv run --locked --group train --group serve pytest`.
Файл `uv.lock` фиксирует версии зависимостей. При добавлении зависимостей обновляйте его
через uv и проверяйте изменения в том же PR. Зависимости обучения, инференса и разработки
добавляются к своим этапам. Текущая установка включает пакет и инструменты проверок.

## API и Docker

Для локальной проверки используются Docker с Compose и замороженный комплект ML-10.
Сервис по умолчанию ожидает допущенную версию. Для проверки транспорта и паритета
кандидат запускается в режиме `evaluation` на локальном интерфейсе.

```bash
docker compose --env-file configs/svc-01-evaluation.env up --build -d --wait
uv run --locked --group serve python scripts/replay_imu.py data/raw/X_train.csv --series-id 1
docker compose --env-file configs/svc-01-evaluation.env down
```

[Комплект модели, контракт HTTP, команды smoke и результаты](docs/architecture/serving.md)

## Подготовка данных

После импорта или восстановления данных запустите аудит из корня проекта:

```bash
uv run --locked python -m imu_surface.prepare_data audit-test --input data/raw/X_test.csv
```

[Контракт и команды DVC](docs/data/README.md) описывают импорт полного набора и
групповое разбиение. Фактические результаты аудита и группового разбиения DATA-01
приведены в [отчете для PR](docs/data/report.md). Workflow запускает локальные команды
на Ubuntu с Python 3.11 при push и pull request.

## Навигация

- [Состояние и следующая задача](PROJECT_STATE.md)
- [План](PROJECT_PLAN.md) и [реестр задач](TASKS.md)
- [Требования](docs/requirements.md) и [методические указания](docs/reference/ML_System_Design_Final_Project.md)
- [SAD 2.1 и 2.3](docs/architecture/sad.md) и [отчет ARC-01](docs/architecture/arc-01-report.md)
- [Диаграммы](docs/architecture/diagrams/README.md) и [ADR](docs/architecture/adr/README.md)
- [Правила для агентов](AGENTS.md) и [журнал экспериментов](EXPERIMENTS.md)
