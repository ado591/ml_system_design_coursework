# Состояние проекта

Обновлено 6 декабря 2026 года. DATA-01 подготовлена на `feat/01-data-engineering` от
`main` (`3bcd50d`). Зависимость SETUP-00 имеет статус DONE. Полная приемка DATA-01
заблокирована отсутствием размеченных данных и шаблона Kaggle.

## DATA-01. Артефакты и фактические проверки

| Группа | Артефакты и доказательства |
| --- | --- |
| Контракт и команды | [Код](src/imu_surface/prepare_data.py), [схема и жизненный цикл](docs/data/README.md), [тесты](tests/test_data_preparation.py) |
| Реальный аудит | [Отчет JSON](docs/data/x-test-audit.json). В предоставленном `X_test.csv` 488 448 строк, 3 816 окон по 128 измерений, 0 дубликатов, пропусков и нарушений порядка |
| Версионирование | [DVC-указатель](data/X_test.csv.dvc), [стадии](dvc.yaml), [lock](dvc.lock). `dvc repro audit-test` и восстановление CSV и отчета из локального кэша подтверждены |
| Групповое разбиение | `group-split-v1`, seed 42, покрытие классов и нулевые пересечения групп подтверждены на синтетической фикстуре. Полный DVC-этап запущен с `--source synthetic` в отдельной копии |
| Архитектура | [DFD](docs/architecture/diagrams/data-flow.md), [ADR разбиения](docs/architecture/adr/0001-group-split.md), [ADR хранения](docs/architecture/adr/0002-data-storage.md) |
| Проверки | `make sync`, `make check`, `uv lock --check` прошли в чистой копии на Python 3.11.15, Ruff и 20 тестов. [Отчет для PR](docs/data/report.md) |

## Следующая работа

Завершить DATA-01 после получения официальных `X_train.csv`, `y_train.csv` и
`sample_submission.csv`. Официальный CLI Kaggle запросил авторизацию. После импорта
проверить покрытие классов и групп, зафиксировать манифест и аудит через `dvc repro prepare`.
Совместное DVC-хранилище требует разрешенного доступа. Модельных экспериментов нет.

## История SETUP-00

### Созданные файлы

| Группа | Файлы |
| --- | --- |
| Python и зависимости | `pyproject.toml`, `uv.lock`, `.python-version`, `src/imu_surface/__init__.py` |
| Проверки и Git | `Makefile`, `.gitignore`, `.github/workflows/ci.yml`, `tests/test_smoke.py` |
| Инструкции и координация | `README.md`, `AGENTS.md`, `PROJECT_PLAN.md`, `TASKS.md`, `PROJECT_STATE.md`, `EXPERIMENTS.md` |
| Требования и архитектура | `docs/requirements.md`, `docs/architecture/diagrams/README.md`, `docs/architecture/adr/README.md` (включает шаблон ADR) |

Использована исходная методичка `docs/reference/ML_System_Design_Final_Project.md`.
Упомянутый исходный DOCX отсутствует в рабочей копии. Markdown прочитан полностью и сохранен.

### Проверки и ограничения

| Проверка | Результат |
| --- | --- |
| `make sync` | Новое `.venv` создано на CPython 3.11.15, установлен пакет и минимальные dev-зависимости из lock-файла |
| `make check` | Ruff lint и format-check прошли, Pytest — 2 passed |
| `uv lock --check` | Lock-файл согласован с проектом |
| CI workflow | Первый запуск на GitHub завершился ошибкой сборки: правило `*.md` исключало обязательный `README.md`. После удаления правила `make sync` и `make check` прошли в чистой копии из файлов, видимых Git |
| Git ignore | Проверены правила на примерах датасета, секретов, DVC-кэша, MLflow и весов, а также доступность DVC-указателя и примера окружения |
| Документация | Сверены 24 задачи в плане и реестре, 26 уникальных требований и относительные ссылки в новых документах |

Локальные проверки выполнены на macOS arm64. CD, FastAPI и Docker Compose относятся к
следующим этапам. На этапе SETUP-00 данные Kaggle не скачивались и модели не обучались. Значения A1–A5 в каталоге требований — проектные допущения.
