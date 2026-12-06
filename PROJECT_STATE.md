# Состояние проекта

Обновлено 6 декабря 2026 года. **DATA-01 завершена** на `feat/01-data-engineering`
от `main` (`3bcd50d`). Зависимость SETUP-00 имеет статус DONE.

## DATA-01. Артефакты и фактические проверки

| Группа | Артефакты и доказательства |
| --- | --- |
| Контракт и команды | [Код](src/imu_surface/prepare_data.py), [схема и жизненный цикл](docs/data/README.md), [тесты](tests/test_data_preparation.py) |
| Реальный аудит | [Полный отчет JSON](docs/data/careercon-audit.json). Проверены 487 680 размеченных измерений, 3 810 окон, 73 группы, 9 классов и 488 448 измерений внешнего теста. Проверки окон, меток и шаблона прошли |
| Версионирование | [DVC-указатель исходных CSV](data/raw.dvc), [стадии](dvc.yaml), [lock](dvc.lock). `dvc checkout` в отдельной копии восстановил исходники, отчет и манифест. Принудительный повторный запуск дал идентичный результат |
| Групповое разбиение | `group-split-v2`, seed 42. Train/validation/holdout — 2 277/752/781 окно и 43/15/15 групп. Пересечения по `group_id` отсутствуют. Все 21 окно `hard_tiles` из одной сессии находятся в train по [согласованному ADR](docs/architecture/adr/0003-hard-tiles-coverage.md) |
| Архитектура | [DFD](docs/architecture/diagrams/data-flow.md), [ADR разбиения](docs/architecture/adr/0001-group-split.md), [ADR хранения](docs/architecture/adr/0002-data-storage.md) |
| Проверки | `uv sync --locked --group data`, `make check`, `uv lock --check` прошли в чистой копии на Python 3.11.15, Ruff и 21 тест. [Отчет для PR](docs/data/report.md) |

После ревью проверили общий `dvc repro` и команды аудита из обоих README в чистой
копии с единственным набором CSV в `data/raw`. Оба аудита и манифест воспроизвелись
побайтово.

На новых сессиях `hard_tiles` качество пока не измеряется. DVC-объекты доступны
из локального кэша. Общий remote требует разрешенного хранилища.
Модельных экспериментов нет.

## Следующая задача

ARC-01 — постановка задачи и формализация ML. Задача в очереди.
При подключении обучения использовать зафиксированный манифест и учитывать
нулевой support `hard_tiles` в validation и holdout.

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
