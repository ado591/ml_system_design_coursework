# Состояние проекта

Обновлено 14 декабря 2026 года. **SVC-01 реализована и проверена в Docker в режиме `evaluation`. Production-приемка заблокирована.**
ML-10 принята в `main` (PR #14) с итогом о недопуске к production.
ML-09 принята в `main` (PR #13).
ML-07 принята в `main` (PR #12).
ML-06 принята в `main` (PR #11).
ML-05 принята в `main` (PR #10).
ML-04 принята в `main` (PR #9).
ML-01, ML-02 и ML-03 приняты в `main` (PR #6, #7 и #8).
ARC-02, ML-00 и ARC-03 приняты в `main` (PR #3, #4 и #5). SETUP-00,
DATA-01 и ARC-01 имеют статус DONE.

## SVC-01. API и контейнерный инференс

В `feat/svc-01` доступны FastAPI, общий с ML-10 pipeline, проверка SHA-256
и совместимости, Docker/Compose, CSV replay, архитектурные диаграммы и ADR.
Docker smoke исходного кандидата воспроизвел девять development-прогнозов
с максимальной разницей 0,0 и вернул `concrete` на validation-серии 1.
`make check` прошла с 95 тестами. Для CI предусмотрен отдельный smoke на
синтетическом CBM.
[Инструкции и схема API](docs/architecture/serving.md) · [Отчет](docs/architecture/svc-01-report.md)

## ML-10. Финальный выбор и независимая приемка

CatBoost ML-05 выбран по пяти групповым development-фолдам
(53,69% Accuracy, 47,24% Macro F1). Конфигурация и протокол закреплены
в `3dcfe2a`, обученный комплект — в `118ed7a` до обращения к holdout.
Fit на 3 029 development-окнах занял 56,900 с. На 781 holdout-окне
Accuracy 54,55%, Macro F1 40,94%, покрытие 65,43%, риск 35,23%.
У `fine_concrete` и `hard_tiles_large_space` Recall равен 0%.
Офлайн-пороги пройдены, согласование владельца контроллера отсутствует.
Комплект кандидата сохранен в локальном MLflow Tracking и воспроизвел
девять прогнозов после загрузки. Registry version отсутствует.
Проверки — `make check` (59 тестов), `uv lock --check` и сверка 14 файлов
между локальными артефактами и MLflow.
[Отчет](docs/training/ml-10-report.md) · [ADR](docs/architecture/adr/0008-ml-10-selection.md) ·
[Model Card](docs/training/ml-10-model-card.md) · [Контракт SVC-01](docs/architecture/svc-01-model-handoff.md)

## ML-09. Soft Voting CatBoost и 1D CNN

Сохранённые OOF ML-05 и ML-07 объединены с весами 0,5/0,5 на 3 008 окнах
из пяти development-фолдов. Accuracy 52,49%, Macro F1 45,62%
(−1,62 п.п. к CatBoost), CPU p95 0,682 мс, максимальный комплект 1 625 043 байта.
Загружаемый комплект воспроизвёл вероятности обеих ветвей и ансамбля на всех
OOF-окнах. MLflow run `d3f528c5d0ee44b8a156b2ca4e17290d` содержит сравнение
трёх вариантов и пять пар моделей. Переобучения не было, holdout исключён.
Прошли `make check` (Ruff и 56 тестов), `uv lock --check` и побайтовая
сверка 29 артефактов в MLflow.
[Отчёт](docs/training/ml-09-report.md) · [Результаты](docs/training/ml-09-results.json) ·
[Сравнение ARC-03](docs/architecture/model-subsystem.md#альтернативы)

## ML-07. Базовая 1D CNN на исходных окнах IMU

PyTorch CNN принимает окно 128 × 10. Для каждого внешнего фолда
нормализация, оптимизация и early stopping разделены по внутренним
группам, внешний validation используется для OOF.
На 3 008 development OOF-окнах Accuracy составила 28,82% и Macro F1 — 19,41%.
На том же CPU-профиле fit пяти фолдов занял 27,48 с, p95 инференса — 0,170 мс,
максимальный bundle — 40,83 КиБ.
Лучшей классической моделью остаётся ML-05 с Macro F1 47,24%.
Сравнительный MLflow run `cb553081b6914b7dbe7e7292a6b5b126` хранит пять
чекпойнтов, кривые, измерения и 3 008 OOF-векторов. Holdout исключён.
Прошли `make check` (Ruff и 47 тестов), `uv lock --check` и сверка
всех прогнозов из чекпойнтов с OOF. Оба прогона отражены в журнале.
[Отчёт](docs/training/ml-07-report.md) · [График](docs/training/model-development.svg)

## ML-06. Ограниченная оптимизация CatBoost

На фиксированной групповой validation проведено 10 trials за 95,6 с.
Early stopping и Optuna использовали только внутреннюю validation.
Выбранная конфигурация с 71 деревом на пяти закреплённых development-фолдах
получила Accuracy 49,34%, Macro F1 40,87% (−6,37 п.п. к ML-05).
Macro F1 снизился на каждом фолде. Максимальный bundle уменьшился до
0,367 МиБ, а p95 инференса составил 0,601 мс. Сохраняется кандидат ML-05
(run `865529bd88ad44f080d50dd8a93eaf22`). Holdout исключён.
OOF run `a1f20500e15b421ca1079208720bcafc` хранит пять bundle и
историю Optuna. Прошли `make check` (Ruff и 44 теста), `uv lock --check`,
сверка 10 trials и воспроизведение 3 008 OOF-прогнозов.
[Отчёт](docs/training/ml-06-report.md) ·
[План поиска](configs/training/ml-06-study.toml) ·
[Классический кандидат](configs/training/ml-05.toml)

## ML-05. CatBoost на признаках ML-04

Один запуск на закреплённых 227 признаках и пяти development-фолдах дал
Accuracy 53,69% и Macro F1 47,24% (+2,46 и +3,48 п.п. к Random Forest ML-04).
Fit 271,33 с, p95 инференса 0,585 мс, максимальный bundle 1,51 МиБ.
MLflow run `865529bd88ad44f080d50dd8a93eaf22` содержит метрики, OOF, матрицы
ошибок, замеры и пять bundle. Holdout исключён, у `hard_tiles` нулевой OOF
support. `make check` прошёл с 43 тестами, проверены все 3 008 OOF-векторов
из сохранённых bundle. [Отчёт](docs/training/ml-05-report.md) ·
[График](docs/training/model-development.svg)

## ML-04. Абляции признаков Random Forest

15 MLflow runs на пяти закреплённых development-фолдах сравнили прежний
Random Forest с расширенными признаками. Контроль воспроизведён побайтово.
Выбраны 227 инерциальных признаков без статистик абсолютной ориентации
и относительных углов. Accuracy 51,23%, Macro F1 43,76% (+10,01 и +11,26 п.п.
к контролю), p95 извлечения 0,357 мс, p95 инференса 2,582 мс,
bundle до 12,56 МиБ. MLflow run `52db4ef4d0314bda974d85d44061cadd`.
Holdout исключён. У `hard_tiles` нулевой OOF support. Прошли `make check`
и воспроизведение 45 120 OOF-векторов из 75 bundle.
[Отчёт](docs/training/ml-04-report.md) ·
[Конфигурация](configs/training/ml-04-no-orientation.toml) ·
[Схема признаков](docs/training/extended-features-v1.md)

## ML-03. Random Forest

На тех же 60 признаках `imu-basic-stats-v1` и пяти development-фолдах
Random Forest получил OOF Accuracy 0,412234 и Macro F1 0,324996.
Прирост к Logistic Regression — 7,81 и 3,87 п.п., к Dummy — 19,88 и 28,10 п.п.
В едином CPU-профиле fit занял 3,132050 с, p95 составил 2,256875 мс,
пиковый RSS процесса обучения — 923,05 МиБ, максимальный bundle — 7 701 582 байта.
MLflow run `127fa6c595f145ebbf3074bd89f7e5a6` хранит метрики, 3 008 OOF,
матрицы, MDI всех признаков по фолдам и пять bundle. Holdout исключён.
У `hard_tiles` нулевой OOF support, у `carpet` — нулевой OOF recall.
`make check` — Ruff и 33 теста. Проверено точное воспроизведение
OOF-вероятностей из bundle.
[Сравнительный отчёт](docs/training/ml-03-report.md) ·
[График](docs/training/model-development.svg)

## ML-02. Logistic Regression

На пяти утверждённых фолдах модель получила OOF Accuracy 0,334109
(+12,07 п.п. к Dummy) и Macro F1 0,286288 (+24,23 п.п.). Профиль
`in-process-v1` — fit 0,963961 с по пяти фолдам, p95 0,273208 мс,
максимальный bundle 8 187 байт. MLflow run
`8126fac1ed9d4064ab58bb69b8c1518d` содержит все метрики, OOF и пять bundle.
Проверены 3 008 прогнозов из загруженных bundle и параметры scaler по train
каждого фолда. `make check` — Ruff и 32 теста. Holdout исключён, у
`hard_tiles` нулевой OOF support и 20 ложноположительных прогнозов.
[Отчёт](docs/training/ml-02-report.md) · [Схема признаков](docs/training/basic-features-v1.md) ·
[График](docs/training/model-development.svg)

## ML-01. Первый измеренный baseline

DummyClassifier `most_frequent` на пяти закрепленных development-фолдах получил
OOF Accuracy 0,213431 и Macro F1 0,043973 (3 008 окон, 57 групп). В каждом
фолде предсказан `concrete`. Группа `hard_tiles` сохраняется в train каждого
фолда, holdout исключен из обучения и оценки. MLflow run
`9b61f14aa4aa4929941b47831f729db2` хранит полные OOF, матрицы ошибок,
профиль, lineage и пять bundle. `make check` — Ruff и 29 тестов.
Повтор после слияния с `main` (run `9282a102769b41ed8efa6d0b4b9dfc7d`)
воспроизвёл OOF побайтово и подтвердил все метрики качества.
[Отчёт](docs/training/ml-01-report.md) · [ADR CV](docs/architecture/adr/0007-development-group-cv.md) ·
[Первый результат для графика](docs/training/model-development.json)

## ARC-03. Артефакты и фактические проверки

[SAD 2.6](docs/architecture/sad.md#26-архитектура-модельных-компонентов-model-design),
[модельная подсистема](docs/architecture/model-subsystem.md),
[Mermaid-схемы](docs/architecture/diagrams/model-subsystem.md) и
[ADR 0006](docs/architecture/adr/0006-model-subsystem.md) описывают контракт
преобразований и модели, четыре варианта композиции, сравнение ресурсов и
качества, артефакты, Champion–Challenger и правила отказа.

`make check` (Ruff и 27 тестов), проверка lock, SHA-256 split, локальных ссылок
и SVG-рендер обеих схем прошли. На CareerCon модели в ARC-03 не обучались.
Итог ML-10 и ограничения допуска зафиксированы в ADR 0008.
[Отчет ARC-03](docs/architecture/arc-03-report.md)

## ML-00. Артефакты и фактические проверки

[Контур обучения и передача ML-01](docs/training/README.md) описывают CLI,
фиксированный split, интерфейс адаптера, OOF, метрики, MLflow и замеры.
[Training Pipeline](docs/architecture/diagrams/training-pipeline.md) и
[ADR 0005](docs/architecture/adr/0005-ml-00-training-tracking.md) фиксируют
разделение development и приемки, регистрацию, условия переобучения и допуска.

`make check` — Ruff и 27 тестов. Синтетический run
`440bc08b094d404c8fdde92c03452b55` завершился успешно. Загрузчик CareerCon
подтвердил 2 277 train и 752 validation окна, 43 и 15 групп, девять классов
в словаре и нулевой support `hard_tiles` в validation. Обучение проводилось
на синтетической фикстуре. [Отчет, ограничения и согласование веток](docs/training/ml-00-report.md)

## ARC-02. Артефакты и фактические проверки

[SAD 2.4](docs/architecture/sad.md#24-высокоуровневая-архитектура-high-level-design)
описывает обязанности, форматы, версионирование, критические пути и точки отказа
для данных, обучения, инференса, контроля и обратной связи.
[C4 Context](docs/architecture/diagrams/c4-context.md),
[C4 Container](docs/architecture/diagrams/c4-container.md) и
[C4 Component](docs/architecture/diagrams/c4-component.md) отличают выполненные
части от целевых. [ADR 0004](docs/architecture/adr/0004-offline-online-boundary.md)
фиксирует границу офлайн-процессов и онлайн-исполнения.

Прошли `make check` (21 тест), `uv lock --check`, разбор и рендер пяти
C4-диаграмм, проверка ссылок и SHA-256 действующего split. Модели не обучались.
Контракт загрузчика ML-00 и проект поставки уточнены в ARC-03. [Отчет ARC-02](docs/architecture/arc-02-report.md)

## ARC-01. Артефакты и фактические проверки

[SAD 2.1 и 2.3](docs/architecture/sad.md) фиксируют прикладную задачу, границы,
пороговый вариант, multiclass-контракт, baseline, метрики и условия отказа.
[C4 Context](docs/architecture/diagrams/c4-context.md) и
[схема решения](docs/architecture/diagrams/model-and-decision.md) описывают
симулятор, минимальный сервис и ответственность внешнего контроллера.

`make check` и `uv lock --check` прошли. Проверены рендеринг двух Mermaid-схем,
ссылки, соответствие DATA-01 и хеш действующего манифеста.
[Отчет ARC-01 и готовность последующих задач](docs/architecture/arc-01-report.md)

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
DATA-01 ограничилась аудитом данных.

## Следующие задачи

После принятия PR SVC-01 PERF-01, OPS-01 и OPS-02 могут стартовать параллельно
на проверочном контуре. Критерий production-приемки SVC-01 остается открытым
до появления допущенной версии MLflow Registry. Владелец контроллера
согласует применимость и риски по классам, а команда оформляет отдельный
план независимой оценки. Production-релиз и откат входят в OPS-01.
[План и зависимости](PROJECT_PLAN.md) ·
[Границы проверки SVC-01](docs/architecture/svc-01-report.md#артефакты-и-зависимые-задачи)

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
