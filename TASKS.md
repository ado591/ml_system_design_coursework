# Реестр задач

Статусы: `TODO` — в очереди; `IN_PROGRESS` — в работе; `DONE` — критерии приемки выполнены;
`BLOCKED` — есть конкретный блокер, требующий внешнего изменения; `SKIPPED` —
исключено из объема проекта с зафиксированной причиной. Зависимости и условия
приемки указаны в [плане](PROJECT_PLAN.md) и на [графе](PROJECT_PLAN.md#граф-зависимостей-задач).

| ID | Задача | Статус | Зависимости |
| --- | --- | --- | --- |
| SETUP-00 | Инициализация Python-проекта, проверок и проектного контекста | DONE | — |
| ARC-01 | Постановка задачи и формализация ML | DONE | SETUP-00 |
| DATA-01 | Контракты, версия, аудит данных и фиксированное групповое разбиение | DONE | SETUP-00 |
| ARC-02 | Высокоуровневая архитектура и C4 | DONE | ARC-01, DATA-01 |
| ARC-03 | Модельная подсистема и альтернативы | DONE | ARC-02 |
| ML-00 | Контур обучения, MLflow и протокол замеров | DONE | DATA-01, ARC-01 |
| ML-01 | Dummy Classifier | DONE | ML-00 |
| ML-02 | Logistic Regression | DONE | ML-01 |
| ML-03 | Random Forest на базовых признаках | DONE | ML-02 |
| ML-04 | Random Forest с расширенными признаками | DONE | ML-03 |
| ML-05 | CatBoost на признаках ML-04 | DONE | ML-04 |
| ML-06 | Подбор гиперпараметров и отбор признаков | DONE | ML-05 |
| ML-07 | Базовая 1D CNN | DONE | ML-06 |
| ML-08 | Исследование улучшений 1D CNN | SKIPPED | — |
| ML-09 | Soft Voting табличной модели и 1D CNN с равными весами | DONE | ML-06, ML-07 |
| ML-10 | Выбор, оценка holdout и регистрация production-модели | IN_PROGRESS | ML-09, ARC-03 |
| SVC-01 | API, контейнеризация и архитектура инференса | TODO | ARC-02, ML-10 |
| PERF-01 | Нагрузка, ресурсы, масштабирование и стоимость | TODO | SVC-01 |
| OPS-01 | Работающий CD и проверенный откат | TODO | SVC-01 |
| OPS-02 | Надежность, безопасность, мониторинг и обратная связь | TODO | SVC-01 |
| QA-01 | Программа V&V, матрица и доказательства | TODO | DATA-01, ML-10, PERF-01, OPS-01, OPS-02 |
| ARC-04 | ADR, компромиссы и эволюция | TODO | ARC-03, ML-10, PERF-01, OPS-02 |
| DOC-01 | Сборка SAD и аудит комплекта | TODO | QA-01, ARC-04 |
| DEF-01 | Презентация и Architecture Design Review | TODO | DOC-01 |

## Решение по ML-08

Итерации улучшения CNN исключены для сокращения сроков. Базовая CNN в ML-07
проверяет пользу временной модели и служит входом в ML-09. Для ML-08 обучение,
MLflow runs и оценка не проводились. Статус `SKIPPED` сохраняет запись в реестре.

## Закрытие SETUP-00

Созданы базовый пакет, lock-файл, команды локальной проверки, workflow CI, документы
планирования, каталог требований и каркас архитектурных материалов. Полный список
файлов приведен в [состоянии проекта](PROJECT_STATE.md).

Чистая установка на Python 3.11.15, Ruff, оба smoke-теста и проверка lock-файла прошли.
Workflow проверен локально. Первый запуск в GitHub Actions выявил, что `*.md` в
`.gitignore` исключало `README.md` из checkout. Правило удалено. Данные и модели
относятся к следующим этапам.

## Приемка DATA-01

Контракт, DVC, DFD, жизненный цикл и ADR реализованы. На полном снимке CareerCon 2019
проверены 3 810 размеченных окон, 73 группы, 9 классов и 3 816 окон внешнего теста.
Зафиксирован `group-split-v2`. Train/validation/holdout содержат 2 277/752/781 окно
и 43/15/15 групп. Все парные пересечения групп пусты. По согласованному исключению
сессия `hard_tiles` находится в train. Качество этого класса на новых сессиях
не измерено. DVC-восстановление и повторное вычисление дали идентичные файлы.
После ревью обе стадии используют `data/raw/X_test.csv`. В чистой копии с четырьмя
CSV в `data/raw` прошли общий `dvc repro` и команды аудита из обоих README.
`make check` — Ruff и 21 тест. Доказательства — в [отчете DATA-01](docs/data/report.md).

## Приемка ARC-01

[SAD 2.1 и 2.3](docs/architecture/sad.md) описывают задачу, участников, границы,
сценарии, последствия ошибок, успех, вариант без ML и основания для ML.
Формализация покрывает контракт, девять классов, baseline, модельные и прикладные
метрики, применимость и отказ. [C4 Context](docs/architecture/diagrams/c4-context.md)
и [схема принятия решения](docs/architecture/diagrams/model-and-decision.md)
показывают внешнего контроллера, отделенного от сервиса прогноза.

`make check` — Ruff и 21 тест. Проверены Mermaid и SHA-256 фиксированного
манифеста. Независимая оценка `hard_tiles` остается недоступной.
ARC-02 и ML-00 готовы к параллельному старту после принятия PR в `main`.
[Отчет ARC-01](docs/architecture/arc-01-report.md)

## Приемка ARC-02

[SAD 2.4](docs/architecture/sad.md#24-высокоуровневая-архитектура-high-level-design)
задает ответственность, интерфейсы, пять контуров, версии, критические пути
и реакции на F1–F5. [C4 Context](docs/architecture/diagrams/c4-context.md)
расширяет контекст ARC-01. [C4 Container](docs/architecture/diagrams/c4-container.md)
и [C4 Component](docs/architecture/diagrams/c4-component.md) показывают границы
и состав подсистем. [ADR 0004](docs/architecture/adr/0004-offline-online-boundary.md)
закрепляет разделение офлайн-контура и онлайн-исполнения.

Проверки и ограничения описаны в [отчете ARC-02](docs/architecture/arc-02-report.md).
ARC-03 готова к старту после принятия PR ARC-02.

## Приемка ML-00

Реализованы CLI, интерфейс адаптера, загрузка утвержденного split, общее ядро
преобразований, метрики, фолдовые артефакты и OOF. Описаны замеры, допуск,
переобучение и запрет автоматической смены версии. Синтетический MLflow run
`440bc08b094d404c8fdde92c03452b55` завершился успешно. `make check` — Ruff и 27 тестов.
На полном снимке проверен только загрузчик. Следующая ML-задача — ML-01.
[Отчет и результаты проверок](docs/training/ml-00-report.md)


## Приемка ARC-03

[SAD 2.6](docs/architecture/sad.md#26-архитектура-модельных-компонентов-model-design),
[две схемы](docs/architecture/diagrams/model-subsystem.md) и
[ADR 0006](docs/architecture/adr/0006-model-subsystem.md) фиксируют контракт ML-00,
четыре архитектурные альтернативы, критерии сравнения, версионирование, допуск
и отказ. Для окончательного выбора в ML-10 нужен
[пакет доказательств запланированных экспериментов](docs/architecture/model-subsystem.md#доказательства-для-ml-10).

`make check` — Ruff и 27 тестов. Проверены lock, SHA-256 split, ссылки и Mermaid.
Приемка и ограничения — в [отчете ARC-03](docs/architecture/arc-03-report.md).

## Приемка ML-01

DummyClassifier `most_frequent` фактически обучен отдельно на каждом из пяти
утвержденных development-фолдов. В MLflow run
`9b61f14aa4aa4929941b47831f729db2` сохранены метрики, матрицы ошибок, 3 008
OOF-прогнозов, профиль, lineage и пять bundle. Pooled Accuracy — 0,213431,
Macro F1 — 0,043973. Holdout исключен из обучения и оценки. `make check` —
Ruff и 29 тестов. [Отчёт и воспроизведение](docs/training/ml-01-report.md) ·
[Точка для графика](docs/training/model-development.json). Следующая ML-задача — ML-02.

## Приемка ML-02

Logistic Regression обучена на 60 признаках `imu-basic-stats-v1` с отдельным
`StandardScaler` на train каждого из пяти утверждённых фолдов. На 3 008
OOF-окнах Accuracy 0,334109 (+12,07 п.п.) и Macro F1 0,286288 (+24,23 п.п.)
относительно ML-01. Run `8126fac1ed9d4064ab58bb69b8c1518d` хранит OOF,
матрицы, метрики по классам, замеры, провенанс и пять bundle. Holdout исключён.
`make check` прошёл (Ruff и 32 теста). В development у `hard_tiles` нулевой
OOF support. Следующая задача — ML-03 на закреплённой версии признаков.
[Отчёт](docs/training/ml-02-report.md) · [График](docs/training/model-development.svg)

## Приемка ML-03

Random Forest с seed 42 обучен на тех же 60 признаках и пяти фолдах,
что и Logistic Regression. На 3 008 development OOF-окнах Accuracy 0,412234
и Macro F1 0,324996. MLflow run `127fa6c595f145ebbf3074bd89f7e5a6` содержит
OOF, модели, все метрики, матрицы ошибок, fit, latency, RSS, размер и MDI.
Три модели сравнены на одном CPU-профиле. Holdout исключён, у
`hard_tiles` нулевой OOF support. `make check` — Ruff и 33 теста.
ML-04 в очереди. [Отчёт и воспроизведение](docs/training/ml-03-report.md) ·
[Контрольная конфигурация](configs/training/ml-03.toml)

## Приемка ML-04

На пяти фолдах ML-03 выполнено 15 отдельных MLflow runs с той же конфигурацией
леса. Контроль воспроизвёл OOF ML-03 побайтово. Измерены восемь независимых
групп признаков, удаление абсолютной ориентации и дополнительное исключение
относительных углов. Для ML-05 зафиксированы 227 признаков в
[конфигурации](configs/training/ml-04-no-orientation.toml). Pooled Accuracy
51,23%, Macro F1 43,76%, p95 инференса 2,582 мс. Holdout не использован.
`make check` — Ruff и 42 теста. Проверено 45 120 OOF-векторов из 75 bundle.
[Абляции и стоимость](docs/training/ml-04-report.md) ·
[Журнал запусков](EXPERIMENTS.md).

## Приемка ML-05

CatBoost обучен на 227 признаках ML-04 и тех же пяти групповых
development-фолдах. В MLflow run `865529bd88ad44f080d50dd8a93eaf22` сохранены
3 008 OOF-прогнозов, метрики, матрицы ошибок, профили и пять bundle.
Pooled Accuracy 53,69% (+2,46 п.п.), Macro F1 47,24% (+3,48 п.п.).
Fit 271,33 с, p95 инференса 0,585 мс, максимальный bundle 1,51 МиБ.
Holdout исключён. `make check` — Ruff и 43 теста. Проверены назначения и
вероятности всех OOF-окон. Следующая задача — ML-06.
[Отчёт](docs/training/ml-05-report.md) · [График](docs/training/model-development.svg)

## Приемка ML-06

Optuna завершила 10 из 10 trials за 95,6 с на закреплённой внутренней
групповой validation, с early stopping CatBoost и прежними 227 признаками.
Выбранная по внутреннему Macro F1 конфигурация переобучена на пяти
утверждённых development-фолдах с 71 деревом. На 3 008 OOF-окнах
Accuracy составила 49,34%, Macro F1 — 40,87% (−6,37 п.п. к ML-05).
Исходный CatBoost ML-05 остаётся лучшим классическим вариантом.
Holdout исключён. MLflow run OOF `a1f20500e15b421ca1079208720bcafc`.
`make check` — Ruff и 44 теста. Проверены `uv lock --check`, история
всех trials и восстановление 3 008 прогнозов из пяти bundle.
ML-07 в очереди.
[Отчёт](docs/training/ml-06-report.md) · [История Optuna](docs/training/ml-06-optuna.json) ·
[График моделей](docs/training/model-development.svg)

## Приемка ML-07

Одна конфигурация 1D CNN обучена на CPU на пяти закреплённых фолдах.
Нормализация подогнана по внутреннему train, early stopping использовал
внутреннюю группированную validation. Holdout исключён.
На 3 008 development OOF-окнах Accuracy составила 28,82% и Macro F1 — 19,41%.
На том же CPU-профиле fit пяти фолдов занял 27,48 с, p95 инференса — 0,170 мс,
максимальный bundle — 40,83 КиБ.
В MLflow run `cb553081b6914b7dbe7e7292a6b5b126` сохранены OOF, метрики, кривые и
пять проверенных чекпойнтов. CNN уступила CatBoost ML-05 по качеству.
`make check` — Ruff и 47 тестов. Прошли `uv lock --check`, сверка OOF
с ML-05 и восстановление всех прогнозов из чекпойнтов.
Следующая задача — ML-09. ML-08 пропущена для сокращения плана.
[Отчёт](docs/training/ml-07-report.md) · [Кривые обучения](docs/training/ml-07-learning-curves.svg) ·
[График моделей](docs/training/model-development.svg)

## Приемка ML-09

Равновесный Soft Voting использует CatBoost ML-05 и 1D CNN ML-07. Сверены
3 008 сохранённых OOF-векторов каждого исходного run по сериям, группам,
фолдам и словарю. Загруженные пять пар воспроизвели вероятности исходных
моделей и ансамбля. Accuracy 52,49%, Macro F1 45,62%, CPU p95 0,682 мс,
максимальный комплект 1 625 043 байта. Holdout исключён.
MLflow run `d3f528c5d0ee44b8a156b2ca4e17290d` содержит сравнение, метрики
по классам, матрицы ошибок, профили и комплекты. `make check` — Ruff и 56
тестов, `uv lock --check` прошла. Следующая задача — ML-10.
[Отчёт](docs/training/ml-09-report.md) · [Сравнение ARC-03](docs/architecture/model-subsystem.md#альтернативы)
