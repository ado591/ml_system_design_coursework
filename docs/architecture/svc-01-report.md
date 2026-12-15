# Отчет SVC-01 · 14 декабря 2026 года

Реализация API, контейнеризации и архитектуры завершена для проверки
в режиме `evaluation`. Production-приемка заблокирована решением ML-10.
Для продолжения нужны решение владельца контроллера по применимости и рискам,
независимая проверка по согласованному протоколу, допущенная неизменяемая
версия MLflow Registry и повторение smoke с доверенными настройками релиза.
[Model Card](../training/ml-10-model-card.md) · [ADR по допуску](adr/0008-ml-10-selection.md)

## Доказательства

| Проверка | Результат |
| --- | --- |
| `UV_CACHE_DIR=.uv-cache UV_PYTHON_INSTALL_DIR=.uv-python make check` | Ruff, проверка форматирования и 95 тестов Pytest |
| `UV_CACHE_DIR=.uv-cache UV_PYTHON_INSTALL_DIR=.uv-python uv lock --check` и `git diff --check` | Lock согласован, 157 пакетов. Ошибок diff нет |
| `IMU_PORT=18080 docker compose --env-file configs/svc-01-evaluation.env -p imu-svc01 up --build -d --wait --wait-timeout 60` | Docker Engine 28.0.4, Linux arm64, контейнер готов |
| `python scripts/smoke_serving.py --url http://127.0.0.1:18080` с закрепленными переменными | Все девять development-окон воспроизвели классы, решения и оценки ML-10. Максимальная абсолютная разница офлайн/HTTP и эталона — 0,0 при допуске 1e-12. Порядок измерений на HTTP-входе обращен |
| Тот же HTTP smoke | `/health`, `/ready`, `/model/info`, `/metrics` доступны. Проверены `predicted`, `low_confidence`, `out_of_domain`, HTTP 422 и 413. `unvalidated_class`, тайм-ауты и перегрузка проверены интеграционными тестами с управляемыми входами |
| `python scripts/replay_imu.py data/raw/X_train.csv --series-id 1 --url http://127.0.0.1:18080` | Validation-окно получило `predicted`, `concrete`, confidence `0.6015910797080304`, версия `careercon-catboost-ml10-v1`, схема `imu-window-v1`, режим `evaluation` |
| Повторный Compose smoke с синтетическим CBM | 18 окон, максимальная разница 0,0. По HTTP проверены `unvalidated_class`, `low_confidence` и `out_of_domain` |
| Compose с измененной копией payload ML-10 и отдельно с ML-10 в production-режиме | В обоих случаях `/health` вернул 200, `/ready`, `/model/info` и `/predict` вернули 503. Логи подтвердили ошибку SHA-256 и отсутствие допуска соответственно |

Локальный образ `imu-surface:svc-01`, ID
`sha256:9cab3931318ec817ab1aac2432ff9ed8adbab3c181a8a9265a78356637d3528a`,
Python 3.11.18, 245 015 673 байта по `docker image inspect`.
Проверены UID 10001, отсутствие `/app/data` и пакетов MLflow, DVC,
PyTorch и Pytest внутри контейнера.

При первом запуске порт 8000 был занят. Повторный запуск использовал 18080.
Первоначальный транспортный replay включал окно 0 из holdout и вернул
`abstained(low_confidence)` с оценкой 0,469966. Его метка не читалась,
модель и политика не менялись. Паритет и финальная демонстрация использовали
development-окна. Проверка SVC-01 не измеряет качество модели, задержку под
нагрузкой или готовность CD.

## Артефакты и зависимые задачи

| Артефакт | Путь |
| --- | --- |
| HTTP-контракт, запуск и эксплуатационные ограничения | [serving.md](serving.md) |
| Проверка и загрузка, схемы, FastAPI | [serving](../../src/imu_surface/serving/) |
| Docker и Compose | [Dockerfile](../../Dockerfile) · [compose.yml](../../compose.yml) |
| Replay, smoke и интеграционные проверки | [scripts](../../scripts/) · [test_serving.py](../../tests/test_serving.py) |
| Диаграммы и ADR | [Deployment](diagrams/deployment.md) · [Sequence](diagrams/inference-sequence.md) · [ADR 0009](adr/0009-online-inference.md) |

После принятия PR инженерные работы могут стартовать параллельно.

- PERF-01 может замерять образ, текущий CatBoost и HTTP-путь в режиме
  `evaluation`. Результаты для production потребуют повторения на допущенном
  артефакте и целевом профиле.
- OPS-01 может подключать публикацию, staging smoke и сценарий отката на
  проверочных версиях. Production-релиз ждет допущенный комплект.
- OPS-02 может строить мониторинг probe, тайм-аутов, отказов и saturation
  по `/metrics`, разбирать отказ загрузки, проектировать учет дрейфа и обратной связи.
