# Deployment Diagram · SVC-01

```mermaid
flowchart LR
    Client["Клиент: replay_imu.py или контроллер"]
    Tracker["MLflow Tracking / Registry<br/>Fit run · кандидат или допущенная версия"]
    Release["Оператор релиза<br/>Repo + доверенные настройки"]
    CI["GitHub Actions CI<br/>Синтетический комплект, Compose smoke"]
    Observe["Потребитель метрик · OPS-02"]
    LB["Балансировщик и TLS<br/>Проект эксплуатации"]
    subgraph Host["Хост Docker · локальный запуск Compose"]
        Local["Комплект на диске<br/>candidate.json, CBM, bundle.json, policy.json, smoke.json"]
        subgraph Container["Один контейнер · пользователь 10001"]
            API["Uvicorn / FastAPI<br/>Обработка HTTP и пробы"]
            Worker["Один исполнитель CPU<br/>128×10 → imu-extended-v1 → CatBoost → политика"]
        end
    end
    Tracker -->|"Скачивание до запуска"| Local
    Release -.->|"Шаблон Compose, версия, run ID, SHA-256"| API
    Local -->|"read-only mount · проверка при старте"| API
    API -->|"Проверенный CBM, версия, политика"| Worker
    Client -->|"Локально: HTTP /predict, imu-window-v1"| API
    Client -.->|"Проект: HTTPS; доставка только в ready-реплики"| LB
    LB -.->|"HTTP /ready и /predict"| API
    API -->|"Класс или отказ, оценки, версия, X-Request-ID"| Client
    Observe -.->|"GET /metrics по репликам"| API
    CI -.->|"Проверка кода и образа"| Container
```

Сплошные ребра показывают локальный путь модели и данных. Пунктиром показаны
управляющие сигналы, CI и компоненты будущего развертывания. Ошибка проверки
комплекта оставляет реплику живой, но исключает ее из маршрутизации.
Контроллер будет связывать подтвержденную разметку и версию ответа по
`X-Request-ID` в контуре OPS-02. [Контракт и запуск](../serving.md)
