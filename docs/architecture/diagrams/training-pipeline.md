# Training Pipeline

Development-контур ML-00 и отдельная приемка ML-10. Сплошные стрелки показывают
передачу данных и артефактов. Пунктир показывает действия участников, условия
допуска, отказа и обратной связи.

```mermaid
flowchart TD
    Owner["Владелец ML-эксперимента"]
    Data[("DVC · размеченные CSV<br/>imu-window-v1")]
    Split[("DATA-01 · group-split-v2<br/>SHA-256 и группы")]
    Signals["OPS-02 · дрейф, отказы,<br/>проверенная обратная связь"]
    DataOwner["Владелец данных<br/>проверка новых сессий"]

    subgraph Dev["Development · ML-00–ML-07 и ML-09"]
        CLI["CLI · TOML, Git, seed и версии"]
        Load["Загрузчик · SHA-256,<br/>целостность окон и групп"]
        Train["Новый адаптер на фолд<br/>fit преобразований и модели по train"]
        Eval["Validation · метрики и OOF"]
        Bundle["Bundle с состоянием преобразований<br/>паритет, замеры, размер"]
        Track[("MLflow Tracking · run и артефакты")]
        Journal["EXPERIMENTS.md"]
        Fail["FAILED · причина и доступные результаты"]
        Freeze["Сравнение с базой<br/>заморозка кандидата и протокола"]
    end

    subgraph Admission["Отдельная приемка · ML-10 и релиз"]
        Holdout[("Закрепленный групповой holdout")]
        Gate{"Независимая оценка<br/>и критерии допуска"}
        Review["Решение владельца<br/>и подтвержденный откат"]
        Registry[("MLflow Registry · утвержденная версия")]
        Decline["Недопуск · отчет и действующая версия"]
    end

    Owner -.->|"конфигурация"| CLI
    Data -->|"размеченные CSV"| Load
    Split -->|"утвержденный split"| Load
    CLI -->|"digest и параметры"| Load
    Load -->|"train"| Train
    Load -->|"validation"| Eval
    Train -->|"обученное состояние"| Eval
    Train -->|"сериализованное состояние"| Bundle
    Eval -->|"оценка и прогнозы"| Track
    Bundle -->|"payload и профиль"| Track
    Track -->|"run ID и статус"| Journal
    Load -.->|"ошибка данных"| Fail
    Train -.->|"ошибка fit"| Fail
    Eval -.->|"ошибка оценки"| Fail
    Bundle -.->|"расхождение или сбой замера"| Fail
    Fail -->|"частичные результаты"| Track
    Track -->|"метрики development"| Freeze
    Freeze -->|"кандидат и протокол"| Gate
    Holdout -->|"независимые окна"| Gate
    Gate -.->|"критерии выполнены"| Review
    Gate -.->|"провал"| Decline
    Review -.->|"решение о регистрации"| Registry
    Signals -.->|"триггер проверки"| DataOwner
    DataOwner -.->|"после утверждения новая версия"| Data
```

[Протокол измерений и допуска](../../training/README.md) ·
[Граф зависимостей задач](../../../PROJECT_PLAN.md#граф-зависимостей-задач)
