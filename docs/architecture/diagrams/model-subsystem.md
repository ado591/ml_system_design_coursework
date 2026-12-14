# Модельная подсистема ARC-03

```mermaid
flowchart TB
    Data["DATA-01 / DVC<br/>CSV, group-split-v2, SHA-256"]
    Source["Симулятор или контроллер"]
    HTTP["Сервис SVC-01<br/>семантика ответа и готовность"]
    Registry["MLflow Registry<br/>закрепленная версия, ML-10"]
    Owner["Владельцы модели и эксплуатации"]
    Feedback["OPS-02<br/>метки и агрегаты вне запроса"]
    Tracking["MLflow Tracking<br/>run, метрики, provenance, bundle"]

    subgraph Model["Модельная подсистема"]
        subgraph Offline["Development и допуск"]
            Split["ML-00 · проверка снимка и групп"]
            Fit["Classifier.fit<br/>preprocessing и estimator на train"]
            Eval["Оценка на development<br/>OOF или fixed-validation"]
            Gate["ML-10 · freeze и независимый holdout"]
        end
        Common["Общее ядро transform_window<br/>imu-window-v1, 128 × 10"]
        subgraph Online["Путь инференса · целевой"]
            Load["Проверка доверенной версии, хешей и среды<br/>load_bundle при старте"]
            Score["Classifier.predict_proba<br/>выравнивание по словарю"]
            Policy["Политика выдачи<br/>OOD, допуск класса, уверенность"]
            Fail["invalid_input или техническая ошибка"]
        end
    end

    Data -->|"окна и метки, dev"| Split
    Split -->|"индексированные окна"| Common
    Common -->|"канонические train-окна"| Fit
    Split -->|"метки train"| Fit
    Fit ==>|"classifier-bundle-v1"| Eval
    Common -->|"validation окна для оценки"| Eval
    Eval -->|"отчет и OOF"| Tracking
    Fit ==>|"bundle и fitted state"| Tracking
    Eval -->|"сопоставимые результаты"| Gate
    Data -->|"holdout после freeze"| Gate
    Gate ==>|"допущенный bundle, политика, lineage"| Registry
    Registry ==>|"закрепленная поставка из релиза"| Load
    Owner -.->|"утверждение кандидата и переключения"| Gate
    Source -->|"индексированное окно"| HTTP
    HTTP -->|"Samples"| Common
    Common -->|"валидное окно запроса"| Score
    Common -->|"схема или форма нарушена"| Fail
    Load ==>|"проверенный адаптер"| Score
    Load ==>|"проверенная конфигурация политики"| Policy
    Load -.->|"готовность или отказ старта"| HTTP
    Score -->|"p по классам"| Policy
    Score -->|"сбой вычисления или контракта"| Fail
    Policy -->|"predicted или abstained"| HTTP
    Fail -->|"статус и причина"| HTTP
    HTTP -->|"класс или отказ, версии"| Source
    HTTP -.->|"события и версии"| Feedback
    Feedback -.->|"выводы о дрейфе и качестве"| Owner
```

Сплошные стрелки — данные и результаты, толстые — модельные и релизные
артефакты, пунктирные — управление и обратная связь. Общее ядро обозначает
один код, выполняемый внутри соответствующего процесса. Критический путь запроса
проходит через `transform_window`, адаптер и политику. Совместимость источника
можно проверять до вычисления вероятностей при наличии необходимых метаданных.
Ошибка загрузки блокирует готовность до обработки запросов. Ошибка допуска
останавливает переход к Registry. [Границы ARC-02](c4-component.md)

```mermaid
flowchart LR
    W["Каноническое окно<br/>imu-window-v1"]
    subgraph Adapter["Один Classifier · состав выбирается по экспериментам"]
        direction TB
        Tab["Статистики и физические признаки<br/>табличная модель"]
        CNN["Тензор канал × время<br/>1D CNN"]
        Mix["Ансамбль<br/>взвешенные вероятности"]
        Gate["Каскад<br/>порог маршрутизации"]
        Deep["CNN для эскалаций"]
    end
    Proba["predict_proba<br/>общий словарь"]
    W --> Tab
    W --> CNN
    Tab -->|"монолит A"| Proba
    CNN -->|"монолит B"| Proba
    Tab -->|"вероятности"| Mix
    CNN -->|"вероятности"| Mix
    Mix -->|"композиция C"| Proba
    Tab -->|"вероятности и ссылка на окно"| Gate
    Gate -->|"уверенный ответ D"| Proba
    Gate -->|"эскалация окна D"| Deep
    Deep -->|"ответ второй ветви D"| Proba
```

A–D — альтернативные пути исполнения. Вторая ветвь каскада использует то же
каноническое окно. Общий интерфейс проверяет вероятности, политика отдельно
решает, можно ли выдать результат. При сбое участвующей ветви применяется
технический исход. [Интерфейсы и альтернативы](../model-subsystem.md)
