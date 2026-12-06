# Схема принятия решения

Сплошные стрелки ведут от данных к результату. Пунктир показывает переход
к резервному режиму. В учебной версии клиент симулятора воспроизводит внешний
контроллер и фиксирует решение для сценария. Политика и пороги будущего сервиса
фиксируются до итоговой holdout-оценки. [SAD 2.3](../sad.md#23-формализация-ml-задачи-ml-problem-formulation)

```mermaid
flowchart TD
    Window["Окно IMU и версия схемы"]
    subgraph Service["Сервис инференса"]
        Validate{"Валидно по imu-window-v1?"}
        Invalid["Ошибка invalid_input"]
        Ready{"Модель доступна и вычисление успешно?"}
        Error["Техническая ошибка"]
        Domain{"Обнаружен выход из домена?"}
        Out["Отказ out_of_domain"]
        Candidate["Выбор кандидата из оценок девяти классов"]
        Verified{"Класс допущен по независимой оценке?"}
        Unverified["Отказ unvalidated_class"]
        Confident{"Оценка проходит порог?"}
        Low["Отказ low_confidence"]
        Label["Класс, оценка и версии"]
        Validate -->|Да| Ready
        Validate -->|Нет| Invalid
        Ready -->|Да| Domain
        Ready -->|Нет| Error
        Domain -->|Да| Out
        Domain -->|Нет| Candidate
        Candidate --> Verified
        Verified -->|Нет| Unverified
        Verified -->|Да| Confident
        Confident -->|Нет| Low
        Confident -->|Да| Label
    end
    subgraph Controller["Внешний контроллер или политика в симуляторе"]
        Context["Контекст движения, допустимые профили и ограничения"]
        Fresh{"Ответ свежий и адаптация разрешена?"}
        Adapt["Разрешенный профиль движения"]
        Fallback["Заранее согласованный резервный режим"]
        Context --> Fresh
        Fresh -->|Да| Adapt
        Fresh -.->|Нет| Fallback
    end
    Window --> Validate
    Label --> Fresh
    Invalid -.-> Fallback
    Error -.-> Fallback
    Out -.-> Fallback
    Unverified -.-> Fallback
    Low -.-> Fallback
    Window -.->|Тайм-аут без ответа| Fallback
```
