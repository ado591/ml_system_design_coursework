# Sequence Diagram · Inference SVC-01

```mermaid
sequenceDiagram
    participant C as Симулятор / контроллер
    participant A as Uvicorn / FastAPI
    participant B as Локальный комплект
    participant P as Общий pipeline
    participant M as CatBoost в памяти
    A->>B: Startup · версия, fit run, SHA-256, схема и bundle
    alt Пакет совместим и разрешен в выбранном режиме
        B-->>A: Проверенные model/payload и policy.json
        A->>M: Загрузить проверенный CBM один раз
    else Пакет отсутствует, изменен или не допущен
        A->>A: /health 200, /ready 503
    end
    C->>A: POST /predict · imu-window-v1 · 128×10
    alt Тело не прошло HTTP-проверку
        A-->>C: 408 / 413 / 415 и X-Request-ID
    else Схема окна не прошла проверку
        A-->>C: 422 invalid_input и X-Request-ID
    else Модель не готова или слот занят
        A-->>C: 503 not_ready / overloaded
    else Допустимый запрос
        A->>P: Окно и признак совместимости источника
        alt Источник заведомо несовместим
            P-->>A: abstained(out_of_domain)
        else Источник совместим
            P->>M: Канонизация · imu-extended-v1 · вероятности
            M-->>P: Вектор оценок в порядке словаря
            P-->>A: predicted или abstained по политике ML-10
        end
        alt Работа завершилась в срок
            A-->>C: 200 · исход и версия · X-Request-ID
        else Сбой вычисления или дедлайн
            A-->>C: 500 model_error / 504 inference_timeout
        end
    end
    C->>C: Проверить версию и свежесть, применить внешний fallback при отказе
```
