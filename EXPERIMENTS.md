# Журнал экспериментов

Одна строка соответствует одному запуску или попытке запуска. Run ID указывает на MLflow.
Полные метрики по классам, конфигурации, логи и артефакты доступны по ссылке на run.
Время инференса сопровождается профилем оборудования, режимом и размером батча в run.
Версия данных включает версию разбиения. Для неудачного запуска фиксируются статус, причина
и доступные измерения. Отсутствующие измерения обозначаются прочерком.

| ID | Задача | Модель и изменение | Статус | MLflow Run ID | Git commit | Данные и split, seed | Accuracy | Macro F1 | Метрики по классам | Обучение, с | Инференс, мс | Размер, МиБ | Вывод |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| ml-00-synthetic-smoke | ML-00 | imu_surface.training._smoke_model:make_model | FINISHED | 440bc08b094d404c8fdde92c03452b55 | d17338ec3d3dee3681d404f6d443a799c3e4f4da | synthetic sha256:64d006db6d5a3ec647bc28d3e85c3e9f4cd4c3691745db2bc5e18adba5ca1e85, 3334ebd5bb5f32a27be40b923e782713c8ae89de8c3562bf04509691ce290265, seed 42 | 1.0 | 1.0 | summary.json → quality.per_class | 0.000233917 | p95 0.115375 | 0.000466347 | Сравнение: Synthetic pipeline validation only |
| ml-01-dummy-most-frequent | ML-01 | imu_surface.training.dummy:make_model | FINISHED | 9b61f14aa4aa4929941b47831f729db2 | efd39d164f16716adbe63348a81f4775414f0b2a | career-con-2019 sha256:939f6309495cabdb7af8d6b270eda474e479b7c81b6e51336b5e7eb59658f6ce, 2e03197b6b9fdb6d583f766a981cb7fd49b5e5ff71fae8d5c3b40c10526cbf80, seed 42 | 0.21343085106382978 | 0.04397260273972603 | summary.json → quality.per_class | 0.004753083 | p95 0.164375 | 0.00170517 | Сравнение: Primary CareerCon development baseline |
| ml-01-dummy-most-frequent | ML-01 | imu_surface.training.dummy:make_model | FINISHED | 9282a102769b41ed8efa6d0b4b9dfc7d | 2ee65086ddf16561e67373113c6e1bf1782becb8 | career-con-2019 sha256:939f6309495cabdb7af8d6b270eda474e479b7c81b6e51336b5e7eb59658f6ce, 2e03197b6b9fdb6d583f766a981cb7fd49b5e5ff71fae8d5c3b40c10526cbf80, seed 42 | 0.21343085106382978 | 0.04397260273972603 | summary.json → quality.per_class | 0.004445543 | p95 0.163292 | 0.00170517 | Сравнение: Primary CareerCon development baseline |
| ml-02-logistic-basic-stats | ML-02 | imu_surface.training.logistic:make_model | FINISHED | 8126fac1ed9d4064ab58bb69b8c1518d | f8dd3d12ec1cf9abcfce58b00bf11c51402b7bda | career-con-2019 sha256:939f6309495cabdb7af8d6b270eda474e479b7c81b6e51336b5e7eb59658f6ce, 2e03197b6b9fdb6d583f766a981cb7fd49b5e5ff71fae8d5c3b40c10526cbf80, seed 42 | 0.3341090425531915 | 0.28628789221056694 | summary.json → quality.per_class | 0.9639605809999999 | p95 0.273208 | 0.00780773 | Сравнение: ML-01 DummyClassifier most_frequent (9b61f14aa4aa4929941b47831f729db2) |
