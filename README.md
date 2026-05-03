# Olist Customer Analytics & ML

Проект по анализу e-commerce данных Olist: чистка данных, объединение таблиц, customer analytics и baseline ML-модель для предсказания повторной покупки.

## Что сделано

- обработка и чистка данных в Pandas;
- базовая векторизация в NumPy;
- merge orders, customers, products и order_items;
- корректный расчёт стоимости заказа;
- RFM-анализ клиентов;
- cohort/retention-анализ;
- анализ выручки по категориям и регионам;
- feature engineering по первой покупке клиента;
- baseline-модель для repeat purchase prediction;
- оценка качества через accuracy, precision, recall, F1, ROC-AUC;
- контроль data leakage.

## ML-задача

Модель предсказывает, сделает ли клиент повторную покупку после первого заказа.

В признаки беру только информацию, известную после первой покупки: стоимость заказа, доставку, количество товаров, категорию, регион клиента, месяц и день недели покупки.

Важно: не использую будущую информацию вроде общего числа заказов, полной выручки клиента или RFM по всей истории, чтобы не было data leakage.

## Структура

```text
notebooks/
  01_numpy_vectorization.ipynb
  02_pandas_cleaning.ipynb
  03_customer_analytics_ml.ipynb

data/
  README.md

outputs/
  графики и метрики
