-- Примеры SQL для витрины транзакций (PostgreSQL).
-- Таблица: analytics.fraud_scored_transactions
-- Поля: event_date, transaction_id, amount, is_fraud, risk_flag,
--       fraud_probability, reviewed_by_analyst, confirmed_fraud, decision.

-- 1. Доля подозрительных операций и объём потенциального риска по дням.
SELECT
    date_trunc('day', event_date)::date AS day,
    COUNT(*) AS transactions,
    SUM(risk_flag::int) AS flagged_transactions,
    AVG(risk_flag::int)::numeric(8,4) AS alert_rate,
    SUM(amount) FILTER (WHERE risk_flag = 1) AS flagged_amount
FROM analytics.fraud_scored_transactions
GROUP BY 1
ORDER BY 1;

-- 2. Precision и Recall после появления подтверждённых меток.
SELECT
    SUM((risk_flag = 1 AND confirmed_fraud = 1)::int)::float
        / NULLIF(SUM((risk_flag = 1)::int), 0) AS precision,
    SUM((risk_flag = 1 AND confirmed_fraud = 1)::int)::float
        / NULLIF(SUM((confirmed_fraud = 1)::int), 0) AS recall
FROM analytics.fraud_scored_transactions
WHERE confirmed_fraud IS NOT NULL;

-- 3. Сумма подтверждённого мошенничества по исходу ручной проверки.
SELECT
    decision,
    COUNT(*) AS reviewed_count,
    SUM(amount) AS reviewed_amount,
    SUM(amount) FILTER (WHERE confirmed_fraud = 1) AS confirmed_fraud_amount
FROM analytics.fraud_scored_transactions
WHERE reviewed_by_analyst = TRUE
GROUP BY 1
ORDER BY confirmed_fraud_amount DESC NULLS LAST;
