-- Q1: Revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr) AS total_inr,
       AVG(r.amount_inr) AS average_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges AS r
INNER JOIN subscribers AS s USING (subscriber_id)
INNER JOIN plans AS p USING (plan_id)
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_inr DESC;

-- Q2: Subscribers who never successfully recharged
SELECT s.subscriber_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
  ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Successful recharge spend ranks within each city
WITH totals AS (
    SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r USING (subscriber_id)
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT city, subscriber_id, total_inr,
       RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS spend_rank,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank,
       ROW_NUMBER() OVER (
           PARTITION BY city ORDER BY total_inr DESC, subscriber_id
       ) AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4: Running total for subscriber TP00010
SELECT recharge_date, recharge_id, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
