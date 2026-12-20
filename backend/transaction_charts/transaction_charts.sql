-- Serving table for transaction structure charts. One row per agreement.
-- chart_json is a chart that passed backend/services/transaction_chart_schema.py.
-- The backend reads this table when TRANSACTION_CHARTS_SOURCE=table and treats a
-- missing table as "no charts". Nothing in the application writes to it: the
-- rows are loaded from the accepted chart files of a run.
CREATE TABLE IF NOT EXISTS transaction_charts (
  agreement_uuid CHAR(36) NOT NULL,
  chart_json LONGTEXT NOT NULL,
  schema_version INT NOT NULL,
  brief_version VARCHAR(32) NULL,
  generated_at DATE NULL,
  PRIMARY KEY (agreement_uuid)
);
