CREATE TABLE IF NOT EXISTS pipeline_job_runs (
    logical_run_id CHAR(36) NOT NULL PRIMARY KEY,
    job_name VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL,
    current_stage VARCHAR(128) NULL,
    dagster_run_id VARCHAR(255) NULL,
    config_json LONGTEXT NULL,
    scope_size INT NOT NULL DEFAULT 0,
    started_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    finished_at DATETIME NULL,
    KEY idx_pipeline_job_runs_job_status_started (job_name, status, started_at),
    KEY idx_pipeline_job_runs_status_started (status, started_at)
);

CREATE TABLE IF NOT EXISTS pipeline_job_run_agreements (
    logical_run_id CHAR(36) NOT NULL,
    agreement_uuid CHAR(36) NOT NULL,
    scope_position INT NOT NULL,
    PRIMARY KEY (logical_run_id, agreement_uuid),
    KEY idx_pipeline_job_run_agreements_scope (logical_run_id, scope_position)
);
