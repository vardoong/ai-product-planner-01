ALTER TABLE approvals DROP CONSTRAINT approvals_decision_check;
ALTER TABLE approvals RENAME COLUMN decision TO status;
ALTER TABLE approvals ALTER COLUMN reviewer DROP NOT NULL;
ALTER TABLE approvals ADD CONSTRAINT approvals_status_check
    CHECK (status IN ('pending_review', 'approved', 'rejected', 'expired'));

ALTER TABLE approvals
    ADD COLUMN adapter text,
    ADD COLUMN operation text,
    ADD COLUMN target text,
    ADD COLUMN payload jsonb,
    ADD COLUMN content_hash text,
    ADD COLUMN requested_by text,
    ADD COLUMN expires_at timestamptz,
    ADD COLUMN decided_at timestamptz,
    ADD CONSTRAINT approvals_review_snapshot_check CHECK (
        payload IS NULL OR (
            adapter IS NOT NULL AND operation IS NOT NULL AND target IS NOT NULL
            AND content_hash IS NOT NULL AND requested_by IS NOT NULL AND expires_at IS NOT NULL
        )
    );

CREATE INDEX approvals_run_version ON approvals (run_id, draft_version);

CREATE TABLE approval_executions (
    approval_id uuid PRIMARY KEY REFERENCES approvals(id),
    execution_key text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued', 'succeeded', 'cancelled', 'review_required')),
    reason text,
    result_id uuid,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    finished_at timestamptz
);

CREATE INDEX approval_executions_pending ON approval_executions (created_at)
    WHERE status = 'queued';

CREATE TABLE fake_deliveries (
    execution_key text PRIMARY KEY,
    id uuid NOT NULL UNIQUE,
    adapter text NOT NULL,
    operation text NOT NULL,
    target text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
