CREATE TABLE runs (
    id uuid PRIMARY KEY,
    request text NOT NULL,
    model text NOT NULL,
    prompt_version text NOT NULL,
    status text NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'needs_clarification', 'failed')),
    lease_token uuid,
    lease_until timestamptz,
    outcome jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX runs_claim_order ON runs (created_at, id)
    WHERE status IN ('queued', 'running');

CREATE TABLE run_events (
    run_id uuid NOT NULL REFERENCES runs(id),
    seq integer NOT NULL CHECK (seq > 0),
    kind text NOT NULL CHECK (kind IN ('model', 'tool', 'finished')),
    payload jsonb NOT NULL,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE draft_versions (
    run_id uuid NOT NULL REFERENCES runs(id),
    version integer NOT NULL CHECK (version > 0),
    schema_version integer NOT NULL,
    result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, version)
);

CREATE TABLE approvals (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL,
    draft_version integer NOT NULL,
    reviewer text NOT NULL,
    decision text NOT NULL CHECK (decision IN ('approved', 'rejected')),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (run_id, draft_version) REFERENCES draft_versions(run_id, version)
);
