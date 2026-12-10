ALTER TABLE policy_documents ADD COLUMN cancellation_actor text
    CHECK (cancellation_actor IN ('customer', 'operator'));

ALTER TABLE run_events DROP CONSTRAINT run_events_kind_check;
ALTER TABLE run_events ADD CONSTRAINT run_events_kind_check
    CHECK (kind IN ('model', 'tool', 'scope', 'finished'));
