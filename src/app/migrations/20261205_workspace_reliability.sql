-- Additive migration for the existing GitHub complaints schema.
-- Existing complaints and existing column values are preserved.
begin;
alter table public.complaints add column if not exists prediction_metadata jsonb;
alter table public.complaints add column if not exists review_history jsonb;
alter table public.complaints add column if not exists version integer not null default 0;
alter table public.complaints add column if not exists issue_status text;
alter table public.complaints add column if not exists reviewed_by text;
alter table public.complaints add column if not exists confidence_scope text;
create index if not exists complaints_pending
  on public.complaints(status, confidence, submitted_at, tracking_id);
notify pgrst, 'reload schema';
commit;
