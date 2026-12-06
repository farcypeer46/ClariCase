# Application reliability changes

These changes address the frontend/backend audit of main at `2e85c1c`. The application now includes a React studio, shared intake and review services, Supabase persistence, and a single-instance Azure demo. See [the studio guide](studio.md) and [Azure deployment guide](../deploy/azure/README.md) for the current setup. The audit table below records the original regression coverage; live integration status is described separately.

## Supported flow

Single and bulk intake both call `src.app.inference.predict`:

1. Validate input size and mask detected identifiers.
2. Use `CLARICASE_PRODUCT_URL/predict` for the team, or the local SVM in development.
3. If `CLARICASE_ISSUE_URL` is configured, call `/classify-issue` with the complaint and selected team.
4. Validate product membership, request correlation and evidence; preserve original issue IDs plus explicit canonical metadata.
5. Keep LLM issue decisions under review. A provider failure preserves the team and leaves the issue unresolved; it does not invent a replacement confidence or silently reuse an SVM issue.
6. Save original prediction/provenance separately from reviewer changes.

The UI displays the active pipeline. Local SVM mode is a working development option, not evidence that the LLM is connected. Explanation narration remains separate from classification. It is opt-in on the local SVM path and is not substituted for remote-model explanations.

## Audit disposition

| Audit findings | Change | Verification / limit |
|---|---|---|
| 1, 8: disconnected backend and incompatible contracts | Shared intake orchestration; issue API `/route` adapter; router `PRIMARY_PATH` | Mocked product→issue→UI/storage tests. Live provider activation needs configured credentials. |
| 2: contradictory reassignment | Require in-team issue in review UI; preserve original prediction and history; invalidate explanation; mark programmatic assignments without issue unresolved | SQLite round trips, wrong-product rejection and stale explanation tests |
| 3, 14: lost drafts and artificial delay | Preserve input/results, recover from inference/storage failures, remove forced delays, make explanations opt-in | Streamlit AppTest failure and success flows |
| 4, 9–13: bulk accounting, stale results, retries, parsing and exports | Every row has an outcome; content+mapping signature; private batch receipts; stable row IDs; exact/normalized duplicate headers rejected; size caps; spreadsheet-safe export | Upload/error/export regression tests |
| 10, 14: long/retried batches | Background worker, atomic per-row checkpoints, resume after restart, retry failed rows only, reuse unsaved predictions | Restart and partial-save tests. Production requires a private persistent job directory. |
| 5: privacy | One redaction implementation shared by app and API; mask provider-bound text and review notes; add explicit-name/contextual-address cases; remove public complaint text; correct UI wording | Provider payload tests. Regex masking is still not anonymization; names/details outside recognized patterns may remain. |
| 6: unparsed LLM rescue | Reject `parsed=False` responses before team rescue or issue override | Ensemble regression with rescue threshold set to zero |
| 7: router errors | Invalid success responses follow fallback; non-JSON rejections produce safe structured errors | HTTP regression tests |
| 15: implied external delivery | UI describes classification and proposed teams; explicitly says external delivery is not confirmed | No ticketing/inbox integration is claimed or added |
| 16: timezone | Business timezone defaults to America/New_York; date label names the timezone | Code and UI check |
| 17: access controls | Explicit local-admin opt-in; production named reviewers; sign-out, session expiry and login throttling; long private tracking receipts; no public complaint body; API token, rate and body limits | Local/API tests. Multi-instance perimeter rate limiting and TLS remain deployment responsibilities. |
| 18: storage fallback | Production fails when persistence/backend configuration is absent; local mode remains explicit | Configuration regression tests; live Supabase not available here |
| 19: history/concurrency/queue | Version-checked assignments and explanation writes; reviewer/history fields; independent paginated pending query and index | Old pending row and stale-review tests; Supabase migration required before deployment |
| 20: timeout/health | Forward primary/fallback timeouts; support `/route`; degraded health can acknowledge a healthy fallback; loopback router binding by default | Router suite; Docker deployment not claimed |
| 21: label/provenance differences | One display catalog, preserved original IDs, explicit canonical IDs, model/catalog/prompt metadata | Catalog/product checks; no new accuracy claim |
| 22: false certainty/truncation | Groq format validity no longer produces confidence 1.0; exact ID parsing; reject over-budget prompts instead of silently dropping complaint text | Deterministic regression tests; calibration still requires held-out evaluation |
| 23: verification gaps | One verification command, all serving API suites including issue API, regression tests, pinned test environment and CI workflow | Local command run; remote CI requires pushing the branch |

## Local start

```sh
uv pip install --python .venv/bin/python -r requirements-test.lock
.venv/bin/python scripts/run_local.py
```

The lock targets Python 3.12/Linux for CI; regenerate deliberately when updating dependencies. The local code was also tested on macOS/Python 3.12. The launcher binds to `127.0.0.1:8501`, explicitly enables development-only admin access, and stops its child service when interrupted. Do not expose that development configuration to a network.

To activate a real provider, configure the existing provider's values in local `.env` (gitignored), using `ISSUE_API_KEY`, `ISSUE_MODEL` and `ISSUE_BASE_URL`. The launcher reads that file without printing credentials, starts the real issue API on loopback, and sets the UI service URL. Alternatively point `CLARICASE_ISSUE_URL` at an already-running issue service. No mock provider is silently enabled.

Keep provider keys out of reports, notebooks, issue comments and Git. The Azure demo uses a privately configured issue service and Supabase credentials. Local installations need their own configuration; no credentials are included in this repository.

## Production configuration and migration

Before deployment:

- Apply the additive `src/app/schema.sql` migration to Supabase. New columns include version, review history, prediction metadata, reviewer and issue status. Existing complaint rows are retained.
- Set `CLARICASE_ENV=production`, `CLARICASE_PRODUCT_URL`, `CLARICASE_ISSUE_URL`, `CLARICASE_SERVICE_TOKEN` and `CLARICASE_JOB_DIR`. Configure Supabase and named reviewers in Streamlit secrets (`[admin.users]`, one username/password entry per reviewer). Keep secrets outside Git.
- Use a private persistent job directory, one application instance per directory, and restrict directory access/backups. Batch files contain masked complaint text and must still be treated as personal data. They are not automatically deleted; define retention/archive rules deliberately.
- Protect deployment with HTTPS and a trusted gateway. The built-in throttles are bounded single-process controls; multiple instances need a shared rate limiter/queue. Internal model APIs should stay on the private network. Public gateway access must not expose their ports directly.
- API callers send `Authorization: Bearer <CLARICASE_SERVICE_TOKEN>`. Health remains unauthenticated and does not reveal secrets. Set the same token on the UI and reachable router/issue services.
- If routing via the issue service, set router `PRIMARY_URL` to that service and `PRIMARY_PATH=/route`; its original `/predict` response remains nested for existing callers. Avoid a circular issue-product-router configuration.
- Configure `CLARICASE_TIMEZONE` when the business timezone differs. Analytics intentionally shows the newest 50,000 records; the pending queue is queried separately and is not capped by that analytics window.

New tracking IDs are private high-entropy bearer receipts. Public lookup exposes status/team/issue but not complaint text. Old short IDs are rejected in production; reviewers can still retrieve those records. Do not silently publish a new public lookup mechanism for legacy IDs.

The `confidence` storage column remains the original model score for compatibility; after review `confidence_scope=original_model`. UI analytics excludes that score from current human-assigned decisions. `prediction_metadata` and `review_history` preserve the original evidence; the corrected issue is not presented as a model probability.

## Verification

```sh
.venv/bin/python scripts/verify_app.py
```

This runs the app regression suite and shared/router/SVM/embed/ensemble/agentic/issue service suites in separate processes. It strips provider configuration from the test environment and does not train models or make paid provider calls. Tests use temporary databases and synthetic complaint text.

The verification suite passed 338 tests locally (190 app regressions and 148 shared/service tests). The studio also passed 56 frontend tests and its production build. The intake, bulk upload, review and analytics pages were also checked in the local browser.

Azure health, static assets, all 11 team meshes and Supabase persistence were checked separately during deployment. The regression suite does not establish model accuracy, perfect PII detection, real ticket delivery, or live database backup recovery. Those require their own evaluation and operational checks. The local complaint database was backed up before schema-related work.
