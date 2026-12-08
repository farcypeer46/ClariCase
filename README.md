# ClariCase

ClariCase is a routing tool for a bank's complaint-handling staff. Complaints
arrive as free text, written however the customer chose to write them. Staff
paste one in or upload a batch, and ClariCase decides which of eleven teams
owns each complaint, names the likely issue, and issues a tracking ID. When it
is not confident, it does not guess: the complaint waits in a review queue for
a person to assign.

On held-out complaints it routes **61.5% with no human intervention at 94.8% precision**,
in 26.5 ms, with no team falling below an 85% precision floor.

**Live app:** https://claricase-sriramm-demo.northcentralus.cloudapp.azure.com
(React workspace and FastAPI on an Azure VM; see
[deploy/azure/README.md](deploy/azure/README.md)). The earlier Streamlit
interface is still at https://claricase-enmuypbz78oqjgiec98bhw.streamlit.app/.

**Repository:** https://github.com/farcypeer46/ClariCase
## **Demo**

![A routed complaint: suggested team, issue, confidence and tracking ID](docs/img/result.png)

*A complaint after routing: the suggested team, the issue within it, the
confidence behind the decision, and its tracking ID.*

---

## Contents

**Using it** · [Quick start](#quick-start) · [Configuration](#configuration) · [Connecting Supabase](#connecting-supabase) · [Deploying](#deploying) · [HTTP API](#http-api) · [Troubleshooting](#troubleshooting)

**Understanding it** · [The problem](#the-problem) · [What we claim](#what-we-claim) · [What it does](#what-it-does) · [How a complaint moves through the system](#how-a-complaint-moves-through-the-system)

**The models** · [The running model](#the-running-model) · [Everything else we built](#everything-else-we-built) · [The data](#the-data) · [What it does not do](#what-it-does-not-do)

**Working on it** · [Repository layout](#repository-layout) · [Working with the models](#working-with-the-models) · [Platform services](#platform-services) · [Tests](#tests) · [Team](#team)

---

## Quick start

```bash
git clone https://github.com/farcypeer46/ClariCase.git
cd ClariCase
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1` instead.

**React workspace** (the version deployed on Azure). Needs Node.js:

```bash
cd web && npm ci && cd ..
python scripts/run_studio.py
```

It opens at http://127.0.0.1:5173, with the FastAPI bridge on port 8100.
Details: [docs/studio.md](docs/studio.md).

**Streamlit interface:**

```bash
streamlit run streamlit_app.py
```

It opens at http://localhost:8501. Both interfaces run out of the box: with no
Supabase credentials it stores complaints in `data/app/complaints.db`, and
with no LLM key it falls back to template explanations. The trained model
ships in the repository at `docs/metrics/improved_model_1/model.joblib`.

To route one complaint without the UI:

```bash
python -m src.improved_model_1.predict "They reported a late payment I never made."
```

`scikit-learn` is pinned to the version the deployed model was saved with. Do
not upgrade it without retraining.

---

## The problem

About a million US financial complaints carry a written narrative each year.
Every one of them is read twice: once by whoever decides which team owns it,
and again by that team to work out the resolution. The first read produces no
answer for the customer. It only moves paper.

Existing triage products report accuracy. Accuracy does not say how many
complaints the system was willing to decide at all, which is the number that
determines how much work actually leaves the queue. ClariCase reports the
other one.

## What we claim

On 100k held-out complaints, later in time than every complaint the model
was trained on:

| | |
|---|---:|
| Routed with no human | **61.5%** |
| Precision on what it routes | **94.8%** |
| Teams below the 85% precision floor | **0 of 11** |
| Median time to route | **26.5 ms** |

The calibration and the routing threshold were fitted on 153,502 validation
complaints and frozen before the test set was touched. Neither was refitted
afterwards.

The target was 95% precision. The test result is 94.78%. The confidence
interval covers 95%; the point estimate does not, and we record it as missed.

## What it does

Two interfaces share the same model and storage: the React workspace
(`web/`, served by FastAPI, deployed on Azure) and the Streamlit app. Both are
for the bank's staff.

**Submit a complaint.** Staff paste in the complaint text and click Submit.
The app shows whether the complaint was **Routed** or is **Under review**, the
owning team (the top two or three with percentages when the model is less
sure), the three most likely issues, the phrases in the complaint that drove
the decision, and a tracking ID such as `CC-72LSLC`.

**Track a complaint.** Entering the tracking ID returns the status, the team,
the most likely issue, and the original text.

**Bulk upload.** Staff can upload up to 2,000 complaints in one file and
download a CSV of tracking IDs.

**Review queue** (`/review`). Complaints the model declined, or flagged for
abusive language, sit here. A reviewer confirms the team and issue; the
model's original choice is kept alongside theirs.

**Analytics** (`/admin`). Volume, routing rate, per-team distribution and
confidence spread over everything the running system has processed.

In the Streamlit app both admin pages sit behind a sign-in: a shared password
(`CLARICASE_ADMIN_PASSWORD` or `[admin] password` in secrets) or named
reviewer accounts under `[admin.users]`. The React workspace has the same
tools in its Workspace panel.

## How a complaint moves through the system

1. **PII masking.** CFPB narratives arrive already redacted; what a customer
   types does not. Card numbers, SSNs, phone numbers, emails, addresses and
   dates are masked before anything is stored, following the CFPB's own
   `XXXX` convention so the masked text still looks to the model like the
   text it was trained on.
2. **Classification.** A hierarchical TF-IDF model picks the team, then the
   issue within that team. When the issue service is configured, a Groq LLM
   picks the issue from that team's catalogue instead; if it cannot decide,
   the complaint goes to review rather than taking a default issue.
3. **Safety flags.** Threats, harassment and profanity are caught by
   deterministic word and pattern checks with no network call. A flagged
   complaint is still classified and stored, but it goes to review instead of
   routing automatically. No complaint is rejected for its language, and no
   LLM judges whether a customer's claim is true.
4. **Routing decision.** Confidence at or above 0.818 routes automatically.
   Below it, the complaint goes to a person. The threshold is the only thing
   standing between the two outcomes, and it was set once, on validation data.
5. **Explanation.** The phrases that carried the decision are highlighted in
   the complaint text. An LLM writes the sentence; a template takes over when
   the provider is unavailable.
6. **Storage.** Supabase in production, local SQLite otherwise. Every decision
   is logged with its confidence, its threshold and its reason.

## The running model

**Improved Model 1** — hierarchical TF-IDF (word and character n-grams) into a
LinearSVC, team first, then issue within the team. Isotonic calibration and a
single global routing threshold, both fitted on validation and frozen.

| Metric (test, 109,834 complaints) | Baseline 2 | **Improved Model 1** |
|---|---:|---:|
| Team accuracy | 0.800 | **0.844** |
| Team macro F1 | 0.647 | **0.726** |
| Auto-routed at the 95% precision threshold | 46.5% (at 94.4%) | **61.5%** (at 94.8%) |
| Teams below the 0.85 precision floor | T09 | **none** |
| Calibration error (ECE) | 0.026 | **0.026** |
| Issue macro F1, on the predicted team | — | 0.367 |

Write-ups: [docs/improved_model_1.md](docs/improved_model_1.md),
[docs/baseline_model_2.md](docs/baseline_model_2.md).

## Everything else we built

| Model | What it is | Result | Status |
|---|---|---|---|
| Baseline 1 | Product classifier, JPMorgan Chase complaints only | 26.4% north star | Superseded |
| Baseline 2 | TF-IDF + calibrated Naive Bayes, team only | 46.5% at 94.4% | Superseded |
| **Improved Model 1** | Hierarchical TF-IDF + LinearSVC | **61.5% at 94.8%** | **Served** |
| Improved Model 2 | Sentence embeddings + logistic regression | 44.1% at 94.8%, ECE 0.07 | Kept as an ensemble member |
| Improved Model 3 | FLAN-T5 with LoRA | 0.745 accuracy, 0.485 macro F1 on validation | Did not beat Improved Model 1; never taken to test |
| Ensemble (stack + gate) | Four models, a gate and a label-shift correction | 70.0% at 94.8% | Measured, not deployed — T04 falls below the precision floor |

The ensemble routes more and is not served. It buys 8.5 points of coverage at
the cost of a team that breaches the guardrail, and the guardrail is the part
of the claim we are unwilling to trade.

## The data

CFPB consumer complaints received 1 January 2024 – 31 December 2025:
**1,044,615 complaints, 73 product-specific issues, 11 teams, 3,801
companies**. Public record; narratives are published only with the
complainant's consent and arrive redacted. Archives are pinned by checksum.

Splits are temporal — every validation complaint is later than every training
complaint, and every test complaint later again — and grouped so no company's
near-duplicate filings straddle a boundary.

| Split | Rows |
|---|---:|
| Train (issue-capped) | 257,694 |
| Validation | 153,502 |
| Test | 109,834 |
| 2026 holdout | 29,798 |

568,050 complaints whose text was identical but whose labels conflicted were
excluded rather than resolved by majority vote. The supervision is
consumer-selected and contains errors; no complaint was manually relabelled.
Construction rules: [data/processed/README.md](data/processed/README.md).

## What it does not do

It decides who reads the complaint next. It does not resolve it, and it does
not decide an outcome for the consumer.

Small teams are served worst. T11, the smallest, is recovered 19.7% of the
time. Issue prediction is weaker than team prediction by a wide margin — 0.367
macro F1 against 0.726 — and that gap is the ceiling on anything downstream.

Performance decays on newer complaints. On the 2026 holdout the model loses
7.7 points of coverage and 5.5 of precision against the test set, measured at
the 90% precision setting — the only operating point we hold out numbers for.
Retraining is a scheduled cost, not a contingency.

The model sees the narrative text alone. No name, ZIP, income or age is a
feature. Writing style still carries those signals, so parity across groups is
unverified rather than solved.

## Repository layout

| Path | Contents |
|---|---|
| `web/` | React workspace (Vite, Three.js team atlas, Workspace panels) |
| `src/app/web_api.py`, `src/app/demo_api.py` | FastAPI bridge for the workspace; `demo_api` serves the built frontend on Azure |
| `deploy/azure/` | Single-VM deployment: Docker Compose, Caddy HTTPS, optional LLM issue service |
| `streamlit_app.py` | Streamlit entry point; registers the pages in `src/app/routes.py` |
| `complaints.py` | Streamlit complaint intake, bulk upload and tracking |
| `pages/` | `/admin` analytics, `/review` human review queue |
| `src/app/` | Shared inference, storage (Supabase or SQLite), PII masking, bulk jobs, security, highlighting |
| `src/safety/` | Language flags (lexicon checks) that send a complaint to review |
| `scripts/` | Local launchers (`run_studio.py`, `run_local.py`) and the Azure packager |
| `.github/workflows/` | CI: backend checks and the frontend test and build |
| `src/improved_model_1/` | **Running model:** hierarchical TF-IDF + LinearSVC |
| `src/improved_model_2/`, `src/improved_model_3/` | Embedding and FLAN-T5 models |
| `src/ensemble/` | Stack, gate and label-shift correction |
| `src/baseline_model_1/`, `src/baseline_model_2/` | Earlier models, kept for comparison |
| `src/agentic/`, `src/agentic_issue_classifier/` | LLM issue classification |
| `src/explain/` | Explanation generation and phrase highlighting |
| `src/utils/` | Splits, metrics, routing, labels, device, registry |
| `platform/` | Dockerised FastAPI services (phase 1 of the production rebuild) |
| `tests/` | `pytest -q` runs everything; `-m slow` adds the data-heavy ones |
| `docs/` | Model write-ups; artifacts and metrics under `docs/metrics/` |
| `reports/` | Weekly session reports and `model_comparison.csv` |
| `data/processed/` | Dataset construction and its documentation |
| `logs/` | Structured pipeline logs |

## Configuration

Nothing below is required to run the app locally. Each unset variable
degrades one feature rather than breaking the system.

**Streamlit app**

| Variable | Effect when unset |
|---|---|
| `CLARICASE_ADMIN_PASSWORD` | `/admin` and `/review` stay locked unless `[admin] password` or `[admin.users]` is set in secrets |
| `CLARICASE_STORAGE` | `supabase` when Supabase credentials exist, otherwise `sqlite` |
| `CLARICASE_ISSUE_URL`, `CLARICASE_SERVICE_TOKEN` | Issues come from the local SVM instead of the LLM issue service |
| `EXPLAIN_BACKEND`, `EXPLAIN_API_KEY`, `EXPLAIN_MODEL` | Explanations fall back to templates |
| `LOG_LEVEL` | Defaults to `INFO` |

Supabase credentials go in `.streamlit/secrets.toml`, not the environment.
See [Connecting Supabase](#connecting-supabase).

**LLM explanation and issue classification**

| Variable | Purpose |
|---|---|
| `AGENTIC_BACKEND`, `AGENTIC_BASE_URL`, `AGENTIC_MODEL`, `AGENTIC_API_KEY` | Provider for the agentic classifier |
| `AGENTIC_CONCURRENCY`, `AGENTIC_ISSUE_GAP` | Parallel calls; the confidence gap that triggers an LLM second opinion |
| `AIC_LLM_BACKEND`, `AIC_GROQ_BASE_URL`, `AIC_GROQ_MODEL`, `AIC_OPENAI_MODEL`, `AIC_HF_MODEL` | Backend selection for `src/agentic_issue_classifier` |

**Model training**

| Variable | Purpose |
|---|---|
| `IM2_ENCODER`, `IM2_BATCH_SIZE`, `IM2_MAX_SEQ_LENGTH` | Sentence-embedding model and batching for Improved Model 2 |
| `JEV_MODEL` | Zero-shot model for the retired Jev baseline |

**Platform services** — copy `platform/.env.example` to `platform/.env`.

| Variable | Default | Purpose |
|---|---|---|
| `ROUTER_PORT` | `8080` | Host port for the router |
| `PRIMARY_URL` | `http://svm-api:8000` | Model service the router calls first |
| `FALLBACK_URL` | empty | Tried once when the primary times out or returns 5xx |
| `MODEL_PATH` | `/app/docs/metrics/improved_model_1/model.joblib` | Model the svm-api loads |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | — | Database credentials |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | empty | Tracing collector; unused in phase 1 |
| `ISSUE_BACKEND`, `ISSUE_BASE_URL`, `ISSUE_API_KEY`, `ISSUE_MODEL` | Groq-compatible | Provider for `issue-api` |
| `ISSUE_PRODUCT_URL`, `ISSUE_TIMEOUT_S`, `ISSUE_CONCURRENCY` | — | Upstream team model, timeout, parallel calls |

## Connecting Supabase

1. Create a Supabase project and run [src/app/schema.sql](src/app/schema.sql)
   in its SQL Editor.
2. Copy the **Project URL** and the **secret** key (`sb_secret_…`, or
   `service_role` on older projects) from Project Settings → API Keys. The
   schema turns on row-level security with no access policies, so the
   publishable key cannot read or write complaints. Only the secret key, kept
   on the server, can.
3. Create `.streamlit/secrets.toml`. It is gitignored and must never be
   committed.

   ```toml
   [supabase]
   url = "https://your-project.supabase.co"
   key = "your-secret-key"
   ```

## Deploying

### Azure (current deployment)

The React workspace and its API run behind one HTTPS origin on a single Azure
VM: Docker Compose runs the app and Caddy, and an optional second Compose file
adds the Groq issue service. Build the frontend with `npm run build` in
`web/`, package with `scripts/package_azure_demo.py`, then follow
[deploy/azure/README.md](deploy/azure/README.md). Set `CLARICASE_STORAGE=supabase`
and the Supabase URL and secret key in the VM's private env file to keep
records in Supabase.

### Streamlit Community Cloud

1. Push the repository to GitHub, including
   `docs/metrics/improved_model_1/model.joblib`, which the app loads.
2. Create an app from this repository with main file `streamlit_app.py`.
3. Under **Advanced settings**, choose the newest Python version available.
4. Paste the `[supabase]` and `[admin]` blocks into the app's **Secrets**.
   Never put the secret key in a file in the repository.
5. After pulling new code, use **Reboot app** if a page fails with an import
   error; Cloud can keep old modules cached.

Free Supabase projects pause after about a week of inactivity and Streamlit
apps sleep when unused. Open both before a demo.

## Working with the models

```bash
# Route one complaint: team, top issues, auto or review
python -m src.improved_model_1.predict "complaint text here"

# Retrain. Build the splits once, then train. --no-char takes 30-40 minutes;
# the full run with character n-grams takes several hours.
python -m src.utils.build_splits
python -m src.improved_model_1.train --no-char
```

Training needs the full dataset. The input CSV
(`data/processed/complaints_product_issues_2024_2025.csv`, about 1.9 GB) is
not stored in Git. Outputs land in `docs/metrics/improved_model_1/`.
Step-by-step instructions: [docs/how_to_run.md](docs/how_to_run.md).

Baseline 2 trains with `python -m src.baseline_model_2.train` and writes to
`docs/metrics/baseline_model_2/`. Baseline 1 runs on
`data/raw/complaints.csv` through `src.data.ingest`, `src.data.prepare` and
`src.baseline_model_1.baseline`; see
[docs/baseline_model_1.md](docs/baseline_model_1.md).

## Platform services

`platform/` holds the first slice of the production rebuild: a FastAPI router
in front of containerised model services, with PostgreSQL behind it.

```bash
cd platform
cp .env.example .env
make up
curl -s http://localhost:8080/healthz
```

| Service | Role |
|---|---|
| `router` | Proxies `/predict` to the primary model service, with one fallback attempt |
| `svm-api` | Serves Improved Model 1 |
| `embed-api`, `ensemble-api`, `agentic-api` | Optional model services |
| `issue-api` | LLM issue identification across all 73 issues, behind the `issues` Compose profile |
| `postgres` | Schema loaded; unused in phase 1 |

Details in [platform/README.md](platform/README.md).

### HTTP API

**`GET /healthz`** — `{"status": "ok"}`, or 503 when the primary model service
is unreachable.

**`POST /predict`** (router, port 8080)

```bash
curl -s -X POST http://localhost:8080/predict \
     -H 'content-type: application/json' \
     -d '{"text":"The bank reported wrong information to the credit bureau."}'
```

Request: `text` (10 characters minimum), optional `request_id`.

```json
{
  "model_name": "improved_model_1",
  "model_version": "1.0.0",
  "team": "T01",
  "team_confidence": 0.91,
  "top_issues": [{"issue": "T01_I005", "prob": 0.62}],
  "auto_route": true,
  "request_id": "0d6c…",
  "latency_ms": 27
}
```

The response carries `X-ClariCase-Served-By: primary` or `fallback`. The
ensemble adds `team_probs`, `stack_team_probs` and a `scenario` of `auto`,
`assisted`, `contested` or `degraded`; phase 1 clients ignore them safely.

**`POST /classify-issue`** (issue-api) — takes a complaint and a team ID
(`T01`–`T11`) and returns the issue from that team's catalog.

```json
{
  "status": "classified",
  "issue_id": "T01_I005",
  "issue_label": "Incorrect information on your report",
  "evidence": ["reported wrong information to the credit bureau"],
  "reason": "…",
  "review_required": false,
  "catalog_version": "…",
  "latency_ms": 840
}
```

`status` is one of `classified`, `ambiguous`, `insufficient_context` or
`product_mismatch`. The service never falls back to a default issue: an
unresolved decision returns no `issue_id` and sets `review_required`.

**`GET /catalog`** (issue-api) — the 73 issues and their team mappings.
**`POST /predict`** (issue-api) — calls the team model, then the issue LLM, and
returns both. `review_required` is always true: the LLM is not calibrated for
autonomous routing.

## Tests

```bash
python -m pytest -q -m "not slow"   # fast tests
python -m pytest -q                 # everything, including data-heavy tests
cd platform && make test            # shared + router host tests
cd web && npm test                  # frontend unit tests
```

CI (`.github/workflows/app-verification.yml`) runs the backend checks and the
frontend test and build on every pull request.

The `svm-api` tests do not run on a host with Python 3.14 —
`scikit-learn==1.9.1` and `numpy<2` have no cp314 wheels. Run them in the
container:

```bash
docker compose run --rm svm-api bash -c "cd /app && pytest platform/services/svm-api/tests/ -v"
```

## Troubleshooting

**The app starts but every prediction fails.** `model.joblib` is missing from
`docs/metrics/improved_model_1/`. It is committed directly (66 MB, not LFS);
check it survived the clone.

**The dataset zips under `data/` are a few hundred bytes.** They are tracked
with Git LFS. Run `git lfs install && git lfs pull` to fetch the real files.

**`InconsistentVersionWarning` or an unpickling error on startup.**
`scikit-learn` was upgraded. Reinstall the pinned version from
`requirements.txt`; the saved model is not forward-compatible.

**The live app returns nothing, or Supabase errors.** Free Supabase projects
pause after about a week of inactivity and Streamlit apps sleep when unused.
Open both and wait for the project to resume.

**Explanations look generic.** No LLM key is set, so the template fallback is
writing them. Set `EXPLAIN_BACKEND`, `EXPLAIN_API_KEY` and `EXPLAIN_MODEL`
(environment, or top-level keys in Streamlit secrets).

**`/admin` or `/review` rejects every password.** No admin credentials are
configured. Set `CLARICASE_ADMIN_PASSWORD`, or `[admin] password` (or
`[admin.users]`) in `.streamlit/secrets.toml` or the Cloud app's Secrets.

**Training fails immediately.** The 1.9 GB input CSV is not in Git. Place
`complaints_product_issues_2024_2025.csv` in `data/processed/` first.

**`make up` cannot reach the model.** Check `PRIMARY_URL` in `platform/.env`
points at a service in the Compose file, and that `MODEL_PATH` resolves
inside the container.

## Licence and citation

Released under the [MIT Licence](LICENSE).

```bibtex
@misc{claricase2026,
  title  = {ClariCase: Precision-Constrained Routing for Consumer Complaints},
  author = {Bagul, Chaitanya and Srivastava, Sukriti and Farcy, Salman and S S, Sriramm},
  year   = {2026},
  note   = {DATA641/MSML641, University of Maryland},
  url    = {https://github.com/farcypeer46/ClariCase}
}
```

Complaint data is the public
[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).

## Team

| Name | Role |
|------|-----|
| Chaitanya Bagul | Developer, Engineering |
| Sukriti Srivastava | Developer, Product |
| Salman Farcy | Developer, Data and Evaluation |
| Sriramm S S | Developer, Users and Research |
