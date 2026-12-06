# Azure presentation deployment

This deployment serves the built React workspace and its API at one HTTPS
origin. It is a single-instance demo with optional shared presenter login. The
current Azure demo is public, as requested: visitors can open it without credentials. It uses
the existing CPU SVM artifact for product prediction. With private `.issue.env`
configuration, a separate internal service uses Groq to classify the issue
within that product's catalog. Without it, the app labels itself as an SVM demo.
The frontend's 3D rendering still runs in the viewer's browser.

## Prepare locally

```sh
cd web
npm ci
npm test
npm run build
cd ..
python scripts/package_azure_demo.py --output /private/path/to/deployment
```

The archive includes the application, production frontend (including every
artwork resolution), one model artifact, and the two label catalogs. Raw
complaint datasets, the local workspace database, environment files, training
checkpoints, and presenter credentials are excluded. `manifest.json` records
the SHA-256 of each packaged file.

Once the VM's public DNS hostname is known, run the packager with
`--domain HOSTNAME` and an output directory without existing login files.
It creates a random presenter password and a separate `.env` with its hash.
Both files have owner-only permissions. Keep `presenter-credentials.txt`
locally; transfer only `.env` to the server, separately from the archive.
Add `--public` to configure a demo without visitor authentication. This writes
`CLARICASE_DEMO_PUBLIC=true` and does not generate a username or password.
The public demo shares its workspace and review queue among visitors; reviews
are recorded as `public demo visitor`, rather than an authenticated person.
For the LLM pipeline, also pass `--issue-env /private/path/.issue.env` to the
packager. It copies that file separately and shares the internal service token
with the app. Transfer `.issue.env` into `deploy/azure/` beside `.env`;
`start.sh` then enables `compose.llm.yml`. The provider key is passed only to
the internal issue service, with no publicly exposed issue-service port.

## Server setup

Use an Ubuntu 24.04 x64 CPU VM with at least 2 GiB RAM (4 GiB or more leaves
more headroom). Configure a public DNS name, allow ports 80 and 443, and
restrict SSH to the presenter's IP. Do not publish ports 8000, 8100, 8501, or
5173. The public DNS name must resolve to the VM before Caddy can obtain TLS.

Extract `claricase-demo.tar.gz`, put the private environment file at
`claricase-demo/deploy/azure/.env`, then run:

```sh
cd claricase-demo
sudo bash deploy/azure/bootstrap.sh
sudo bash deploy/azure/start.sh
```

The app runs as a non-root container user. Only Caddy is exposed publicly.
The app trusts proxy headers because it is reachable only on the private
Docker network. Keep this arrangement when changing the compose file.
Readiness waits for the local model, label catalogs, and persistent storage.
`/healthz` exposes only readiness. The workspace and API require a login unless
`CLARICASE_DEMO_PUBLIC=true`. HTTPS, request limits, origin checks, and the
private issue service's authentication remain enabled in either mode.

## Verify before the presentation

- Open the HTTPS URL without credentials and confirm the public demo loads directly.
- Check `/api/health` and confirm which prediction pipeline is in use.
- Submit a synthetic complaint; check its result, tracking page, review queue,
  and analytics. Confirm all 11 teams and their artwork load in the atlas.
- Restart the app container and confirm the synthetic record is still present.
- Check the browser console and `docker compose` logs for startup/API errors.

Use the following compose prefix from the project root:

```sh
sudo docker compose --env-file deploy/azure/.env -f deploy/azure/compose.yml ps
sudo docker compose --env-file deploy/azure/.env -f deploy/azure/compose.yml logs --tail 100
```

When using the LLM service, add `-f deploy/azure/compose.llm.yml` before
`ps` or `logs` to include that service in the command.

With `CLARICASE_STORAGE=supabase`, complaint records live in the configured
Supabase project. Supply its URL and backend secret key privately in the app
environment, and apply `src/app/migrations/20261205_workspace_reliability.sql`
before startup. Missing schema or unavailable storage stops readiness rather
than silently falling back to SQLite.

For SQLite demos, records and batch checkpoints live in the `complaints` named volume;
TLS data lives in Caddy's volumes. Rebuilds and restarts preserve those volumes.
Do not run `docker compose down -v` or remove the resource group before
exporting any demonstration data you want to keep. Use only one app worker.

The VM consumes student credit while running. Deallocate it in Azure after
the presentation; disks and public IP resources may continue to incur charges.
Choose any automatic shutdown time around the actual presentation schedule.

## Current verification

Run `python scripts/verify_app.py`, `npm test` and `npm run build` before packaging.
The deployed demo has been checked for HTTPS readiness, static assets, all eleven
team meshes and Supabase storage. Repeat the presentation checks above after a
new deployment. Two live Groq calls returned catalog-valid issues with matching
evidence excerpts for synthetic credit-card and mortgage complaints. These are
integration checks, not an accuracy evaluation.
