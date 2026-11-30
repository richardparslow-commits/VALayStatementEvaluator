# 🎖️ VA Lay Statement Evaluator

For real veteran information, use the restricted [controlled-pilot guide](PILOT.md).
The private host diagnostic tool `python scripts/pilot_status.py` reports fixed
service state/counts without raw logs or environment values; see the
[R08 privacy procedure](deploy/PILOT_PRIVACY_ACCEPTANCE.md).
The [R10 accuracy procedure](deploy/PILOT_ACCURACY_ACCEPTANCE.md) provides an
unreviewed synthetic corpus and offline evidence checks through
`python scripts/accuracy_benchmark.py`. Actual approved-model
runs and independently signed factual acceptance are still required.
The [R11 legal/evidence procedure](deploy/PILOT_LEGAL_ACCEPTANCE.md) supplies an
unreviewed candidate authority register and synthetic applicability questions.
`python scripts/legal_review.py` freezes an unapproved source-bound review packet;
an independent qualified reviewer must resolve the rules and sign the exact revision.
The [R12 operations procedure](deploy/PILOT_OPERATIONS_ACCEPTANCE.md) covers
actual-host monitoring, incident drills and exact-release sign-off.
`python scripts/operations_review.py --out operations-evidence/draft.json`
prepares a clean-source worksheet; actual observations and authenticated acceptance remain required.
The [R13 accessibility/comprehension procedure](deploy/PILOT_ACCESSIBILITY_ACCEPTANCE.md)
covers actual participant browsers, assistive tools, keyboard/focus behavior and
invented-case teach-back. `python scripts/accessibility_review.py --out accessibility-evidence/draft.json`
prepares an unapproved source-bound worksheet; actual participant testing and independent acceptance remain required.
The [R14 authenticated TXT export procedure](deploy/PILOT_EXPORT_ACCEPTANCE.md)
describes the optional owner-checked service and actual-host checks. It remains
disabled by default; repository tests and merging do not approve activation.
The [R15 queue design/acceptance procedure](deploy/PILOT_QUEUE_ACCEPTANCE.md)
keeps queued processing synthetic-only. Cached backends, direct workers and
queue serialization/results refuse controlled-pilot and unknown modes.
`python scripts/queue_review.py --out queue-evidence/draft.json` prepares an
unapproved exact-source worksheet. Real-information queues require a separate
implementation of shared consent, spending and durable case deletion, followed
by actual-host acceptance; no setting or worksheet enables them in this release.
The [R16 deletion design/acceptance procedure](deploy/PILOT_DELETION_ACCEPTANCE.md)
keeps durable case blobs synthetic-only, including cached/direct stores and cleanup.
Delete failures are visible; legacy S3 deletion refuses versioned/suspended or
unverified buckets. `python scripts/deletion_review.py --out deletion-evidence/draft.json`
prepares an unapproved exact-source worksheet. A separate owner-aware inventory,
deletion/tombstone and restore design plus actual acceptance are required before
durable real-information storage; session clearing does not certify complete erasure.
The [R09 budget procedure](deploy/PILOT_BUDGET_ACCEPTANCE.md) covers persistent
quotas, conservative reservations and the actual account spending-cutoff test.
The general deployment examples are synthetic-data scaffolding until separately reviewed.

A Streamlit application that performs **exhaustive medical-record review** to:

1. **Evaluate** an existing lay/witness statement (VA Form 21-10210 style) — extracting every
   factual claim, verifying each claim against the medical records, scoring the statement on an
   8-dimension rubric drawn from VA lay-evidence law, auditing it against the **topic
   checklist** (hazards and dangers, caregiver necessity, personal care, medication and
   financial management, household safety, errands and driving, before/after progression,
   observable behaviors, family impact, medication side effects), and then suggesting how to
   improve it: a prioritized improvement plan plus a proposed rewrite with record-grounded
   corrections; and
2. **Draft** a new, factually grounded statement from a witness's own observations — checking
   the observations against the topic checklist, asking follow-up questions for applicable
   topics not yet covered, and flagging anything that conflicts with or cannot be verified in
   the records.

> ⚠️ **Disclaimer.** This tool is an educational and drafting aid. It is **not** legal, medical,
> or claims advice. No output should be submitted to the VA without the witness personally
> verifying every fact. For accredited help see
> [www.va.gov/ogc/apps/accreditation](https://www.va.gov/ogc/apps/accreditation).

## Legal foundation baked into the tool

- Competent lay evidence: 38 C.F.R. § 3.159(a)(2); *Jandreau v. Nicholson*, 492 F.3d 1372 (Fed. Cir. 2007); *Barr v. Nicholson*, 21 Vet. App. 303 (2007)
- Benefit of the doubt: 38 U.S.C. § 5107(b); *Gilbert v. Derwinski*
- Combat presumption & duty to consider all lay evidence: 38 U.S.C. § 1154(a); *Buchanan v. Nicholson*, 451 F.3d 1331
- Absence from records ≠ negative evidence: *Buczynski v. Shinseki*; *Horn v. Shinseki*; *Buchanan v. Nicholson*
- Nexus lay competence limits: *Layno v. Brown*; *Kahana v. Shinseki*; *Davidson v. Shinseki*

Key design rule: a claim absent from the records is reported as **NOT FOUND**, never as
contradicted; only an explicit record conflict is **CONTRADICTED**.

## Architecture

```
run_app.py                Streamlit launcher
app/
  main.py                 Thin router: logging, tabs, error boundary
  views/                  Streamlit view layer: shared.py, sidebar.py,
                          evaluate_view.py, draft_view.py, about_view.py
  config.py               Settings (.env), knowledge-file loader
  fetch_client.py         Fetch Sandbox GET client -> normalized record documents
  va_gov_client.py        VA.gov auth/fetch/merge client (real HTTPS or in-memory mock)
  telemetry.py            Agiloop Inspect telemetry helper (feature-id-neutral)
  llm.py                  OpenAI-compatible client (retry, JSON parsing, circuit breaker & concurrency limiter)
  circuit_breaker.py      Stdlib circuit breaker (fail-fast after N failures) + in-memory concurrency limiter & bounded queue
  shutdown.py             Graceful SIGTERM/SIGINT shutdown: inflight drain, /ready 503, per-call timeout
  documents.py            TXT/MD/DOCX/PDF extraction, page-aware chunking
  medical_review.py       Exhaustive chunked record review -> fact digest
  evaluate.py             Claim extraction -> verification -> rubric scoring -> topic coverage
                          audit -> improvement suggestions & proposed rewrite -> report
  draft.py                Grounding + topic coverage -> draft -> self-review pipeline
  condition_selector.py   Claimed-condition selector: body-system radio buttons + searchable
                          condition dropdown -> auto pre-selects relevant topics from the
                          12-topic checklist; A&A/SMC-L toggle forces topics B, C, E, J
  condition_topics.json   Body-system -> condition -> topic-checklist mapping (34 conditions)
  agiloop_telemetry.py    Agiloop Inspect telemetry client (impression/interaction/error/goal)
  job_queue.py            Distributed job queue (Redis / Upstash REST / in-process) for Pattern C
  job_payload.py          Job + result JSON serialization (documents, digest, usage)
  worker.py               Worker process: python -m app.worker executes queued runs
  blob_store.py           Job documents too large to queue: filesystem / S3 backend
  views/job_runner.py     Web-pod half of Pattern C: submit, poll, resume, hydrate
  knowledge/              legal_framework.md, evaluation_rubric.md, drafting_guide.md,
                          topic_checklist.md
scripts/
  extract_pdfs.py         Explicit synthetic/reviewed-public PDF extraction outside Git
  smoke_test.py           End-to-end pipeline test against the live LLM endpoint
  scale_sim.py            Offline 2,000-page pipeline simulation (no API calls)
  batch_draft.py          Batched, resumable drafting over a local record folder
                          too large for one run (see *Batched drafting over a
                          full C-file* below)
  watch_statement_review.py  Detached poller for a batch_draft run: when the final
                          statement lands it runs the mechanical review checks
                          (certification, jargon, observation coverage) against it
  sonar_probe.py          Live probe: are Perplexity's Sonar models accepted on the
                          Agent API yet? Exit 0 = the one-line .env model switch is
                          possible now; 1 = not yet; 2 = inconclusive (see TROUBLESHOOTING.md)
  sonar_watch.py          Detached hourly re-check of that probe (both routes): the
                          hour the Sonar models pass it rewrites .env — backed up,
                          and never under a live batch run — and notifies (see
                          TROUBLESHOOTING.md → Sonar models)
  split_records.py        Split an oversized record file into uploadable chunks
                          (see TROUBLESHOOTING.md → *Split Large Record Sets*)
  ocr_records.py          Add a text layer to a scanned record PDF so the app can
                          read its pages (see *Scanned pages and OCR* below)
  ocr_and_extract.py      OCR a whole record bundle and extract it with the app's
                          own reader, emitting the queue's document JSON — the
                          sandbox image's entrypoint (see DEPLOYMENT.md §6)
  vercel_sandbox_runner.py
                          Read one staged file on a Vercel Sandbox and print the
                          report JSON — the VA_LSE_EXTRACTOR_RUNNER command for
                          VA_LSE_EXTRACTOR=sandbox (see *Scanned pages and OCR*)
  archil_sandbox_runner.py
                          Read one staged file on an Archil Serverless microVM / CoW disk
                          and print the report JSON — alternative VA_LSE_EXTRACTOR_RUNNER
                          for VA_LSE_EXTRACTOR=sandbox (see DEPLOYMENT.md §6)
  archil_setup.py         Provision and check the Archil sandbox workspace: `plan`,
                          `upload-kb`, `mount` and `smoke` (see docs/ARCHIL.md)
  va_records_download.py  Walk VA.gov's records-download wizard locally (you sign
                          in); writes a provenance manifest beside the PDF
tests/                    Offline unit tests (no API key required)
examples/                 Fictional sample statement + sample medical records
Dockerfile                Two targets: `runtime` (the production container image,
                          non-root, hash-pinned deps) and `sandbox` (an agent/dev
                          workspace as root, with tests and scripts; see
                          DEPLOYMENT.md §6)
docker-compose.yml        Multi-instance: 3 Streamlit replicas + nginx (Pattern A);
                          `--profile pattern-c` adds Redis, a worker, and the shared
                          blob volume
nginx/                    Reverse proxy config with session affinity
deploy/k8s/               Kubernetes manifests (Deployment, Service, Ingress, HPA, Redis, Worker,
                          shared job-documents PVC)
DEPLOYMENT.md             Multi-instance deployment guide (Docker Compose, K8s, worker pool)
```

Long documents are processed in overlapping, page-labelled chunks so reviews are exhaustive
regardless of record length. See **Large record sets** below for how very large files scale.

Running this for many users at once? A large digest is CPU- and memory-heavy (a 2,000-page
bundle peaks near 1.8 GB), so the app can hand runs to a **worker pool** instead of executing
them inside the pod serving the browser session — runs then survive a pod restart or a closed
tab. See **`DEPLOYMENT.md` → Pattern C** and `VA_LSE_JOB_QUEUE`.

> 📐 **Design rationale & trade-offs.** The short map above covers *what*. For *why* —
> why Streamlit, why hierarchical fact merging over a single mega-call, why chunking at
> paragraph boundaries, why concurrency is capped at 2 and model split matters, and how the
> evaluate/draft data flows work — see **[`ARCHITECTURE.md`](ARCHITECTURE.md)** (ADRs, data-flow
> diagrams, scale-engine deep dive, and "constraints you must not break").

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --require-hashes -r requirements.lock   # exact, hash-verified versions
cp .env.example .env     # then put your API key in .env (never commit .env — see SECURITY.md)
```

> 🔒 **Secrets safety.** Never commit `.env` or any key to git — see
> [`SECURITY.md`](SECURITY.md) for storage, rotation, CI/CD (GitHub Secrets),
> production secret stores (AWS Secrets Manager / Azure Key Vault), and the
> pre-commit hook (`scripts/hooks/pre-commit`) that blocks accidental commits.

Install from **`requirements.lock`** for development, CI, and production so every environment
runs the identical tested dependency set. `requirements.txt` stays the human-edited input
(minimum versions); see **Dependency locking** below.

> 📦 `requirements-s3.txt` is a separate, optional install for the S3 blob-store backend
> (Pattern C only). It is deliberately not part of `requirements.lock`: the default
> filesystem blob store needs no extra dependency, and nothing else in the app uses boto3.

> 🌐 The **Perplexity SDK is in the core set**, not an optional file, and that is a
> deliberate exception to the pattern above. The Research tab and the framework-currency
> check need it, and Streamlit Community Cloud installs from `requirements.txt` with no
> shell — as an optional install the tab could render nothing but "install this package"
> there. It is the last line of `requirements.txt`; `requirements-perplexity.txt` remains
> as the standalone installer. The app still degrades cleanly if the package is absent.

> This app is tested against Perplexity's **Agent API** (the default endpoint) and
> works with **any OpenAI-compatible API** (OpenAI, Azure OpenAI via proxy, Vercel's
> AI Gateway, local Ollama with an OpenAI-compat shim). See
> [`COMPATIBILITY.md`](COMPATIBILITY.md) for supported endpoints and models and
> [`MIGRATION.md`](MIGRATION.md) for switching providers. At launch the sidebar
> warns if your configured models are not listed at `GET {base_url}/models`
> (non-blocking; network failures are ignored). On a Perplexity base URL the
> endpoint speaks the OpenAI **Responses** schema and `app/llm.py` selects that
> wire format automatically — no configuration beyond the base URL is needed.

### Dependency locking

`requirements.txt` lists direct dependencies with minimum versions; `requirements.lock` is the
`pip-compile`-generated lockfile pinning **every** direct and transitive package to an exact
version with SHA-256 hashes, so local dev, CI, and deploys resolve identically. Every install
path uses it (`pip install --require-hashes -r requirements.lock` in `.github/workflows/test.yml`
and `.agiloop/deploy.json`).

To upgrade dependencies:

```bash
pip install pip-tools                 # provides pip-compile
# 1. edit requirements.txt (add a package or raise a minimum version)
# 2. re-resolve the full graph and rewrite the lockfile
pip-compile --generate-hashes requirements.txt -o requirements.lock
# 3. review the diff, run the offline tests, then commit BOTH files together
python -m unittest discover -s tests -v
git add requirements.txt requirements.lock && git diff --cached
```

Use `pip-compile --upgrade` (optionally with `-P <package>`) for a deliberate bulk or
single-package bump; pip-compile pins hashes for every platform wheel, so the same lockfile
installs on macOS and Linux CI.

> The header line records the Python version `pip-compile` ran under, which depends on the
> contributor's machine (3.13 locally, while CI and Docker are 3.12). That is cosmetic: the
> lockfile carries **no environment markers**, so the same pins and hashes install on every
> supported interpreter — CI installs this lock under both 3.12 and 3.13. Don't "fix" the
> header, and don't hand-edit pins: a hand-written entry that no wheel hash matches fails the
> `--require-hashes` install on every path.

### Environment variables (`.env`)

| Variable | Meaning | Default |
|---|---|---|
| `OPENAI_API_KEY` | LLM API key. By default this is a **Perplexity** key, which also serves the Research tab's grounded lookups | (required) |
| `OPENAI_BASE_URL` | OpenAI-compatible base URL | `https://api.perplexity.ai/v1` — Perplexity's **Agent API** (OpenAI Responses schema at `{base_url}/responses`; routes to first-party models under one Perplexity key). Any OpenAI-compatible endpoint works, including Vercel's AI Gateway (`https://ai-gateway.vercel.sh/v1`, with gateway catalog ids) — see COMPATIBILITY.md → *Tested endpoints* |
| `LLM_MODEL_MAIN` | Low-volume heavy model (analysis/scoring/drafting) | `perplexity/kimi-k3` |
| `LLM_MODEL_FAST` | Cheap model for the bulk digest/merge passes | `perplexity/glm-5.3-flash` |
| `OPENAI_BASE_URL_FALLBACK` | **Optional** second endpoint used when the primary fails for a sustained period; unset = no failover | (empty) |
| `LLM_PROVIDER_URL` / `LLM_API_KEY` | Provider-neutral aliases for `OPENAI_BASE_URL` / `OPENAI_API_KEY` — for platforms provisioned with generic names. The canonical `OPENAI_*` value wins when both are set | (unset) |
| `OPENAI_API_KEY_FALLBACK` | Key for the fallback endpoint (usually a different provider) | primary key |
| `LLM_MODEL_MAIN_FALLBACK` / `LLM_MODEL_FAST_FALLBACK` | The fallback provider's model names for the two roles | primary models |
| `LLM_ENDPOINT_FALLBACK_TIMEOUT_SECONDS` | How long the primary must fail before failover engages (a grace period, not an HTTP timeout) | `300` |
| `VA_LSE_MAX_RECORD_PAGES` | Max total pages across uploaded record files; over the limit the app refuses the run and points hosted deployments at the local tier, while a local run (`VA_LSE_ALLOW_LOCAL_PATHS=1`) is told to raise this setting | `5000` |
| `VA_LSE_EXTRACTOR` | Where record text is read: `in-process` (this app's reader) or `sandbox` (the box, which can OCR a scan) | `in-process` |
| `VA_LSE_EXTRACTOR_RUNNER` | Command that runs `scripts/ocr_and_extract.py` in the box, with `{work}` for the staged directory; stdout must end with its report JSON. `python scripts/vercel_sandbox_runner.py {work}` drives a Vercel Sandbox (see *Scanned pages and OCR*) | (empty = in-process) |
| `VA_LSE_EXTRACTOR_TIMEOUT_SECONDS` | Ceiling for one file's box work (never past the run's own budget) | `900` |
| `VA_LSE_JOB_QUEUE` | Run Evaluate/Draft on worker pods instead of in-process (Pattern C) | `0` |
| `VA_LSE_REDIS_URL` | Redis backend for the job queue | (empty) |
| `VA_LSE_JOB_QUEUE_TTL_SECONDS` | How long a finished job's payload/result is kept | `86400` |
| `VA_LSE_JOB_QUEUE_LEASE_SECONDS` | Heartbeat window before a job is re-queued by another worker | `900` |
| `VA_LSE_JOB_QUEUE_INLINE_MAX_BYTES` | Job size above which documents are externalized to the blob store | `262144` |
| `VA_LSE_BLOB_STORE` | Where queued job documents live: `auto`/`filesystem`/`s3`/`none` | `auto` |
| `VA_LSE_BLOB_DIR` | Filesystem blob root — must be a volume shared with every worker | `blobs` |
| `VA_LSE_BLOB_S3_BUCKET` | S3-compatible bucket for job documents (needs `requirements-s3.txt`) | (empty) |
| `VA_LSE_WORKER_CONCURRENCY` | Jobs one worker process runs at once | `1` |
| `VA_LSE_WORKER_HEALTH_PORT` | Worker `/health` sidecar port | `8002` |
| `VA_LSE_TRACING` | Emit OpenTelemetry traces (needs `requirements-otel.txt`) | `0` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Collector/APM endpoint that receives spans (standard OTel var) | `localhost:4318` |
| `VA_LSE_TRACE_SAMPLE_RATIO` | Fraction of runs traced (`0`–`1`) | `1.0` |
| `VA_LSE_AUDIT_RETENTION_DAYS` | Local age-based retention for rotated audit files | `7` |
| `VA_LSE_AUDIT_ERROR_MESSAGES` | Record free-text `error_message` in audit entries | `1` |
| `VA_LSE_AUDIT_BACKUP_DESTINATION` | Off-pod audit backup: `filesystem`/`s3`/`gcs`/`azure` | (empty = off) |
| `VA_LSE_AUDIT_BACKUP_DIR` | Destination directory for `filesystem` (must be off the pod's volume) | (empty) |
| `VA_LSE_AUDIT_BACKUP_S3_BUCKET` | S3-compatible bucket for audit backups (needs `requirements-backup.txt`) | (empty) |
| `VA_LSE_AUDIT_BACKUP_INTERVAL_HOURS` | Pass interval, and the exposure window per pod death | `6` |
| `VA_LSE_AUDIT_BACKUP_CLOUD_RETENTION_DAYS` | Remote retention (prefer a bucket lifecycle rule) | `90` |
| `VA_LSE_RUN_LOG_MAX_BYTES` | Size at which `runs.jsonl` rotates | `10485760` |
| `VA_LSE_RUN_LOG_BACKUPS` | Rotated run logs kept | `5` |
| `VA_LSE_DISK_MIN_FREE_BYTES` | Log-volume floor reported by `/health → disk` | `268435456` |
| `VA_LSE_RECORDS_CONCURRENCY` | Parallel chunk-digest workers | `2` (Lite plan fits 1–2 concurrent agents) |
| `VA_LSE_LLM_ENDPOINT_SCHEMA` | Force the wire schema: `responses` or `chat`. Empty (default) asks the endpoint which routes it serves (one cached HEAD probe) and falls back to the host's documented shape | (empty) |
| `VA_LSE_LLM_RETRY_AFTER_MAX_SECONDS` | Longest single honored `Retry-After` wait from a 429 (header is obeyed exactly, plus 0.1–0.5 s jitter; `0` disables honoring and keeps the exponential ladder only) | `60` |
| `VA_LSE_LLM_STALL_WATCHDOG_MULTIPLIER` | Wall-clock stall watchdog: when one LLM call exceeds this multiple of the call timeout, its connection pool's sockets are force-closed so the frozen read fails and retries on a fresh pool (catches silent socket stalls no read timeout can see; `0` disables) | `2` |
| `VA_LSE_MAX_DIGEST_FACTS` | Default JSON prompt-view limit and maximum relevance-selected facts per prompt; does not cap stored evidence | `1500` |
| `VA_LSE_DIGEST_CHUNK_CHARS` | Characters per record chunk | `8000` |
| `VA_LSE_DOCX_MAX_INTERNAL_FILE_BYTES` | Max uncompressed bytes allowed for a single DOCX internal file | `52428800` |
| `VA_LSE_DOCX_MAX_TOTAL_UNCOMPRESSED_BYTES` | Max total uncompressed bytes allowed across all DOCX internal files | `209715200` |
| `VA_LSE_DOCX_MAX_INTERNAL_FILE_COUNT` | Max number of internal files allowed in a DOCX archive | `10000` |
| `FETCH_SANDBOX_API_KEY` | Optional Fetch Sandbox API key | empty |
| `FETCH_SANDBOX_BASE_URL` | Fetch Sandbox base URL (`fetchsandbox.com` or subdomain) | `https://fetchsandbox.com` |
| `FETCH_SANDBOX_RECORDS_PATH` | GET path for the records endpoint | `/medical_records/{patient_id}` |
| `FETCH_SANDBOX_MAX_RESPONSE_BYTES` | Max bytes accepted from a Fetch Sandbox HTTP response | `104857600` |
| `VA_LSE_ALLOW_LOCAL_PATHS` | Explicitly enable local folder/file imports (`1`) for trusted single-user use only; the server must also be bound to a loopback address (`--server.address 127.0.0.1`) or imports stay disabled with an explanatory warning; keep unset or `0` on hosted/shared deployments | `0` (disabled) |
| `VA_LSE_CREDITS_PER_1M_MAIN` | Approx credits per 1M tokens for the main model (enables the credit-burn gauge) | (unset — gauge shows tokens/calls only) |
| `VA_LSE_CREDITS_PER_1M_FAST` | Approx credits per 1M tokens for the fast model (enables the credit-burn gauge) | (unset — gauge shows tokens/calls only) |
| `VA_LSE_CREDIT_QUOTA` | Your plan's weekly allowance (in whatever unit the rates above use), to render %-of-quota burn | (unset — burn renders without a percentage) |
| `VA_GOV_API_BASE_URL` | HTTPS base URL for the VA.gov record-retrieval API. Leave unset to run VA.gov auth/fetch in mock mode. | empty (mock mode) |
| `FRONTEND_URL` | App origin for CORS allowlisting. Unused today (single-origin Streamlit app); documented for deploy-harness forward compatibility. | empty |
| `AGILOOP_INSPECT_API_KEY` | Server-side Agiloop Inspect telemetry API key. Leave unset (with `AGILOOP_PROJECT_ID`) to run telemetry in mock/no-op mode. | empty (mock mode) |
| `AGILOOP_INSPECT_URL` | Agiloop Inspect telemetry endpoint base URL | `https://inspect.api.agiloop.app` |
| `AGILOOP_PROJECT_ID` | Agiloop project id for telemetry event routing | empty (mock mode) |
| `VA_LSE_LOG_LEVEL` | Structured log level (`DEBUG`/`INFO`/`WARNING`…) | `INFO` |
| `VA_LSE_LOG_JSON` | `1` → JSON lines for ELK/CloudWatch/Datadog; `0` → plain text | `0` |
| `VA_LSE_LOG_DIR` | Directory for rotating `app.log` (also always logs to stdout) | empty (stdout only) |
| `VA_LSE_LOG_FILE` | Filename inside `VA_LSE_LOG_DIR` | `app.log` |
| `VA_LSE_LOG_MAX_BYTES` | Rotate size per log file (bytes) | `10485760` (10 MiB) |
| `VA_LSE_LOG_BACKUPS` | Rotated files kept | `5` |
| `VA_LSE_CB_FAILURE_THRESHOLD` | Consecutive LLM failures before circuit breaker opens (fail-fast while open) | `3` |
| `VA_LSE_CB_RECOVERY_SECONDS` | Cooldown while breaker is open before allowing a probe | `60` |
| `VA_LSE_MAX_CONCURRENT_LLM_CALLS` | Max simultaneous LLM calls (extra callers queue) | `20` |
| `VA_LSE_LLM_QUEUE_MAX_DEPTH` | Max queued callers waiting for a concurrency slot | `50` |
| `VA_LSE_LLM_QUEUE_TIMEOUT_SECONDS` | Seconds a queued caller waits before `QueueFullError` | `30` |
| `VA_LSE_HEALTH_PORT` | Sidecar health server port (`0` disables `GET /health` & `GET /ready`) | `8001` |
| `VA_LSE_BUILD_SHA` | Full lowercase 40-character commit SHA baked into the image using `git rev-parse HEAD` (Docker `--build-arg`); required to match controlled-pilot approval. Synthetic-mode About can display a shortened identity or auto-detect git when unset. | *(empty)* |
| `VA_LSE_HEALTH_HOST` | Interface the sidecar binds to. Set `127.0.0.1` where that port is published to the internet (a Vercel Sandbox, a forwarded dev port) — `/health`, `/ready` and `/metrics` carry no authentication | `0.0.0.0` |
| `VA_LSE_AUDIT_LOG_DIR` | Directory for the separate `audit.log` JSON stream (audit trail, distinct from `VA_LSE_LOG_DIR`) | `logs` (or `VA_LSE_LOG_DIR` when set) |
| `VA_LSE_AUDIT_LOG_FILE` | Filename inside `VA_LSE_AUDIT_LOG_DIR` | `audit.log` |
| `VA_LSE_AUDIT_LOG_MAX_BYTES` | Rotate size per audit log file (bytes) | `10485760` (10 MiB) |
| `VA_LSE_AUDIT_LOG_BACKUPS` | Rotated audit files kept | `10` |
| `VA_LSE_SHUTDOWN_GRACE_SECONDS` | Max seconds to wait for inflight runs on SIGTERM before orchestrator SIGKILL | `30` |
| `VA_LSE_LLM_CALL_TIMEOUT_SECONDS` | Per-LLM-call timeout (prevents hung calls from blocking graceful shutdown) | `300` (5 min) |
| `VA_LSE_PIPELINE_TIMEOUT_SECONDS` | Total wall-clock timeout for an entire Evaluate/Draft run (including digest + merge) | `1800` (30 min) |
| `VA_LSE_MEMORY_WARN_MB` | RSS memory warning threshold (MB); run aborted below 200 MB | `500` |

Leave the `VA_GOV_API_BASE_URL` group or the `AGILOOP_INSPECT_*` group fully unset to run
those integrations in mock mode. Partially configuring an integration (e.g. setting
`AGILOOP_INSPECT_API_KEY` without `AGILOOP_PROJECT_ID`) does not fail startup for this app —
telemetry simply logs that combination as mock and drops events, since telemetry must never
block the app.

> **Optional failover.** Set `OPENAI_BASE_URL_FALLBACK` (plus
> `OPENAI_API_KEY_FALLBACK` and the two `*_FALLBACK` model names if the backup is a
> different provider) and a sustained primary outage routes calls to the backup
> endpoint until the primary answers again. Runs served by the fallback are
> stamped in the audit record, the run log, and the on-screen run summary. Leave it
> unset and nothing changes: one endpoint, no extra probe. Runbook, including the
> outage drill: DEPLOYMENT.md → *LLM endpoint failover (optional)*.

All settings can also be overridden live in the app sidebar. Model availability depends on your
provider: the app checks `GET {base_url}/models` at startup and warns if `LLM_MODEL_MAIN` or
`LLM_MODEL_FAST` is not listed (see [`COMPATIBILITY.md`](COMPATIBILITY.md)).

> ⚠️ **Sidebar edits are applied unevenly.** The **API key** is read live on every run, but the
> **base URL** and **model names** only take effect after clicking **Apply settings** — pressing
> Enter in a field does not apply them. The sidebar warns while a change is still pending. This
> matters most on a hosted deployment (`*.streamlit.app`) where `.env` is not present: the app
> then starts on the default Perplexity Agent API base URL, so a key issued for a different
> endpoint gets sent to the wrong host and is rejected with a generic auth error.
>
> A sidebar banner also names a **retired provider configuration** before any run: a Vercel AI
> Gateway base URL, a Perplexity Router path, or a gateway-era model id (`moonshotai/kimi-k3`,
> `alibaba/qwen3.7-flash`, `openai/gpt-4.1-nano`). Both providers worked here once and were
> retired — the gateway's free tier rate-limits per model and the Router refuses completions
> without preview entitlement — so the banner states the measured failure and the fix instead
> of letting a doomed run rediscover it. The banner carries the **repair** as well: an
> **Apply Perplexity defaults** button sets the base URL and both model ids to this app's
> defaults in one click, keeps the configured key when it is shaped like a Perplexity key
> (`pplx-…`) and clears it otherwise so the right one gets pasted. The repair fixes the
> session configuration — an `.env` on disk is unchanged, so a container or pod restarted
> from the same file needs the file fixed too. See [`COMPATIBILITY.md`](COMPATIBILITY.md). The
> finding travels with the endpoint check, not just the banner: every run gate decision
> (`accepted`/`rejected` in `logs/runs.jsonl`) records `retired_endpoint` and
> `retired_provider` when the configuration names one, a run started despite the banner says
> so at the run button, and **Test connection**'s evidence line carries the same flag on a
> green verdict — a healthy probe on a retired provider is exactly the trap.
>
> Use **Test connection** (next to *Apply settings*) before a long run: it runs the same
> preflight a run does — the `GET {base_url}/models` listing *and* one real call per configured
> model, on the on-screen key/URL — and renders the verdict that check produces, so the button
> cannot call a configuration healthy that the run buttons would refuse. A few seconds instead
> of a failed multi-minute run — and the verdict is kept for a few minutes, so the next
> attempt on the same configuration (the first run after a check, or the run after that)
> reuses it instead of repeating the same two requests. The run log keeps the receipt:
> every attempt leaves one line in `logs/runs.jsonl` — `accepted` when it starts, `rejected`
> when the check refuses it — carrying `endpoint_check` as `fresh` or `reused` (with the age
> of a reused check), so the log shows whether the endpoint was probed just now or judged on
> earlier evidence.
> A block quotes the HTTP status and the provider's own words, and
> names what that means for this app: a `401`/`403` is the key and the endpoint belonging to
> different providers, a `404` is a wrong path in the base URL, and no response at all is the
> host or the network. With no key in the environment, enter the key **and** the matching base
> URL, then click *Apply settings*.

### Before a run starts: the endpoint preflight

Pressing **Draft the statement** or **Run exhaustive evaluation** first checks that the
configured endpoint can serve the configured models — a `GET {base_url}/models` listing, then
one **short chat call** per configured model — or no probes at all for a few minutes after
that configuration was checked (**Test connection**, or a recent run attempt), whose verdict
is reused. When a check is reused rather than run, the run says so where it starts — with
the age of the check behind it — so a skipped probe is never silent — and every attempt,
allowed or refused, leaves one line in `logs/runs.jsonl` recording `endpoint_check` as
`fresh` or `reused`, so the audit trail answers the same question after the fact. A run that cannot
possibly work therefore costs a second or two instead of the first minutes of a bundle,
which is the failure this was built for:
a rejected key or an unusable model id fails *every* chunk identically, and the run only says so
after the chunks have been paid for.

The chat call is there because a listing is not a promise. Perplexity's Router API was the
measured case when it was the default: it answered `/models` with its own ids and then refused
every completion with `403 The Router API is currently in limited preview` until the account was
granted access, so the listing alone called that endpoint healthy and the run failed once per
chunk. The shipped default is now the Agent API, but any private-preview endpoint can behave the
same way, which is why the real call stays. An answer confirms
the configuration — including one that comes back with no visible text because a reasoning model
spent the budget thinking, which is still a served call — a refusal stops the run with the
provider's own words, and anything ambiguous leaves the listing's verdict in place.

It stops the run when the evidence is unambiguous: the endpoint lists models and one of the
configured names is not among them, the endpoint rejects the key (`401`/`403`), or a real
chat call is refused (`401`/`403`, or a `404` that says the base URL serves no
completions path at all). Everything else is **reported but allowed** — a host that does not
answer, a `404` on `/models` (some providers serve completions without listing models), a `429`,
a provider-side `5xx`. Refusing to start a working run is worse than the failure this prevents, so
an inconclusive check never blocks.

The block appears above the run button with the reason and the fix, plus an expander to run
anyway: some OpenAI-compatible servers answer `/models` differently than they serve
completions, and a catalog can lag what a provider actually serves. A waiver applies to that
exact endpoint + key + model set; changing any of them asks you again. The decision is logged
(`phase=endpoint_preflight`) and the refusal is a `rejected` run-log event, so the failure
detail panel resolves it like any other.

**Configuration can also come from Streamlit secrets.** Each value above is resolved
**process environment → `.env` → `.streamlit/secrets.toml` → code default**, so a hosted
deployment — where `.env` is git-ignored and never ships — is configured entirely from the
dashboard's **Settings → Secrets** editor (`OPENAI_API_KEY` and `OPENAI_BASE_URL` must come
from the same provider account). The sidebar captions every field that came from secrets
(`🔐 From Streamlit secrets: …`), so a pre-filled value is never mistaken for one you typed.
See [`DEPLOYMENT.md` → Pattern D](DEPLOYMENT.md#14-pattern-d--streamlit-community-cloud) for
the hosted checklist and its limits (ephemeral logs, one shared key).

### Telemetry (Agiloop Inspect)

The app ships with usage telemetry (impressions, interactions, errors, goals) for the
claimed-condition selector, sent via `app/agiloop_telemetry.py`. Because Streamlit runs
entirely server-side, this module sending events directly to Inspect *is* the same-origin
proxy pattern — the rendered page never holds or transmits the API key. Telemetry is fully
optional: leave `AGILOOP_INSPECT_API_KEY` and `AGILOOP_PROJECT_ID` unset to run in mock mode
(events are logged at debug level and dropped; the app works identically either way).

### Estimating API usage & credit burn

Every run shows a live usage line in the progress caption and, after completion, an expandable
"Estimated API usage" table in the results with **calls, input, and output tokens per phase**
(record digest/merge/summary, claims, verification, rubric, topic audit, revision — or grounding/
draft/review on the Draft tab). Token counts are estimates based on prompt length and model
output, using the provider's reported usage when the endpoint supplies it.

Model answers explicitly marked unfinished are rejected even when they contain readable
text or valid JSON. This applies to Chat Completions finish reasons and Responses run/output
statuses. Output-limit and restriction failures do not automatically increase the output
budget, re-ask, or switch endpoints; provider interruptions without a known limit keep the
existing bounded retry policy. Usage includes rejected responses when a response was received.
A rejected initial draft stops drafting; a rejected optional self-review keeps the original
draft and reports that review was skipped. Compatible gateways that omit completion metadata
remain supported, so an unreported cutoff cannot be detected by these checks.

Because providers don't publish a fixed credits-per-1M-token rate (QwenCloud Token Plan's
changes; Perplexity bills per token in USD), you can provide one two ways:

1. **Set explicit rates** — `VA_LSE_CREDITS_PER_1M_MAIN` and `VA_LSE_CREDITS_PER_1M_FAST` to
   your plan's effective rates (explicit values always win), plus `VA_LSE_CREDIT_QUOTA` for
   your plan's weekly allowance if you want a percentage rather than a raw estimate.
2. **Let the watchdog learn it** (default). Every finished run persists its per-role token totals
   (main vs fast model) to a git-ignored `usage_history.json`. In the sidebar's **Usage watchdog**
   panel, enter your provider console's cumulative units-used reading (QwenCloud Token Plan
   credits, a pay-per-token provider's spend) each time after a run. With readings separated by
   new runs, the app fits a **separate units-per-1M rate per model** by least squares over the
   calibration intervals (falling back to one blended rate when the data can't separate them), and
   uses those rates for the credit-burn estimate.

The estimator is purely informational — it never limits or throttles a run.

Fetch Sandbox settings can also be overridden in the sidebar. Because Fetch Sandbox mirrors
your own OpenAPI spec, you must point `FETCH_SANDBOX_RECORDS_PATH` at the GET endpoint your
sandbox exposes for record retrieval.

Fetch Sandbox HTTP responses are read in chunks and capped by
`FETCH_SANDBOX_MAX_RESPONSE_BYTES` (default 100 MB). If a response exceeds this
limit, the import fails with `FetchSandboxError`.

## Run

```bash
streamlit run run_app.py
```

### Production build & start

Matches `.agiloop/deploy.json` (single `streamlit-web` service):

```bash
# Build
pip install --require-hashes -r requirements.lock

# Start (binds to the platform-provided $PORT)
streamlit run run_app.py --server.port $PORT --server.address 0.0.0.0
```

> 🚀 **Scaling to multiple instances?** For multi-instance deployment behind a load
> balancer, Docker Compose with nginx, Kubernetes with session affinity, or a Redis-backed
> worker pool that runs the pipeline off the web pods — see
> **[`DEPLOYMENT.md`](DEPLOYMENT.md)** (Dockerfile, compose, k8s manifests, placement
> tradeoff analysis).

### Local folder imports (trusted single-user use only)

Local filesystem access is disabled by default, even when the browser uses
localhost. To enable it on your own machine, set `VA_LSE_ALLOW_LOCAL_PATHS=1`
in the project's local `.env`, then bind Streamlit to loopback:

```bash
streamlit run run_app.py --server.address 127.0.0.1
```

Do not expose this instance through a public proxy or tunnel. The opt-in allows
every user of the instance to import supported files readable by its server
process. On hosted/shared deployments, keep the setting unset or `0` and use
uploads. Host headers, forwarded headers, and browser URLs do not enable this
capability.

This is enforced, not just documented: if the flag is set while the server is
not bound to a loopback address (`server.address` unset means Streamlit listens
on every interface), local imports stay disabled and the app explains how to
restart correctly.

### Evaluate a statement

1. Upload or paste the lay statement.
2. Choose a medical-record source:
   - **Upload files** (PDF/TXT/MD/DOCX, multiple files OK),
   - **Fetch Sandbox** (enter a patient or record ID and import from your sandbox endpoint),
   - **VA.gov** (secure per-session login + explicit consent, then automatic fetch of all
     available records — see **VA.gov record source** below), or
   - **Local folder / file** (disabled by default, including on localhost; explicitly
     enable only for trusted single-user use as described above).
   - Security hardening: DOCX uploads with oversized uncompressed internal ZIP contents are
     rejected to prevent decompression-bomb memory exhaustion.
3. Pick the **claimed condition**: choose a body system (radio buttons), then search and
   select one or more conditions from the filtered dropdown. The app automatically
   pre-selects the relevant 12-topic-checklist topics (union across all selected
   conditions); toggle **Aid & Attendance / SMC-L** to force topics B, C, E, and J as
   mandatory. Adjust the pre-selection freely, then click **Proceed**.
4. Click **Run exhaustive evaluation** — watch chunked record review, claim verification,
   rubric scoring, improvement drafting, and report generation progress.
5. Review the verdict table (✅ supported / 🟡 partial / ❌ contradicted / ⚪ not found),
   scores, and the prioritized improvement plan.
5a. Below the verdict table, the **📊 Evidence strength dashboard** groups claims by
    inferred record type (Diagnosis, Medication, Symptom, Other) and shows verdict counts
    per type as a horizontal stacked bar chart (hover a segment for the exact count and
    percentage), plus a concise text summary flagging the weakest evidence category.
    Entirely in-memory — no new configuration, endpoints, or env vars.
5b. Further down, the **🗓️ Medical event timeline** subsection plots every digest fact
    on a vertical Plotly timeline (earliest at top), colored by type — Diagnostic,
    Treatment, Other. Facts without a parseable date (regex first, then a small LLM
    inference pass when an LLM is configured) are grouped into an `undated` bucket
    instead of being dropped. Filter buttons narrow the chart to **All** / **Diagnostic
    only** / **Treatment only**; clicking a point on the chart (or picking an event from
    the dropdown) opens a details panel with the full fact text and source citation.
    Shaded red bands mark gap periods — stretches of 180+ days with no records. Timeline
    data is built once per evaluation run and cached in `st.session_state['timeline_data']`
    so switching filters never re-extracts it.
6. Review the **proposed rewrite**: a change-by-change table (original → suggested → why),
   the revised statement with `[Confirm: ...]` placeholders, and downloads for both the
   report and the revised statement.

### Medical record search & citation index

Once at least one medical record is loaded in **Evaluate**, a **🔎 Search medical records**
panel appears below the record list:

1. Enter a search query; optionally narrow by **From/To date** (matches any date mentioned
   in a passage) and/or **Provider** (case-insensitive text match). Results are ranked with
   an in-memory TF-IDF scorer over the record paragraphs (top 20 shown), with the matched
   terms **highlighted** and a source label (`filename p.N`) per result.
2. Click **➕ Export excerpt** on any result to add its excerpt + source to the session's
   `citation_index`.
3. Once the citation index has entries, **⬇️ Export citations (.csv)** / **(.json)** buttons
   appear, producing a downloadable file with `excerpt` and `source` fields.
4. Running **Run exhaustive evaluation** afterward appends a **Sources** section to the
   generated report listing every collected citation.

No new configuration is required — search and the citation index are entirely in-memory
for the session (no new endpoints, no new env vars).

### Draft a statement

1. Choose the veteran's medical-record source: upload files, import from Fetch Sandbox, or
   read from a local folder/file path (requires the explicit local-use opt-in above).
2. Pick the **claimed condition** (body system + searchable dropdown) the same way as in
   Evaluate mode; adjust the pre-selected topics or toggle **Aid & Attendance / SMC-L**, then
   click **Proceed**.
3. Enter witness details and bulleted firsthand observations. If the witness also
   holds a medical or professional credential (RN, NP/PA, physician, therapist,
   vocational or forensic background), record it under **Step 3b — Professional
   credentials**: credential level, specialties, licenses/certifications, and how
   the expertise relates to the observations. A credentialed witness produces a
   stronger hybrid statement — clinical descriptions of personally observed
   symptoms, functional/ADL impact, medication effects — with the statement's
   assertions kept inside the credential's scope (a nurse's statement will not
   claim a diagnosis or nexus opinion; a physician's may, attributed to their own
   qualifications per 38 CFR § 3.159). Leave the level at **None** for a
   purely lay witness and nothing changes.
4. Click **Draft the statement** — the app grounds every observation in the records, flags
   conflicts, suggests strengthening questions, drafts the statement, and self-reviews it.
5. Resolve every bracketed `[Confirm: ...]` placeholder with the witness before signing.
   Submit on VA Form 21-10210 (one form per witness).

## Large record sets (1 to ~5,000 pages)

The reviewer is built for full VA claim files, including bundles of 1,000–2,000+ pages:

- **Parallel digestion** — record chunks are extracted by `VA_LSE_RECORDS_CONCURRENCY`
  workers at once instead of serially, so a ~1,900-page file that would take hours
  sequentially completes in tens of minutes. Progress is reported per chunk.
- **Duplicate-page skipping** — pages repeated within or across files (very common in
  VA bundles) are detected and skipped. Matching is by content, not bytes: a page
  re-printed with a different footer, or scanned twice, is recognised as the same page.
  Every skipped page is named in the coverage report ("`bundle.pdf` p.40 = `bundle.pdf` p.12").
- **Lab and vitals rows kept intact** — padded table columns are rewritten as
  `date | name | value` lines, so the model reads a row's fields in order instead of
  guessing which value belongs to which label.
- **Transient-failure tolerance** — a chunk that fails transiently (e.g. a rate
  limit) is retried once; breaker refusals and deterministic rejections (a bad
  key, an unusable model id) are counted but not re-attempted, because an
  identical call reproduces them. When a rejection proves every remaining call
  would fail the same way (HTTP 401/403/404), the pass stops early: the chunks
  that were never sent are reported as not attempted, distinctly from the ones
  that failed. The run aborts only if chunks still fail, and the failing chunks
  are named.
- **Complete extracted-evidence store** — all extracted facts are retained for
  retrieval, saved results, citation checks, timelines, and exports. Only exact
  repetitions are removed; differing sources, quotes, dates, and fact types remain.
- **Separate summary view** — whole authoritative facts are sampled within the
  summary budget, prioritizing the earliest/latest dated evidence. The saved
  manifest identifies selected facts and counts omissions. Summaries cannot
  certify complete coverage or clinical meaning; no second prefix cut is used.
- **Budgets at prompt selection** — claim verification and draft grounding rank
  facts from the entire evidence store, including later records. Fact-count and
  character budgets limit only the selected prompt, and its header reports the
  selection size. `VA_LSE_MAX_DIGEST_FACTS` now limits prompt views, not retention.
  Verification additionally retrieves matching raw-record excerpts and reports
  weak matches as coverage gaps rather than contradictions. Draft grounding uses
  the full extracted-fact store as its retrieval source.

### How big should each uploaded file be?

The app accepts 1 to ~5,000 pages total, but the **per-file** size is what decides whether a
run finishes cleanly. Recommended shape of an upload:

| File size | What happens |
|---|---|
| **≤ ~200 pages / ~15 MB per file** (recommended) | Comfortably inside every limit; a full Evaluate/Draft run finishes well within the default 30-minute pipeline timeout even at the default 2 parallel workers. |
| **200–800 pages / 15–50 MB** | Works, but expect long runs: the app warns above **800 pages in one file** (`VA_LSE_RECORD_SIZE_WARN_PAGES`). Digest chunks are ~8,000 characters each and a VA page typically carries 1,500–3,000 characters of text, so 800 pages is on the order of 150–300 digest calls — capable of approaching the default `VA_LSE_PIPELINE_TIMEOUT_SECONDS` (1,800 s) budget on its own at the default 2 parallel workers. |
| **> 800 pages in one file** | The run will usually hit the pipeline timeout and memory pressure (a 2,000-page bundle peaks near 1.8 GB). Split it before uploading — see below. |

Hard limits, enforced in the UI with clear messages: **50 MB per file**
(`VA_LSE_MAX_UPLOAD_BYTES` / Streamlit's `maxUploadSize`), **200 MB total per batch**
(`VA_LSE_MAX_TOTAL_UPLOAD_BYTES`), **5,000 pages** overall
(`VA_LSE_MAX_RECORD_PAGES`). A `.zip` is fine — each member ≤ 50 MB, ≤ 200 members,
≤ 200 MB uncompressed.

**Practical suggestion: split large bundles into files of roughly 100–300 pages each**
(one split per date range or decade works well — `scripts/split_records.py` does exactly
this, and per-date splitting also makes each run's coverage report easy to read). Several
moderate files beat one huge file for three reasons: each digest chunk is ~8,000 characters
(a few pages) no matter how you slice it, so the LLM call count is the same; smaller files
keep a run inside the pipeline timeout; and if a run fails mid-way, only the files in that
run need re-uploading. Two further notes: **scanned PDFs have no text layer** — pages with
no extractable text are reported unreadable until you OCR them (see *Scanned pages and
OCR* below), and scanned pages process far slower than native-text pages; and if your
endpoint's plan allows it, raising `VA_LSE_RECORDS_CONCURRENCY` (default `2`) shortens
large runs proportionally.

Retaining every extracted fact does not guarantee that the model extracted every
fact in the source records, or that every retained fact fits an individual prompt.
Existing saved results from capped reviews must be regenerated to recover omitted
evidence; this change cannot reconstruct facts already discarded by an older run.

### Reading the results: what the review actually read

Every fact in the digest carries the file and page it came from ("`clinic.pdf p.7`"), and the
Evaluate results include a **Record coverage & citation check** panel that answers three
questions a plausible-looking report otherwise hides:

| Signal | What it means |
|---|---|
| Source pages vs pages read | `1,240 of 1,500 source pages had no extractable text (image-only scans)` — the review does not cover them; OCR and re-run (see *Scanned pages and OCR*) |
| Per-file rows | Pages in the file, pages read, unreadable count, whether the source was page-numbered (`.txt`/`.docx` long files are cited by block, e.g. `notes.docx b.3`) |
| Chunks without facts | Analyzed chunks that yielded nothing — a page the model found genuinely empty, or one it skimmed |
| Skipped duplicate pages | Named, with the page each one duplicated |
| Corroborated pages | Duplicates that arrived from a *different* file — the same page in two sources, so a statement can lean harder on it |
| Legacy digest cap | Previously saved results retain their dropped-fact warning; regenerate them from the source records. New reviews do not cap stored evidence. |
| Full-quote citation check | Complete quotes matched on an unambiguous cited page, out of all facts, including short or unresolved quotes; examples explain missing quotes, missing pages and ambiguous references |
| Coverage gaps | Claims with no matching record text anywhere — reported instead of being called contradictions |

The same summary is written into the report (`## Record Coverage Gaps`), so a report shared
with a VSO carries the caveat rather than losing it. Quote checks allow Unicode case-folding
and whitespace differences only: the full contiguous quote must occur on the cited page, including
punctuation, numbers and negation. Duplicate file/page addresses cannot be verified.
Earlier saved prefix checks require a re-run from the source records. A quote match does
not verify the model's interpretation, generated dates or factual conclusions; human
review remains necessary. At least four whitespace-separated words containing letters or
digits are required; a date is one word rather than separate numeric components. Short,
unresolved and older checks open the coverage panel. Saved coverage ratios also count all
facts, including skipped ones.

Evaluation verdicts also pass a source-address check before scoring or rewriting.
`SUPPORTED`, `PARTIALLY SUPPORTED` and `CONTRADICTED` must cite exactly one readable,
unambiguous uploaded page or text block, such as `clinic.pdf p.3` or `notes.docx b.2`.
`NOT FOUND` may have no citation; any citation it supplies must pass the same check.
Invented filenames/pages, unreadable units, duplicate addresses, ranges and composite
references are rejected. Invalid batches retry up to three times, then stop as
incomplete rather than becoming record gaps. Dates and explanations belong in the
verdict note. Saved results record policy `uploaded_source_unit_v1`; results missing
that policy, or using an unknown policy, show a re-run warning in the UI and report
download. This checks the source address only. It does not establish that the cited
text supports the verdict, or validate the model's interpretation or factual claims.

Records that arrive as a **`.zip`** (provider portals and My HealtheVet hand back
folders) can be uploaded as they came: members are extracted like standalone uploads, and
every bound — member count, per-member and total uncompressed size, compression ratio — is
enforced because an archive is untrusted input. Members that break a bound are skipped with
a named warning; nested archives are never expanded. Same for a local path, which walks the
folder or the archive. Hidden filenames and files under `__MACOSX` follow the same
validation and limits: supported records are read, and unsupported or unreadable
members receive explicit warnings. OS-looking names alone never justify an
omission. A controlled pilot refuses any bundle with member refusals; remove
non-record metadata or supply a readable copy before proceeding.

TXT/MD source text and extracted DOCX stories are retained as contiguous character
spans. Block boundaries use paragraph/whitespace boundaries, keeping dates, doses
and other source tokens intact; reconstruction does not insert paragraph breaks
inside a story. A non-whitespace token longer than `VA_LSE_DOCUMENT_BLOCK_CHARS`
(default 4,000 characters) is refused explicitly. Whitespace normalization belongs
to the model/retrieval view, while source text remains available for verification.
Saved span metadata is versioned; old block extractions need a fresh upload.

Tuning: raise `VA_LSE_RECORDS_CONCURRENCY` if your endpoint allows more parallel
requests; lower `VA_LSE_DIGEST_CHUNK_CHARS` for extra recall on very dense pages (at the
cost of more LLM calls). `scripts/scale_sim.py` runs an offline 2,000-page simulation of
the pipeline (no API calls) to verify orchestration at scale. Ingest quality is tunable too:
`VA_LSE_DOCUMENT_BLOCK_CHARS`, `VA_LSE_PARAGRAPH_MAX_CHARS`, `VA_LSE_PDF_LAYOUT_EXTRACTION`,
`VA_LSE_EVIDENCE_WEAK_OVERLAP`,
`VA_LSE_RECORD_SIZE_WARN_PAGES` and the `VA_LSE_ZIP_*` archive bounds (all documented in
`.env.example`).

Duplicate-page removal compares complete extracted text, normalizing only newline
encoding. Changed values, dates, negations, and near-matching clinical templates
remain in the review. The former `VA_LSE_DUPLICATE_PAGE_SIMILARITY` setting is
ignored. Keeping these pages may increase review time and model usage, but avoids
treating distinct clinical evidence as redundant.

## Batched drafting over a full C-file

A single Draft run digests every record chunk in one process. Measured on a
1,814-page set (2026-09-20): ~3.3 chunks/min sustained, ~100 minutes total —
past the pipeline timeout (`VA_LSE_PIPELINE_TIMEOUT_SECONDS`, default 1800s).
`scripts/batch_draft.py` solves this locally: it digests the record set in
timeout-sized batches, saves resumable state after each batch, then drafts once
over the combined evidence using the app's own prompts and budgets:

```bash
.venv/bin/python scripts/batch_draft.py \
  --records "~/Desktop/VA Medical Records" \
  --glob "9:18:26_Part*.pdf" \
  --condition PTSD \
  --claim-type "Initial claim - service connection" \
  --observations observations.txt \
  --witness-json witness.json \
  --out outputs/batch-draft
```

The witness file is JSON — `"witness"` holds the same fields the Draft tab
collects (name, relationship, known_since, contact_frequency, veteran_name,
witnessed_event, plus optional credential fields), and its `condition`,
`claim_type`, and `observations` act as defaults that flags override. Useful
variants: `--no-final` digests only (then a later invocation without it drafts
over the saved state); `--fresh` ignores previous state and starts over;
`--parts-per-batch` controls the digest granularity. Outputs land in `--out`:
`statement.md`, `grounding.md`, and `state.json` (the resume point, which also
lists any file the bisect policy had to quarantine — one unreadable file never
discards its batch-mates).

## Tests

```bash
python -m unittest discover -s tests -v        # offline unit tests (incl. health probes)
python -m tests.hostile                        # …the same suite, with every knob hostile
pip install --target /tmp/sl-dev --no-deps -U streamlit   # a developer's install layout (no site-packages)
PYTHONPATH=/tmp/sl-dev python -m tests.devlayout          # …the same suite, run in it
pip install -U streamlit && python -m unittest discover -s tests    # …on the newest Streamlit
python -m mypy app                             # strict type check (see pyproject.toml)
python scripts/smoke_test.py all               # live end-to-end (needs valid .env)
python scripts/live_draft_e2e.py                # one real Draft run against your endpoint
python scripts/rehearse_failover.py --expect-idle   # is the failover path really armed?
```

`scripts/live_draft_e2e.py` is the narrowest live check: it drives one full Draft
through the real endpoint via Streamlit's `AppTest` and asserts the result is
grounded and reviewable, plus the watchdog and audit side effects — so a provider
or prompt change is visible before it reaches a user. `scripts/rehearse_failover.py` is
read-only and sends no LLM traffic — see
[`DEPLOYMENT.md` → *LLM endpoint failover*](DEPLOYMENT.md#17-llm-endpoint-failover-optional)
for the full outage drill.

The suite runs **hermetically**. `tests/hermetic.py` — imported first by every test
module, before any `app` import — empties the app's configuration out of the process,
so a result cannot depend on your `.env`, on a `VA_LSE_*` variable you have exported,
or on a `.streamlit/secrets.toml` in the project or in `~` — including the values
Streamlit would promote into the environment while parsing it. Streamlit's *config*
files it does not empty but **pins**: the session reads the repository's committed
`.streamlit/config.toml` and no other, so a `config.toml` in `~` cannot decide the
options under test and the suite no longer reads different configuration depending on
the directory it was launched from. It also runs with `global.developmentMode` **false**,
which Streamlit derives from the install *layout* rather than from anything configured:
true whenever its package is not under a `site-packages` directory, so a source checkout,
an editable install, or a vendored one reports true. That changes logger defaults — and
with a port configured in any file it makes parsing raise, which under AppTest arrives as
a dead runner thread rather than as the message: a `KeyError` about
`$$STREAMLIT_INTERNAL_KEY_SCRIPT_RUN_WITHOUT_ERRORS`, or a bare `AppTest script run timed
out`, with the real error only on stderr. Since the view tests are almost all
AppTest-driven, that is the difference between the deployment's behaviour and a dozen
view tests failing for no visible reason. The pin is exercised in CI against a real
non-`site-packages` install — the `dev-layout` job below — rather than only against the
simulation the in-suite guard can build, because a simulation that has drifted from what
it simulates passes while testing nothing. The two `STREAMLIT_*` variables Streamlit honours
(the options it marks "sensitive") are stripped like any other ambient name; note that
the documented `STREAMLIT_SERVER_PORT`-style overrides are inert on 1.63.0 — see
[Production hardening](#production-hardening-streamlit). A test that *needs* a value
sets it itself (`patch.object(config, …)`, or `patch.dict(os.environ, …)` inside the
test body), so the suite exercises the deployed condition (no `.env`, no secrets file,
the committed Streamlit config) rather than your machine's. The rule exists because the
opposite is invisible in both directions: a test can pass locally and fail in CI (or the
reverse) for no reason the code can explain. `tests/test_hermetic.py` enforces it, and
fails if a test module forgets the harness, imports it after the app, if the app starts
reading a Streamlit config option, or if the suite stops ignoring a deliberately hostile
environment, secrets file, or machine-scoped config file. The commit hook runs both of those
scans over the *staged* modules (`tests/harness_imports.py`, `tests/streamlit_option_reads.py`,
so the hook and CI cannot disagree), because the suite can only see a branch that is already
merged: a new test module that forgets the harness reached `main` once and failed in CI, on a
merge result, one module late and unreproducible locally. Reading a `Streamlit` option instead
of the deployment's own config is the same class of mistake — an option's value depends on the
machine and the working directory, so the decision it feeds is ambient. See [Preventing accidental commits](SECURITY.md#6-preventing-accidental-commits).

CI runs the whole suite that way as its own check — the `hermetic` job, which is
`python -m tests.hostile` above, using the same fixtures the in-suite canaries use
(`tests/hostile.py`, so the two cannot drift apart). Ambient dependence that arrives
with a future test therefore fails the build, instead of surfacing later as a mystery
on somebody else's machine.

A second job exercises the *install layout* rather than the diff: `dev-layout` installs the
version `requirements.lock` pins **outside** `site-packages` — `pip install --target`, with
`PYTHONPATH` pointing at it — and runs the whole suite there. The in-suite guard for that pin
has to simulate the layout (it writes the option's value before anything parses, because a
test process cannot reinstall Streamlit), and this is the other half: `tests/devlayout.py`
refuses to continue unless the install really is a development layout and the pin really
holds in it, printing the install it measured as it goes. That refusal is also the sensor for
drift — if Streamlit ever derives the mode from something else, the job says so instead of
the simulated guard quietly asserting about a layout that no longer exists. It pins the locked
version deliberately (`--no-deps`, so the lock still supplies Streamlit's dependencies): the
variable is the layout, so a red run has one explanation. It gates on every push and PR,
because it is the pin's only exercise against a real install.

A third job watches the *dependency* rather than the diff: `streamlit-latest`
(weekly Monday, plus manual dispatch) installs the newest Streamlit on top of
`requirements.lock` — upgrading only what the new release requires, so the lock still
pins the rest — and runs the same offline suite. The lock is what makes it necessary: a
release can change option resolution, or rename one of the private hooks the harness
reaches into (`get_config_files`, `secrets.files`), while every other check stays green.
`tests/test_hermetic.py` pins the measurement the harness's *scope* rests on — the
environment is honoured for `sensitive` options only, 2 of 343 on 1.63.0, though
Streamlit's own documentation claims the wider behaviour — so if upstream ever makes that
route general, the guard fails and names what to update instead of the harness quietly
under-protecting. It is scheduled rather than per-PR because the news arrives weekly
("a release is not a commit"), and it is left able to fail: the job exists to *surface*
the change, and a canary that reports green while its assertions fail would defeat that.

### Type checking (mypy — strict)

`pyproject.toml` enables strict `mypy` for `app/` (`disallow_untyped_defs`, `warn_return_any`,
`no_implicit_optional`, etc.; tests/scripts are relaxed). CI runs `mypy app` as a blocking gate
on every push/PR. Run locally with `mypy app` (install `pip install -r requirements-dev.txt` once).
All public helpers in `app/main.py`, `app/fetch_client.py`, `app/evaluate.py` carry precise types
(`ExtractedDocument`/`EvaluationResult`/`DraftResult`/`Settings` etc.) instead of `Any`.

> GitHub Actions installs from the hash-pinned `requirements.lock` (see **Dependency locking**),
> then runs the offline tests and scale simulation automatically on every push to `main` (and on
> pull requests). The live smoke test is triggered **manually** from the
> Actions tab and only runs when an LLM API key secret is configured — either
> `OPENAI_API_KEY` or `PERPLEXITY_API` (a key created in the Perplexity console
> under that name works as-is; the job maps it onto the app's primary-key
> variable); the optional `OPENAI_BASE_URL`, `LLM_MODEL_MAIN`, and `LLM_MODEL_FAST` secrets override the endpoint and
> models in that job if set (see `.env.example`). A second dispatch-only job runs the live
> **Agent API** test (`tests/test_perplexity_live.py`) under that same `PERPLEXITY_API` secret:
> the smoke run above exercises Evaluate and Draft, so the Research tab and the
> framework-currency check — which go through `app/perplexity_agent.py` — are only ever reached
> there. The sandbox image is built on every event
> (nothing pushed), and a manual dispatch builds and pushes it to Vercel Container Registry and
> then reads a record on a real box — that job needs a `VERCEL_TOKEN` secret and skips itself
> without one, exactly like the smoke test (`DEPLOYMENT.md` §6).

## QwenCloud Individual Plan Lite tuning

The shipped defaults are Perplexity's Agent API (see **Environment variables** above). This
section is the profile for the QwenCloud Individual Plan Lite subscription
($8/month, **2,500 Credits per rolling 7-day window**, 1–2 concurrent agents), which was the
previous default; copy the four `.env` lines at the end of this section to run on it:

- **Base URL / key are paired** — the `sk-sp-` Token Plan key only works with the Token Plan
  base URL; they never work against the general MaaS gateway.
- **Model split is the biggest credit saver.** The bulk record-digest and merge passes (one
  call per chunk — by far the most calls, especially on large files) run on the cheap
  `qwen3.7-flash`. Only the low-volume, high-value steps — claim extraction, verification,
  rubric scoring, topic audit, and the rewrite — use the strong `qwen3.7-max`.
- **Concurrency is capped at 2** to match the plan's 1–2 agent limit; higher parallelism just
  triggers rate limiting.
- **Watch the window quota.** A single exhaustive run over a very large record set (hundreds
  to thousands of pages) can consume much of the 2,500-credit quota. Run the `examples/`
  sample first to gauge burn, and consider the Credit Pack add-on for heavy use.

## Fetch Sandbox contract

This integration assumes the sandbox exposes a **GET** endpoint that returns JSON. The app
supports these response shapes:

- `{ "documents": [...] }`, `{ "records": [...] }`, `{ "files": [...] }`, or `{ "items": [...] }`
- a top-level JSON array of document items
- a single structured JSON object, which the app will import as one JSON-backed document

Each document item may provide one of:

- `text` / `content` / `body` / `markdown`
- `base64` / `data_base64` / `file_base64` / `content_base64`
- `download_url` / `url` / `file_url` / `href`

Optional metadata fields:

- `filename` / `name` / `title`
- `content_type` / `mime_type` / `media_type`

When an API key is provided, the app sends both a bearer-token auth header and an `X-API-Key`
header to maximize compatibility with different sandbox auth setups.

For safety, the Fetch base URL must point to `fetchsandbox.com` (or one of its subdomains),
and imported document URLs must resolve to that same host.

### Testing locally with the mock sandbox

A stdlib-only mock server is included at `scripts/mock_fetch_sandbox.py` for local testing. Because
the app only accepts `*.fetchsandbox.com` hosts, map a subdomain to localhost in `/etc/hosts`, then
run the mock and point the app at it:

```sh
# 1. /etc/hosts: 127.0.0.1  local.fetchsandbox.com
# 2. run the mock:
.venv/bin/python scripts/mock_fetch_sandbox.py
# 3. app sidebar: base URL http://local.fetchsandbox.com:8001, records path /medical_records/{patient_id}
```

The mock responds to both URL styles the app emits (`/medical_records/{patient_id}` and
`/medical_records?patient_id=...`) with a two-document JSON payload — see the script's docstring
for full instructions.

## VA.gov record source

Selecting **VA.gov** as the record source (Evaluate or Draft) opens a secure, per-session login
form with an explicit consent checkbox. After consenting and signing in, the app automatically
fetches all available VA.gov records for that session, merges them with any other sources
already loaded in the same workflow this session, and shows a **merged records summary** (source
label + file + page count per row) that requires explicit confirmation before the merged set is
used for evaluation or drafting.

The summary has one row per retained document. Only exact copies with matching
text, page addresses, and coverage metadata are combined, with every contributing
source listed on that row. Distinct documents with the same filename remain in
the review; source-qualified names keep their citations separate without changing
the original session records.

- **Sandbox mode (default):** leave `VA_GOV_API_BASE_URL` unset — `authenticate_va_gov` and
  `fetch_va_records` return a deterministic in-memory mock session and two mock records, so the
  full login → fetch → merge → confirm flow works with zero env vars configured.
- **Configured mode:** set `VA_GOV_API_BASE_URL` (must be `https://`) to call an authenticated
  records endpoint on a **sandbox or simulator**. Requests retry up to 3 times with exponential
  backoff. Real VA.gov is *not* reachable this way: access is OAuth via ID.me with SMS
  multi-factor authentication and VA.gov publishes no patient-facing records API — so this base
  URL is always a stand-in, and the login form asks for **sandbox credentials** (never your real
  VA.gov password).
- **Partial/connection-error handling:** if VA.gov returns fewer records than expected or the
  connection drops, the app shows the retrieved-vs-expected counts, a **Retry** button, and a
  **Continue with available records** option — VA.gov failures never block using the other
  record sources.
- **Privacy:** VA.gov records are treated identically to every other source for extraction,
  chunking, duplicate detection, and page labeling. Fetched records and the VA.gov session token
  live only in `st.session_state` for the current browser session; credentials are **never**
  written to disk, `.env`, or logs.

### Getting your real records

Real records have to come from VA.gov itself. Two ways, both local to your machine:

**1. Automate the download wizard** (recommended — you still sign in yourself):

```bash
python -m pip install -r requirements-local.txt
python -m playwright install chromium
python scripts/va_records_download.py                 # saves the PDF to ~/Desktop
python scripts/va_records_download.py --dry-run       # walk the wizard, stop before download
```

Prefer signing in with the Chrome you already use? Start it with a debugging port and let
the script attach to it instead — the attached browser is never closed or navigated during
sign-in (Chrome 136+ requires a non-default profile for remote debugging):

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    --remote-debugging-port=9222 --user-data-dir="$HOME/.va_lse_debug_chrome"
python scripts/va_records_download.py --cdp http://127.0.0.1:9222
```

CDP-attach is safe for what it's for when kept tight: bind the debug port to `127.0.0.1` only
(never `0.0.0.0`, never tunnel it off-machine — the protocol is plain HTTP + WebSocket that
lets anything that can reach the port run JavaScript in the browser), use the dedicated
`--user-data-dir` shown above rather than your daily Chrome profile (Chrome 136+ enforces the
separate profile; a dedicated one also keeps the blast radius to the VA.gov session you opened
it for), start Chrome only for the download session and quit it afterwards (the script never
closes an attached browser), and delete the debug profile to sign out. On failure the script
writes screenshot + page HTML to `va_gov_download_artifacts/` — signed-in pages, treat as PHI
(and now git-ignored). Full guidance: [SECURITY.md §9](SECURITY.md#9-local-browser-automation-cdp-attach-and-derived-phi-at-rest).

The script opens a visible Chromium window and **waits while you sign in** through ID.me,
including the SMS code — it never types, reads, or stores your credentials or code, has no
headless mode, and does not attempt any MFA/CAPTCHA bypass. Once you are signed in it clicks
only VA.gov's own wizard: date range **All time** → **Select all VA records** → **PDF** →
**Download report**, then saves the PDF (default `~/Desktop`) for uploading as an *Upload files*
source. A browser profile is kept at `~/.va_lse_va_gov_profile` so your VA.gov session can be
reused (fewer SMS rounds) — that directory holds session cookies, so delete it to sign out, or
pass `--no-persist` for a throwaway session. If VA.gov changes its markup the script names the
failing step and writes a screenshot + page HTML to re-run against (`--pause` to confirm each
step). Those artifacts are signed-in pages — treat them as sensitive. You are responsible for
VA.gov's and ID.me's terms, and for using only your own records.

**2. Download it by hand** — sign in at [va.gov](https://www.va.gov/), then:

1. **My Health** → **Medical records** → **Download** (`/my-health/medical-records/download`)
2. Date range → **All time** → **Continue**
3. Record type → **Select all VA records** → **Continue**
4. File type → **PDF** → **Download report**
5. Upload the saved PDF in the app as an *Upload files* record source — the app recognises a
   VA.gov export from its **text** (not its filename) and labels it as the **VA.gov** source in
   the merged records summary, so the pages are attributed rather than looking like an anonymous
   upload. A private provider's records are left as a plain upload.

### Scanned pages and OCR

Some of what VA.gov and clinics hand back is a scan, and a scan has no text to extract. The app
never pretends otherwise: the uploader says how many pages could not be read, and the Evaluate
results carry a **Record coverage & citation check** panel that names the unreadable page count
against the number of pages the files actually contain (plus the per-file breakdown and a
citation self-check — see *Reading the results* below). What the app cannot do is read them, so
The standalone OCR tools below require an explicit synthetic-data declaration.
Sensitive records and controlled-pilot execution are refused before file access.
Real records require the operator's separately accepted isolated OCR and retention workflow.
The declaration is an operator assertion, not an automatic PHI detector.

Archil disks carry the sandbox workspace that pairs with `scripts/archil_sandbox_runner.py`.
`scripts/archil_setup.py plan|upload-kb|mount|smoke` provisions the disks and the knowledge
release and runs the smoke check; `docs/ARCHIL.md` records the created resources and the
operator credential step.

```bash
python -m pip install -r requirements-local.txt   # ocrmypdf (preferred backend)
# or: brew install tesseract poppler             # fallback backend

python scripts/ocr_records.py /work/synthetic_records.pdf --data-class synthetic --report-only
python scripts/ocr_records.py /work/synthetic_records.pdf --data-class synthetic
# → /work/synthetic_records.ocr.pdf: private retained output; review against the original
```

`--report-only` prints how many pages are image-only without changing anything; the real run
writes a **new** file (never the input) and re-reads it to confirm how many pages now carry
text. Image-only pages are OCRd **in parallel** in the fallback backend (`--jobs`, default one
worker per CPU up to 8, clamped to the page count; `--jobs 1` restores the old sequential
behavior) — a 1,000-page scan is hours of sequential subprocess calls otherwise. Upload the
`.ocr.pdf` and leave the original where it is. Exit codes: `0` wrote a copy,
`1` nothing to do, `2` no OCR tooling installed, `3` bad input or refused to overwrite.

If you are working in the sandbox image (`DEPLOYMENT.md` §6), none of that install is needed:
the box ships Tesseract, Poppler, Ghostscript, qpdf and `ocrmypdf`, and
`scripts/ocr_and_extract.py` does the whole bundle at once — OCR every scan, then extract with
the app's own reader, under the original file names:

```bash
python scripts/ocr_and_extract.py /work/synthetic_records --data-class synthetic --out /work/bundle.json
```

The bundle CLI removes its private scratch copies on return, including errors;
`--work-dir` chooses a scratch parent rather than retained copies. `--out` is the explicit
retained owner-only bundle destination. Original inputs and that final bundle remain.
Deletion after host/process failure requires its own accepted workflow.

In synthetic mode, let the app do per file what that command does for a whole folder. Point the extractor at
a Vercel Sandbox and each uploaded file is staged, copied into a fresh ephemeral microVM
booted from the pushed `va-lse-sandbox` image, read there by the same entrypoint, and mapped
back through `app/extractors.py` — a file the box cannot read is read in-process instead,
with one warning that names the reason:

```bash
export VA_LSE_EXTRACTOR=sandbox
export VA_LSE_EXTRACTOR_RUNNER="python scripts/vercel_sandbox_runner.py {work}"
export VA_LSE_SANDBOX_TOKEN=vcp_...   # a Vercel access token, or run `sandbox login` once
```

The runner command is a subprocess, so its first word has to exist: on macOS there is
`python3` and no `python`, and a virtualenv is not on `PATH` unless it is activated — use an
absolute interpreter path there, or every file falls back in-process with one warning.
`scripts/vercel_sandbox_runner.py` also needs the Sandbox CLI (`npm i -g sandbox`) and the image
pushed (`DEPLOYMENT.md` §6 has that build line, the image/timeout/team/project knobs, and what
happens when a box is killed mid-file). Its credential is a Vercel **access token** (or a
Function's OIDC token) — not the AI Gateway key, which is this app's LLM credential; Vercel
issues both and they are not interchangeable (`COMPATIBILITY.md` → *Vercel credentials are not
interchangeable*). `VA_LSE_SANDBOX_TOKEN` is this app's own name for it; bare CLI use wants the
CLI's own `VERCEL_AUTH_TOKEN`, and `VERCEL_TOKEN` (the REST API's convention, which the CLI
ignores) is passed through as `--token` — the runner reads all four, in that order. The image
itself can come from CI: on manual dispatch a job builds, pushes and then reads a real record
on a real box, so nothing has to be built locally. Failure is fail-open by design: records are
still read and the run still finishes.

Three opt-in live tests cover the halves a fake cannot: `tests/test_ai_gateway_live.py` for a
generic LLM endpoint (`VA_LSE_TEST_AI_GATEWAY_KEY`), `tests/test_perplexity_live.py` for the
**Agent API** — the Research tab and the framework-currency check, which the Evaluate/Draft
smoke run never reaches (`VA_LSE_TEST_PERPLEXITY_KEY`) — and `tests/test_vercel_sandbox_live.py`
for the box (`VA_LSE_TEST_VERCEL_SANDBOX_TOKEN`, plus the team/project and
`VA_LSE_TEST_VERCEL_SANDBOX_CLI` if the CLI is not on `PATH`). All three skip without their
variable, so ordinary CI is unaffected; the Agent API and the box each have a dispatch-only job
that supplies it (`.github/workflows/test.yml` → `perplexity-live`, `sandbox-image-push`), and
the gateway one is run locally against an account that has a key for it.

`scripts/va_records_download.py` also inspects what it just downloaded — page count,
text-vs-image balance, sha256 — prints a warning when the export is implausibly small or mostly
scans, and writes `<file>.pdf.manifest.json` recording the selections it clicked (date range,
record type, file type). Keep it with the PDF: it is the provenance record for a run.

## Health checks (container orchestration)

A stdlib-only sidecar (`app/health.py`, started from `run_app.py` before Streamlit) exposes two
orchestrator-friendly probes on `$VA_LSE_HEALTH_HOST:$VA_LSE_HEALTH_PORT` (default
`0.0.0.0:8001`) — no extra dependencies:

| Endpoint | Meaning | Status | Latency |
|---|---|---|---|
| `GET /health` | **Liveness** — the process is up | `200` with `{status:"ok", service, uptime_s}` plus `cache`, `job_queue`, `tracing`, `audit`, `audit_backup`, `disk`, `restore` | < 50 ms |
| `GET /ready` | **Readiness** — LLM endpoint + configured models are reachable (`GET {base_url}/models`) | `200` when ready, `503` when not (JSON always includes `ready` + `detail`) | < 2 s (probe timeout 1.4 s, cached 30 s) |
| `GET /metrics` | **Prometheus** text format (v0.0.4) over the same payload — see [DEPLOYMENT.md §16](DEPLOYMENT.md#metrics-for-alerting-get-metrics) | `200`, `text/plain; version=0.0.4` | same as `/health` |
| `HEAD /health`, `HEAD /ready`, `HEAD /metrics` | Same as GET but no body — for probes that use HEAD | same | same |
| any other path | | `404` | — |

**No probe performs network I/O by default.** Reading the job queue's backlog is two HTTP
requests on the Upstash tier and one `LLEN` per kind on Redis, so `/health` reports it as
`depth: null` with `depth_source: "not_probed"` rather than blocking a kubelet poll (every
10 s) on a slow dependency — and `/metrics` omits `va_lse_job_queue_depth` entirely,
because a reported `0` during an outage is worse than a missing series. Add `?probe=1` to
`/health` or `/metrics` when you want that read performed.

```bash
# Local quick check
curl -s http://localhost:8001/health | python -m json.tool
curl -s -w "%{http_code}\n" http://localhost:8001/ready
# Change or disable the sidecar
VA_LSE_HEALTH_PORT=9001 streamlit run run_app.py   # different port
VA_LSE_HEALTH_PORT=0 streamlit run run_app.py      # disable sidecar entirely
# Keep an internet-published port from reaching the sidecar
VA_LSE_HEALTH_HOST=127.0.0.1 streamlit run run_app.py
```

- **Liveness** never touches the LLM gateway — it is `200` as soon as the Python process starts.
- **Readiness** calls `GET {base_url}/models` with a 1.4 s timeout and is cached for 30 s so the
  handler always meets the < 2 s SLO even when the LLM gateway is slow. Missing `OPENAI_API_KEY`,
  missing `OPENAI_BASE_URL`, or any network/auth/parse failure → `503` with a short `detail` (no
  key leaked). Callers should treat `503` as "not ready, keep out of the load-balancer pool."
- **The bind address is the sidecar's only access control.** All three routes are unauthenticated by
  design — a kubelet cannot present a bearer token — so the default `0.0.0.0` assumes the port is
  reachable only from a private network (a Docker network, a cluster Service). Where the port is
  instead *published to the internet* — a Vercel Sandbox, a forwarded dev port, a laptop on an
  untrusted network — set `VA_LSE_HEALTH_HOST=127.0.0.1`: probes from the same host keep working
  (`curl localhost:8001/health`), and anyone who finds the URL gets a connection refusal rather than
  your metrics. The `sandbox` image target does this for you (see [DEPLOYMENT.md §6](DEPLOYMENT.md#6-dockerfile)).
- **Kubernetes / Agiloop / Docker Swarm** — point `livenessProbe` at `httpGet: path:/health port:8001`
  and `readinessProbe` at `httpGet: path:/ready port:8001` (adjust `port` if you override
  `VA_LSE_HEALTH_PORT`). Example hints for a `Deployment` are in the docstring of `app/health.py`.
- The sidecar binds with `ThreadingHTTPServer` (stdlib) on a **daemon thread** and is idempotent —
  if the port is already in use it logs a warning and the Streamlit app still starts (health is
  best-effort). Tests (`tests/test_health.py`) cover `/health`, `/ready` (cached/mocked), `HEAD`,
  and `404` without touching the network.

## Resilience (circuit breaker & concurrency limiting)

`app/llm.py` (via `app/circuit_breaker.py`) wraps every LLM call with two guards so 100 concurrent users cannot turn a brief endpoint degradation into a prolonged outage:

| Guard | What it does | Defaults | Tuning |
|---|---|---|---|
| **Circuit breaker** | Counts *logical* LLM failures (a call that exhausts its 3 retries is one). After `VA_LSE_CB_FAILURE_THRESHOLD` consecutive failures it **opens**: every new `chat` fails fast with `CircuitBreakerOpenError` in <50 ms (no network, no retries), protecting the endpoint. After `VA_LSE_CB_RECOVERY_SECONDS` it enters `HALF_OPEN` and lets one probe through — success closes it, failure re-opens it. **The OPEN error quotes the failure that opened it** (via `record_failure(reason=…, retriable=…)`), and says whether retrying can help: a rejected key or an unusable model id is reported as a deterministic rejection rather than as "endpoint unavailable", because waiting cannot fix it. | `threshold=3`, `recovery=60s` | Lower the threshold for faster fail-fast; raise `recovery` on flaky gateways |
| **Concurrency limiter** | Global semaphore (`VA_LSE_MAX_CONCURRENT_LLM_CALLS`, default `20`) caps simultaneous LLM calls across all threads/users. Extras queue; up to `VA_LSE_LLM_QUEUE_MAX_DEPTH=50` are queued and block up to `VA_LSE_LLM_QUEUE_TIMEOUT_SECONDS=30s`. Beyond either limit the call is rejected with `QueueFullError` (no retry). | `concurrent=20`, `queue=50`, `timeout=30s` | Raise `MAX_CONCURRENT` on higher-tier endpoints; raise `MAX_DEPTH` on bursty multi-user hosts |

* Queue + breaker interact correctly: the breaker is checked **before** queuing (immediate fail-fast when open) and **again** after queuing (in case it opened while waiting). Queue-full or breaker rejections are **not** counted as endpoint failures. All breaker state changes (`CLOSED → OPEN`, `OPEN → HALF_OPEN`, `HALF_OPEN → CLOSED/OPEN`) log at `WARNING` with `phase=circuit_breaker`; queue-full/timeout log at `WARNING` with `phase=concurrency` — wire these to your alerting. `CircuitBreakerOpenError`/`QueueFullError` are re-exported from `app/llm.py` so callers can distinguish them from `LLMError`. Tests in `tests/test_circuit_breaker.py` cover the full state machine, the fail-fast <50 ms SLO, and the limiter queue off offline (no network).

## Audit logging (Evaluate & Draft)

Every Evaluate and Draft run emits **two** audit entries to a separate JSON
stream (`{VA_LSE_AUDIT_LOG_DIR}/audit.log`, default `logs/audit.log`) so
forensics and retention tooling can query it without scraping the diagnostic
`app.log`. The stream is independent: it has its own rotating file logger
(`audit.log`, 10 MiB, 10 backups by default) and a distinct `audit` logger
name, so you can route or retain it differently.

**Entry fields (no PII):** `timestamp`, `action` (`evaluate`|`draft`),
`status` (`start`|`ok`|`error`), `request_id` (`req_…` for correlation with
diagnostic logs), `user_session_id` (`sess_…`, stable per browser session),
`condition` (claimed-condition label only, truncated), `record_sources` (source
labels e.g. `Upload`/`Fetch Sandbox`/`VA.gov`/`Local folder / file`), `record_files`,
`record_pages`, `duration_ms`, and a small `outcome` classification (`claims`/`contradictions`/`overall_rating`
for Evaluate; `draft_chars`/`grounding_items` for Draft). Error entries add `error_class` +
user-facing `error_message`. **Never logged:** statement / observations / record
text, veteran/witness names, or file content.

```bash
# Tail the audit log (JSON lines, jq-friendly)
cat logs/audit.log | python -m json.tool   # or: tail -f logs/audit.log
# Filter by action
cat logs/audit.log | python -c "import json,sys; [print(l) for l in sys.stdin if json.loads(l).get('action')=='evaluate']"
# Env overrides (see .env.example)
VA_LSE_AUDIT_LOG_DIR=/var/log/va-lse VA_LSE_AUDIT_LOG_FILE=audit.log \
VA_LSE_AUDIT_LOG_MAX_BYTES=10485760 VA_LSE_AUDIT_LOG_BACKUPS=10 \
streamlit run run_app.py
```

The audit logger is best-effort and never blocks a run; a failure to open the
audit file falls back to stdout (the `audit` logger on `sys.stdout`) so
deployments without a writable log directory still emit the stream.

**Retention and off-pod backup.** A rotating file is not a retention policy: it
bounds *size*, not time, so it will happily delete a file younger than your
retention window. Set `VA_LSE_AUDIT_RETENTION_DAYS` (7 by default) for the age rule
and run [`scripts/backup_audit_logs.py`](scripts/backup_audit_logs.py) as a CronJob or
sidecar to copy the stream to S3/GCS/Azure or an NFS mount — including the un-shipped
tail of the live `audit.log`, so a file that will not rotate for weeks is still off
the pod. See [DEPLOYMENT.md §16](DEPLOYMENT.md#16-audit-log-retention-and-backup).

```bash
python scripts/backup_audit_logs.py --status        # what /health would report
python scripts/backup_audit_logs.py --once --prune  # one pass + retention
```

**Read the backup back.** A backup that has never been read is a hypothesis, so
[`scripts/restore_audit_logs.py`](scripts/restore_audit_logs.py) verifies and restores it.
Every object key already ends in the SHA-256 of its own content, so integrity checking needs
no side manifest, and because windows are byte ranges an ordinary verify reports the exact
offsets that were never uploaded — the records lost while the job was failing.

```bash
python scripts/restore_audit_logs.py --verify                       # hash everything, find gaps
python scripts/restore_audit_logs.py --restore /tmp/audit-restore    # rebuild the stream
```

```jsonc
// exit 0 verified, 1 misconfigured, 2 reachable-but-incomplete/corrupt/unreachable
{
  "file generations": 2,
  "gaps": [],
  "VERDICT": "ok"
}
```

A restore writes `restored.jsonl` (the chronological stream), `rotated/` (each distinct
snapshot), and `manifest.json` (the verification report). It never writes to the
destination: a recovery tool that can delete objects during an incident is one that can
destroy the only copy.

Two related facts worth knowing, both visible in `GET /health`:

- **A full disk used to stop auditing silently.** `logging` swallows handler
exceptions and every audit call is best-effort, so the app kept serving while records
were dropped with no signal. `audit.write_failures` now counts them and reports
`status: degraded`; `disk.below_floor` flags the volume *before* that happens.
- **`error_message` is the one field outside the no-PII contract** — it is arbitrary
upstream exception text. It is scrubbed of PII-shaped tokens by default, and
`VA_LSE_AUDIT_ERROR_MESSAGES=0` omits it entirely, which is what you want when the
destination is third-party storage. `error_class` is always safe and always recorded.

`logs/runs.jsonl` (the diagnostic run log) is size-bounded too
(`VA_LSE_RUN_LOG_MAX_BYTES`, `VA_LSE_RUN_LOG_BACKUPS`). Before that it was the only
unbounded writer in the app, so it — not `audit.log` — was what could fill the log
volume on a long-lived pod.

## Telemetry (Agiloop Inspect)

The app reports usage telemetry (impressions, interactions, errors) to Agiloop Inspect via
`app/telemetry.py`. Because this is a single-origin Streamlit app with no browser JS bundle, the
Inspect API key never leaves the Python process.

- **Mock mode (default):** leave `AGILOOP_INSPECT_API_KEY` and `AGILOOP_PROJECT_ID` unset —
events are logged at debug level and dropped instead of sent. Nothing about the app's behavior
changes; telemetry is always best-effort and never blocks the UI.
- **Real mode:** set both `AGILOOP_INSPECT_API_KEY` and `AGILOOP_PROJECT_ID` (and optionally
`AGILOOP_INSPECT_URL` to point at a non-default Inspect deployment) to send real events.
- `app/telemetry.py` is feature-id-neutral shared infrastructure: it never hardcodes a feature
id. Each feature's call sites (e.g. `app/va_gov_client.py`, `app/main.py`) supply their own
`featureId` explicitly.

## Graceful shutdown (SIGTERM/SIGINT)

Kubernetes (and similar orchestrators) send SIGTERM to a pod before SIGKILL.
Without a handler the process dies mid-request, aborting in-flight LLM calls
and losing the user's work.  This app handles SIGTERM and SIGINT to drain
in-flight runs cleanly:

1. **Signal handlers** are installed in `run_app.py` on the main thread before
   Streamlit starts (`app/shutdown.py`).  On SIGTERM/SIGINT a daemon thread
   sets a process-wide flag and waits up to `VA_LSE_SHUTDOWN_GRACE_SECONDS`
   (default 30 s) for inflight Evaluate/Draft runs to finish.
2. **`/ready` flips to 503** immediately so the orchestrator stops routing
   new traffic to this instance (`app/health.py` checks `is_shutting_down()`
   before the LLM probe).  Liveness (`/health`) stays 200 — the process is
   still alive and draining.
3. **New runs are rejected** with a user-visible warning in both the Evaluate
   and Draft tabs once shutdown begins (`app/main.py` checks `enter_run()`).
4. **Per-LLM-call timeout** (`VA_LSE_LLM_CALL_TIMEOUT_SECONDS`, default 300 s
   / 5 min) prevents a single hung call from blocking the drain forever.  A
   timeout surfaces as `LLMError` with a clear, actionable message.  Behind
   that sits a **stall watchdog** (`VA_LSE_LLM_STALL_WATCHDOG_MULTIPLIER`,
   default 2×): a call whose connection died silently parks in a socket read
   that no timeout can interrupt, so at the watchdog budget the pool's raw
   sockets are force-closed — the frozen read fails as a retriable connection
   error and the retry ladder lands on a freshly built client.
5. If the grace window expires with runs still in flight, a WARNING is logged
   and the orchestrator's SIGKILL forces exit.

```bash
# Tune the drain window (default 30 s — increase for very large record sets)
VA_LSE_SHUTDOWN_GRACE_SECONDS=60 streamlit run run_app.py
# Tune the per-call timeout (default 300 s / 5 min)
VA_LSE_LLM_CALL_TIMEOUT_SECONDS=300 streamlit run run_app.py
```

Test locally with `kill -TERM <pid>` or Ctrl+C; inspect `logs/app.log` for
`phase=shutdown` WARNING lines showing `draining` → `drained` or `force_exit`.
See `ARCHITECTURE.md → Cross-cutting → Graceful shutdown` for the full design.

## Pipeline timeout and memory monitoring

Long-running Evaluate/Draft runs are protected by two backstops configured
via `app/pipeline_guard.py`:

| Guard | Default | What happens |
|---|---|---|
| **Pipeline timeout** | `VA_LSE_PIPELINE_TIMEOUT_SECONDS=1800` (30 min) | Caller receives `PipelineTimeoutError` at the deadline; cooperative cancellation stops subsequent pipeline work |
| **Memory pre-check** | `VA_LSE_MEMORY_WARN_MB=500` MB RSS | Warning logged if RSS exceeds threshold; run aborted with `MemoryError` if RSS < 200 MB |
| **Memory checkpoints** | After chunk dedup and merge | RSS logged at INFO (or WARNING if above threshold) so operators can see memory growth in structured logs |

The timeout wraps `run_evaluation` and `run_draft` in a worker thread via
`concurrent.futures.ThreadPoolExecutor`; when the deadline expires the caller
receives a `PipelineTimeoutError` without waiting for active threads to finish.
A per-run cancellation signal follows parallel digest and merge tasks. Queued
tasks are cancelled; checkpoints stop further model calls, retries, fallback
calls, pipeline phases, and progress writes. Retry backoff is interruptible,
and each model request's timeout is capped by the remaining run budget.

This is cooperative cancellation, not a hard resource cutoff. An HTTP request
already in flight (including provider-side generation or billing), a stuck
library call, or code without checkpoints may continue after the caller returns.
Late results are discarded. Deployments requiring a hard CPU/memory cutoff must
run each job in a separately terminable process or container; thread timeouts
alone cannot provide that guarantee.

Memory checks use `/proc/self/status` (Linux) or
`resource.getrusage` (macOS) and gracefully degrade on unsupported platforms.

```bash
# Tune for very large record sets (e.g. 5,000 pages)
VA_LSE_PIPELINE_TIMEOUT_SECONDS=3600 streamlit run run_app.py  # 60 min
# Raise memory warning for high-RAM servers
VA_LSE_MEMORY_WARN_MB=1024 streamlit run run_app.py
```

See `DEPLOYMENT.md` for scaling guidance. Combine these application guards with
process isolation and per-pod resource limits on shared deployments.

## Performance profiling

Enable per-phase timing breakdowns with `VA_LSE_PROFILE_RUNS=1`. After each
Evaluate or Draft run, the profiler emits p50/p95/p99 latency for every phase
and per-worker stats for parallel record digestion.

```bash
VA_LSE_PROFILE_RUNS=1 streamlit run run_app.py
# After a run, check the log:
grep 'profile evaluate' logs/app.log | tail -1
```

Example output:
```
profile evaluate total=87542ms records:review=62340ms claims=3200ms verify=8900ms
rubric=5100ms topic=3400ms revision=3200ms report=1402ms
| workers: digest: n=12 p50=4200ms p95=5800ms max=6100ms
```

See `PERFORMANCE.md` for expected latencies, benchmarks, and tuning guidance.

## Distributed tracing (OpenTelemetry)

Off by default. With `VA_LSE_TRACING=1` and the packages from
`requirements-otel.txt`, one trace covers a run end to end: the root `run:evaluate`
/ `run:draft` span, a span per pipeline phase (`records:review`, `claims`,
`verify`, `rubric`, `topic`, `revision`, `report`; `grounding`, `draft`,
`review`), and — in Pattern C — the worker that executes it, joined to the web
pod's `queue:submit` span through the job payload.

```bash
pip install -r requirements-otel.txt
VA_LSE_TRACING=1 OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 streamlit run run_app.py
```

Spans export over OTLP, which Jaeger, Grafana Tempo, Datadog, New Relic, and
Honeycomb all ingest, so the backend is an env change rather than a code change.
`GET /health → tracing` reports whether tracing is active and where spans go.

| Config | Default | Purpose |
|---|---|---|
| `VA_LSE_TRACING` | `0` | Master switch (also needs the OTel packages installed) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318` | Collector/APM intake (standard OTel variable) |
| `OTEL_SERVICE_NAME` | `va-lay-statement-evaluator` | Service name in the backend |
| `VA_LSE_TRACE_SAMPLE_RATIO` | `1.0` | Fraction of runs traced |
| `VA_LSE_TRACE_CHUNK_SPANS` | `0` | One span per record-digest chunk (high cardinality) |
| `VA_LSE_TRACE_LLM_CALLS` | `0` | One span per LLM provider call (high cardinality) |

> 🔒 Traces carry phase names, counts, sizes, model names, and the run's request
> id — never statement, observation, or record text. Attribute names that look
> like free text (including any `*_text`) are dropped by construction. Spans do
> leave the deployment, so read the PHI note in `TRACING.md` before pointing a
> production instance at a third-party backend.

See [`TRACING.md`](TRACING.md) for backend recipes (Jaeger, Tempo, Datadog, New
Relic), the span reference, and sampling guidance.

## Rate limiting (reverse proxy)

Streamlit has no built-in HTTP rate limiting. For production deployments,
configure rate limiting at the reverse proxy layer (nginx, Cloudflare, or
your load balancer) to protect the app from request floods.

| Zone | Rate | Burst | Protects |
|---|---|---|---|
| **General** | 100 req/min per IP | 20 | Page loads, static assets |
| **Actions** | 10 req/min per IP | 5 | Evaluate/Draft runs (expensive LLM calls) |
| **Uploads** | 20 req/min per IP | 5 | File uploads (CPU-bound PDF extraction) |

Health probes (`/health`, `/ready`) are **never** rate-limited — orchestrators
need them for load-balancing decisions.

```bash
# Verify rate limiting is active
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080/  # 200
# Flood test (should get 429s after burst)
for i in $(seq 1 30); do curl -s -o /dev/null -w "%{http_code} " http://localhost:8080/; done
```

See `DEPLOYMENT.md → Rate limiting` for full nginx config, Cloudflare page
rules, per-user session limits, and alerting thresholds.

## Distributed cache (VA reference data)

For multi-instance deployments, condition topics and other VA reference data
are cached in a shared backend (Upstash Redis / Vercel KV) so every Streamlit
pod serves the same data without redundant upstream fetches.  A process-local
LRU (256 entries) always runs as a fallback so single-instance deployments
need no Redis.

| Config | Default | Purpose |
|---|---|---|
| `VA_LSE_SHARED_CACHE_URL` | *(empty = local LRU only)* | Upstash REST URL (or Vercel KV endpoint) |
| `VA_LSE_SHARED_CACHE_TOKEN` | *(empty = disabled)* | Authentication token for the REST API |
| `VA_LSE_SHARED_CACHE_TIMEOUT_SECONDS` | `2` | HTTP timeout per cache call |
| `VA_LSE_SHARED_CACHE_LOCAL_MAXSIZE` | `256` | Local LRU fallback entries |

**Setup (Upstash free tier):**
1. Create a Redis database at [console.upstash.com](https://console.upstash.com/)
2. Copy the **REST URL** and **token** (HTTP API — not the `redis://` URL)
3. Set the two env vars above
4. Restart — `GET /health` reports cache backend and hit rate

```bash
# Quick verify
curl -s http://localhost:8001/health | python -c "import sys,json; d=json.load(sys.stdin); print(d.get('cache',{}))"
# Should show {backend: 'upstash_redis', is_shared: true, reachable: true, ...}
```

**How it works:** Reads check shared first, then local LRU.  Writes populate
both tiers.  If the shared backend is unreachable the local LRU absorbs
traffic transparently — the app never hangs on cache I/O.  Hit rates are
reported in the health endpoint and structured logs.

## Structured logging (diagnostics & performance traces)

Every Evaluate/Draft run mints a correlation id (`req_…`) stored in `st.session_state` and a
`ContextVar` so parallel record-digest/merge workers carry it. The id is attached to every log
record (`request_id`), appended to every user-facing error as `reference: req_…` for post-mortem
correlation, and never carries PII — logs emit only phases, timings, counts, and classifications
(prompt/response bodies, statements, observations, and record text are excluded).

- **`app/views/ops.py`** — `render_failure_detail()` puts that lookup beside the failure that quoted
  the reference (the draft, evaluate and queued-run failure paths, plus the root render boundary and
  the empty-analysis guard), remembering each answer for the session so a repainting expander does
  not re-read the run log.
- **`app/diagnostics.py`** — resolves a reference to the lines behind it, so "what happened to my run?"
  is answerable without a shell on the pod: `About → Look up a reference` takes the id (or the whole
  error message) and returns the run-log events plus the log lines, with secrets scrubbed. It reads
  two sources because one run can span two processes — a bounded in-process capture buffer installed
  by `configure_logging()` (the only source when the app is stdout-only) and the shared `runs.jsonl`
  written by workers too. Deliberately **not** an HTTP route: the health sidecar binds `0.0.0.0`
  without authentication, so a lookup there would publish log content to anything that can reach the
  port. The user's own session is the authorization.
- **`app/error_report.py`** — the one path a failure takes to become text a user reads:
  `report_failure()` logs it (with a traceback when there is one) and returns the message with
  `reference: req_…` appended, minting an id when none is active so the reference always resolves to
  the line just written. `format_error_for_user()` covers paths that already hold the run id, and
  `once=True` covers panels that repaint every rerun. A message the app could not otherwise record
  (an unreadable upload, a rejected settings change) is recorded here, and
  `tests/test_error_attribution.py` fails the build on a new bare `st.error(str(exc))`.
- **`app/logging_config.py`** — `configure_logging()` (idempotent), `JsonFormatter` (one JSON line
  per record for ELK/CloudWatch/Datadog) and `PlainFormatter` fallback, `PhaseTimer` context
  manager, and the `ContextVar` helpers. The `app` parent logger fans out to all `app.*`
  children, so existing modules need no individual setup.
- **`app/llm.py`** — every LLM call logs `phase`, `model`, `attempt`/`retries`, `duration_ms`,
  `prompt_tokens`/`completion_tokens` (or `"est"`), and `sys_chars`/`user_chars`/`out_chars`
  once; retries log at WARNING, final failures at ERROR with stack trace.
- **`app/medical_review.py`** — `records:review` start/done with `pages`/`chunks`/`facts`, per-
  worker `records:digest` with chunk label + duration, plus `records:merge`/`records:summary`
  via `PhaseTimer` so slow paths are traceable.
- **`app/evaluate.py` / `app/draft.py`** — full pipeline spans: each phase (`claims`, `verify`,
  `rubric`, `topic`, `revision`, `report` / `grounding`, `draft`, `review`) wrapped in
  `PhaseTimer`; the outer `run_evaluation`/`run_draft` wrapper logs pipeline start/done with
  `duration_ms` and routes the error via the feature-id-neutral error boundary.
- **`app/main.py`** — baseline `request_id` per session, per-run `req_…` minted on the action
  button, `evaluate`/`draft` start/done, `llm_config` validation, st.error/warning paths
  enriched with `reference: req_…`, and a root `app` error boundary.

Configure via env (see `.env.example`): `VA_LSE_LOG_LEVEL`, `VA_LSE_LOG_JSON` (JSON vs plain),
`VA_LSE_LOG_DIR`/`VA_LSE_LOG_FILE` (rotating file + stdout), `VA_LSE_LOG_MAX_BYTES` and
`VA_LSE_LOG_BACKUPS`. With `VA_LSE_LOG_DIR` unset the app still logs to stdout so platform drains
(`docker logs`, Agiloop build harness) stay useful; setting it adds a `RotatingFileHandler`.

### Troubleshooting `Drafting failed`

When the Draft tab shows `Drafting failed: ... (reference: req_...)`, keep the reference id and
look it up in the structured logs:

- **Under the error:** every failed run renders a **What happened?** expander right beneath it,
  already resolved to that reference's lines — including a queued run, whose lines were written by a
  worker in another process. Nothing to paste, nothing to look up.
- **In the app:** `About → 🔎 Look up a reference`, which resolves any id (or a whole error
  message) to its run-log events and log lines. Needs no shell on the server.
- Diagnostic log: `${VA_LSE_LOG_DIR:-stdout}/app.log`
- Audit trail: `${VA_LSE_AUDIT_LOG_DIR:-logs}/audit.log`

Typical causes now surface as distinct log categories:

- `error_kind=upstream_timeout` — upstream model timeout; retry, shorten the input, or raise
  `VA_LSE_LLM_CALL_TIMEOUT_SECONDS`
- `error_kind=upstream_error` with `retryable=true` — transient upstream/network/rate-limit style
  failure; retry after a short delay
- `error_kind=parse_error` — the model returned invalid JSON for a structured drafting step.
  `chat_json` re-asks once with a strict JSON-only nudge before giving up (skipped when the
  first response is too large to re-send — above ~25k chars — so a huge payload still fails
  fast); only a second consecutive unparseable response raises `LLMParseError` and, in the
  digest, drops that chunk as before
- `error_kind=payload_too_large` / `payload_invalid` — shorten the observations or fix malformed
  witness/claim fields before retrying
- `error_kind=config_error` — check `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL_MAIN`,
  `LLM_MODEL_FAST`, and timeout settings

Example log lookup:

```bash
grep 'req_cdaaad6d5495' logs/app.log
grep 'req_cdaaad6d5495' logs/audit.log
```

### Troubleshooting `Evaluate` results that look empty or instantaneous

A real Evaluate run over even a single page makes several LLM calls and takes minutes
(measured: ~7.5 min for the `examples/` sample), so a report that appears "instantly" is
never a fresh run. Two run-log statuses identify the cases (About → Recent run log, or
`grep req_… logs/runs.jsonl`):

- `empty` — the run completed but the model returned nothing usable (0 claims, no rubric
  scores, usually with `llm_calls=0`). The results panel shows an explicit error with the
  reference instead of a meaningless "Not scored" report. Check `LLM_MODEL_MAIN` /
  `LLM_MODEL_FAST` and the base URL at `GET {base_url}/models`, then re-run.
- `interrupted` — the browser session was torn down (widget interaction / rerun / session
  close) while the pipeline was in flight, so no report was produced. Re-run and leave the
  tab alone until it finishes.

Otherwise the panel you are looking at is the **previous** run's result, re-rendered from
session state; the caption above it names the reference (`req_…`) it belongs to, and every
new run mints a new one.

## Production hardening (Streamlit)

`.streamlit/config.toml` is committed so shared deployments cannot silently run with
Streamlit's permissive defaults. It pins:

- `server.enableXsrfProtection = true` (XSRF on form posts / uploads)
- `client.toolbarMode = "minimal"` (no fork/deploy buttons in hosted mode)
- `server.headless = true`
- `logger.level = "info"`
- `server.maxUploadSize = 50` (per-file cap; matched by `VA_LSE_MAX_UPLOAD_BYTES` in `app/config.py`)

At startup `app/main.py` emits `⚠️ Streamlit security hardening is not fully active`
if the file is missing or those keys are absent (non-blocking warning).

Environment variables cannot override these keys, despite the documentation: on
Streamlit 1.63.0 the environment is consulted only for the two options marked
"sensitive" (`server.cookieSecret`, `mapbox.token`), so an exported
`STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION` — or the documented `STREAMLIT_SERVER_PORT`
— changes nothing (measured, not assumed). A deployment therefore cannot lose the XSRF,
toolbar, or upload caps by leaking a variable into the environment, and a local
override for debugging is a `streamlit run` flag (`--server.maxUploadSize 500`), which
is applied after every config file. Note where the file is resolved *from*: Streamlit
looks in `~` and in the **working directory**, so starting the app outside the
repository root silently drops this file — which is why the startup warning reads it by
absolute path, and why the test session pins it (see [Tests](#tests)).

One failure mode is worth knowing before anyone adds a port to this file. `server.port`
cannot be set on an install Streamlit considers a *development* one — its own test is
whether the package lives under a `site-packages` directory, so a source checkout,
`pip install -e`, or a vendored/`--target` install qualifies — and it does not warn, it
raises:

```
RuntimeError: server.port does not work when global.developmentMode is true.
```

The raise comes out of `get_config_options()`, so it stops the CLI (`streamlit config
show`, `streamlit run`) and any library use before app code runs, and the *source* of the
value makes no difference: a project config, a machine config, or the documented
`--server.port` flag all trigger it. Reproduced on Streamlit 1.63.0 and 1.64.0 and
reported upstream as [streamlit/streamlit#17031](https://github.com/streamlit/streamlit/issues/17031).
This file pins no port for that reason, and `tests/test_hermetic.py` fails if one ever
appears in it. The container's `--server.port=8501` (see
[`DEPLOYMENT.md`](DEPLOYMENT.md)) is safe *only* because `requirements.lock` installs
Streamlit into a `site-packages` directory — an image that vendored the package somewhere
else would fail to start rather than ignore the flag. Locally, `--global.developmentMode
false` gets past it, as does `[global] developmentMode = false` in a config file, though
that option is hidden and it also turns off dev-mode conveniences such as `logger.level`
defaulting to `debug`. In the **test suite** it does not look like that at all: AppTest's
runner thread dies, so a run reports `KeyError: 'st.session_state has no key
"$$STREAMLIT_INTERNAL_KEY_SCRIPT_RUN_WITHOUT_ERRORS"'` or a bare `AppTest script run timed
out`, with the real cause only on stderr. `tests/hermetic.py` runs the session with the
mode pinned to the deployment's and the config files pinned to this repository's, so
neither a machine config nor an install layout can reach it (see [Tests](#tests)).

Upload limits are also enforced in Python (`app/main.py:_check_upload_limits`) so the
tight 50 MB per-file / 200 MB batch caps (`VA_LSE_MAX_UPLOAD_BYTES` /
`VA_LSE_MAX_TOTAL_UPLOAD_BYTES`, overridable via env) produce a clear in-UI message
even when `maxUploadSize` is not active; total size is capped across the batch
(largest files dropped first until it fits).

Streamlit cannot set arbitrary HTTP response headers from `config.toml`. For
production, front the app with a reverse proxy (nginx / CloudFlare / Agiloop)
that adds:

- `Content-Security-Policy` (tight `default-src 'self'` with Streamlit-allowed inline styles/scripts)
- `X-Frame-Options: SAMEORIGIN` (clickjacking guard)
- `Strict-Transport-Security` (HSTS) and `X-Content-Type-Options: nosniff`
- Rate limiting per IP and upload throttling

`.streamlit/secrets.toml` is git-ignored — it is a **runtime** secret source (the file
Streamlit Cloud's *Settings → Secrets* editor writes, read by `app/config.py` as a fallback
after the environment), never a checked-in file. See `DEPLOYMENT.md` → Pattern D.

For the orchestrator probes, see **Health checks (container orchestration)** above —
front the same `GET /health` / `GET /ready` sidecar on `VA_LSE_HEALTH_PORT` (default `8001`)
with your proxy if the stream is TLS-terminated there.

## Compatibility & migration

- **Default endpoint & models:** Perplexity's Agent API at `https://api.perplexity.ai/v1` (OpenAI Responses schema at `{base_url}/responses`, selected automatically; runs sent with `store: false`) with `perplexity/kimi-k3` for analysis and `perplexity/glm-5.3-flash` for the bulk digest passes. One Perplexity key covers both this endpoint and the Research tab.
- **Tested endpoints & models:** Perplexity Agent API (default), QwenCloud Token Plan (`qwen3.7-max`/`flash`), OpenAI (`gpt-4-turbo`/`gpt-4o-mini`), and any OpenAI-compatible proxy (Ollama via shim) — see [`COMPATIBILITY.md`](COMPATIBILITY.md) for minimum versions, model tables, and breaking-change history. The retired Router default (`https://api.perplexity.ai/router/v1`) remains a private-preview endpoint and is not recommended.
- **Switching providers:** see [`MIGRATION.md`](MIGRATION.md) (Perplexity ↔ QwenCloud ↔ OpenAI ↔ local). No code change needed — update `.env`, which overrides every default.
- **Deployed app outdated?** Check the startup warning: `GET {base_url}/models` is queried; missing `LLM_MODEL_*` values produce a non-blocking sidebar warning linking to `COMPATIBILITY.md`.

## Security notes

- **Streamlit hardening:** `.streamlit/config.toml` (committed) sets XSRF, toolbar, and `maxUploadSize`; missed config triggers a startup warning (see Production hardening above).
- **Secrets are never committed.** `.env`, `.env.local`, `.env.*.local`, and `.streamlit/secrets.toml` are git-ignored (see `SECURITY.md`). Rotate keys after any leak. On a hosted deployment without `.env`, inject secrets through the platform (Streamlit *Settings → Secrets*, K8s/Docker secret, or a cloud secret manager) — never in code or `secrets.toml` in git.
- **Pre-commit guard.** `scripts/hooks/pre-commit` rejects staged `.env` files, `*.pem`/`*.key`, and key assignments (`OPENAI_API_KEY=`, `sk-*`), and refuses two mistakes the suite would otherwise catch only in CI: a test module not wired into the hermetic harness (`tests/harness_imports.py`), and an app module that reads a Streamlit config option (`tests/streamlit_option_reads.py`). Both are the same rules the suite scans with, read from the *staged* copy, so the hook and CI cannot disagree. Install it as a link (`ln -sfn ../../scripts/hooks/pre-commit .git/hooks/pre-commit`) or with `git config core.hooksPath scripts/hooks` — not a copy, which would keep running whenever it was copied. The hook refuses the commit when the bytes that ran are not this checkout's own `scripts/hooks/pre-commit`, so a stale or borrowed install is named rather than trusted.
- Medical records stay local: they are only sent to the configured LLM endpoint. VA.gov credentials and session tokens are never written to disk, `.env`, or logs.
- **Derived PHI at rest:** the audit trail (`logs/runs.jsonl`, PII-scrubbed at write time) and batch-draft state (`outputs/batch-draft/` — resumable extracted-fact shards plus the drafted statement) are real local files. All are git-ignored and unencrypted: keep the checkout on encrypted disk, out of synced folders, and delete `outputs/batch-draft/` once a run's statement is exported. The VA.gov session profile (`~/.va_lse_va_gov_profile`) holds unencrypted session cookies — delete it to sign out and treat it as hot for up to 30 days. The downloader's failure artifacts (`va_gov_download_artifacts/`, signed-in-page HTML) are also git-ignored and are actual PHI, not derived. Inventory and rationale: [SECURITY.md §9](SECURITY.md#9-local-browser-automation-cdp-attach-and-derived-phi-at-rest).
- See [`SECURITY.md`](SECURITY.md) for full secrets management guidance (local `.env.local` overrides, CI/CD with GitHub Secrets, managed secret stores in production).
