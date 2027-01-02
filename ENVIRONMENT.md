# Environment Reference

This file lists every environment variable that the code reads, by area. Each area that reads variables also has a `.env.example` file.

`python3 scripts/check_env_docs.py` checks this file against the tracked code in two directions. CI runs it in `OSS Quality` and `ETL Quality`. Run it after you add or remove a variable.

- It fails when non-test code reads a variable that no table here names in its first column and the area's `.env.example` does not list. It reads Python (`os.getenv`, `os.environ` and its aliases, `dg.EnvVar`), JavaScript and TypeScript (`import.meta.env`, `process.env`), shell scripts (an upper-case `$NAME` that the script does not set itself, or sets only as a default from itself, such as `NAME=${NAME:-x}`) and Dockerfile `ARG` lines without a default.
- It fails when a name in a table's first column is read by nothing in the repo (source, tests, shell scripts, Dockerfiles or workflow `env:` keys). A short list in the script names the variables that only an outside image reads.
- It does not see names built at run time, names read from a list of names, or workflow secrets. The script's docstring lists the full rules.

Columns:

- **Default**: the value the code uses when the variable is unset. "none" means the feature is off or the call fails until you set it.
- **Secret**: "yes" means the value is a credential. Never commit it.
- **Access**: `public` means an outside contributor can set it with no private access. `maintainer` means it needs private infrastructure (the main MariaDB dataset, Zitadel, Resend, R2, Fly).

Platform variables need no entry: `PORT`, `NODE_ENV`, `TZ`, Vite's `DEV` / `PROD` / `MODE` / `SSR` / `BASE_URL`, and the `FLY_*` and `SLURM_*` variables. The backend reads `FLY_APP_NAME` and `FLY_REGION` to detect that it runs on Fly. On Fly, session cookies default to `Secure` and Swagger UI defaults to off.

## Backend

The backend loads `backend/.env` when it starts.

### Local work and access

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `SKIP_MAIN_DB_REFLECTION` | `1` skips reflection of the main MariaDB schema. Use it for tests and for work without the dataset. | unset (reflect) | no | public |
| `ENABLE_MAIN_DB_REFLECTION` | `0` also turns off main DB reflection. | `1` | no | public |
| `EXPOSE_SWAGGER_UI` | `1` or `0` forces Swagger UI on or off. | on locally, off on Fly | no | public |
| `PUBLIC_API_BASE_URL` | Base URL of this API, used in links and as the MCP base URL fallback. | none | no | public |
| `PUBLIC_FRONTEND_BASE_URL` | Base URL of the web app, used in redirects, emails and the links in MCP results. | none | no | public |
| `CORS_ORIGINS` | Comma-separated extra CORS origins. `*` is rejected. The production origins stay allowed. Local origins are allowed by default, except on Fly. | built-in list | no | public |
| `MAX_CONTENT_LENGTH_BYTES` | Largest request body. | `1048576` (1 MiB) | no | public |
| `FLASK_DEBUG` | `1`, `true` or `yes` runs `python -m backend.app` in debug mode. | off | no | public |
| `AUTH_MODE` | `mock` uses the mock auth store, only when the app runs in debug mode. | unset | no | public |
| `AUTH_SESSION_TRANSPORT` | `cookie` or `bearer`. `bearer` is the simple choice for local work. | `cookie` | no | public |
| `SESSION_COOKIE_SAMESITE` | `lax`, `strict` or `none`. `none` needs `SESSION_COOKIE_SECURE=1`. | `lax` | no | public |
| `SESSION_COOKIE_SECURE` | `1` or `0` forces the `Secure` cookie flag. | on only on Fly | no | public |

### Databases

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `MARIADB_USER`, `MARIADB_PASSWORD`, `MARIADB_HOST`, `MARIADB_DATABASE` | Main MariaDB connection. | none | password: yes | maintainer |
| `MARIADB_PORT` | Main MariaDB port, read by the backend when `MAIN_DATABASE_URI` is unset and by `backend/scripts/transaction_charts_run.py`. | `3306` | no | maintainer |
| `MAIN_DATABASE_URI` | Full main DB URI. When set, it wins over `MARIADB_*`. | none | yes | maintainer |
| `MAIN_DB_SCHEMA` | Schema name of the main dataset. | `pdx` | no | maintainer |
| `AUTH_DATABASE_URI` | Auth database URI. | local SQLite file `backend/auth_dev.sqlite` | yes | public |
| `DATABASE_URL` | Auth database URI, read when `AUTH_DATABASE_URI` is unset. | none | yes | maintainer |

### Caches and tuning

All values are seconds unless the name says otherwise.

| Variable | Purpose | Default |
|---|---|---|
| `AGREEMENTS_SUMMARY_TTL_SECONDS` | Agreements summary cache and `Cache-Control` age. | `60` |
| `FILTER_OPTIONS_TTL_SECONDS` | `/v1/filter-options` cache. | `21600` |
| `TAXONOMY_TTL_SECONDS` | Taxonomy cache and route `Cache-Control` age. | `21600` |
| `COUNSEL_TTL_SECONDS` | Counsel list cache. | `21600` |
| `NAICS_TTL_SECONDS` | NAICS list cache. | `21600` |
| `DUMPS_CACHE_TTL_SECONDS` | Bulk dump list cache. | `300` |
| `DUMPS_MANIFEST_CACHE_TTL_SECONDS` | Bulk dump manifest cache. | `1800` |
| `DUMP_VERSION_CACHE_TTL_SECONDS` | Verified API version cache, capped at 30 seconds before restores. | `30` |
| `DUMP_VERSION_FAILURE_TTL_SECONDS` | Back-off limit for the version cache, including failed reads. | `30` |
| `CHANGELOG_CACHE_TTL_SECONDS` | `/v1/changelog` cache. | `300` |
| `CHANGELOG_JSON_URL` | Source of the changelog that the MCP capabilities tool reads. | the public `dumps/changelog.json` URL |
| `MCP_CHANGELOG_FETCH` | `0` turns off that fetch. The tests set `0`. | `1` |
| `SEARCH_COUNT_CACHE_TTL_SECONDS` | Exact search-count cache. | `120` |
| `SEARCH_COUNT_CACHE_MAX_KEYS` | Size limit of that cache. | `10000` |
| `FULLTEXT_SEARCH_SLOTS` | Number of text searches that can run at the same time on the server. The production database's memory is sized for 1 (`db/fly.toml`). | `1` |
| `FULLTEXT_SLOT_WAIT_SECONDS` | How long a text search waits for a free slot. | `8` |
| `RATE_LIMIT_MAX_KEYS` | Size limit of the rate-limit state. | `50000` |
| `RATE_LIMIT_PRUNE_INTERVAL_SECONDS` | How often the rate-limit state is pruned. | `30` |
| `ACCOUNT_LOGIN_STATE_MAX_KEYS` | Size limit of the per-account login state. | `50000` |
| `API_KEY_LAST_USED_TOUCH_SECONDS` | Least time between two "last used" writes for one API key. | `300` |
| `API_KEY_LAST_USED_MAX_KEYS` | Size limit of that state. | `50000` |
| `USAGE_SAMPLE_RATE_2XX`, `USAGE_SAMPLE_RATE_3XX` | Share of 2xx and 3xx requests that are logged. | `1.0` |
| `API_REQUEST_EVENTS_RETENTION_DAYS` | Days to keep raw request events. `0` turns off pruning. | `180` |
| `USAGE_LOG_BUFFER_ENABLED` | `0` writes usage events one at a time. | `1` |
| `USAGE_LOG_BUFFER_FLUSH_SECONDS` | Usage buffer flush interval. | `1` |
| `USAGE_LOG_BUFFER_MAX_EVENTS` | Usage buffer size. | `200` |
| `ASYNC_SIDE_EFFECTS_ENABLED` | `0` runs side effects (emails, usage writes) in the request. | `1` |
| `ASYNC_SIDE_EFFECTS_MAX_QUEUE` | Queue size of the side-effect runner. | `100` |

None of these are secrets. All are `public`.

### Transaction structure charts

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `TRANSACTION_CHARTS_ENABLED` | `1` registers the chart routes. | off | no | public |
| `TRANSACTION_CHARTS_SOURCE` | `dir` (files) or `table` (main DB table). | unset (no charts) | no | public |
| `TRANSACTION_CHARTS_DIR` | Folder of `<agreement_uuid>.json` files when the source is `dir`. | none | no | public |
| `TRANSACTION_CHARTS_ENV_FILE` | Env file that `backend/scripts/transaction_charts_run.py` loads. | `backend/.env` | no | maintainer |

### MCP server and MCP OAuth

See `backend/MCP.md` for how these fit together. Website sign-in through Zitadel also reads `MCP_OIDC_ISSUER`, `MCP_OIDC_AUDIENCE`, `MCP_OIDC_AUTHORIZATION_ENDPOINT`, `MCP_OIDC_TOKEN_ENDPOINT` and the `MCP_ZITADEL_*` client settings (`backend/routes/auth/zitadel_config.py`). Production needs them even if no external MCP token is used; sign-in breaks without them.

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `MCP_PUBLIC_BASE_URL` | Public base URL of the MCP server. | `PUBLIC_API_BASE_URL`, else `http://localhost:5000` | no | public |
| `MCP_RESOURCE_URL` | OAuth protected-resource URL. | `{MCP_PUBLIC_BASE_URL}/mcp` | no | public |
| `MCP_SERVER_NAME` | Server name in `initialize`. | `pandects-mcp` | no | public |
| `MCP_SERVER_VERSION` | Server version in `initialize`. | `0.1.0` | no | public |
| `MCP_PROTOCOL_VERSION` | MCP protocol version. | `2025-06-18` | no | public |
| `MCP_SUPPORTED_SCOPES` | Comma-separated scopes in the resource metadata. | the four Pandects scopes | no | public |
| `MCP_OAUTH_ISSUER` | Issuer of the built-in OAuth server. | `{PUBLIC_API_BASE_URL}/v1/auth/oauth` | no | public |
| `MCP_OAUTH_ACCESS_TOKEN_TTL_SECONDS` | Access token life (at least 60). | `600` | no | public |
| `MCP_OAUTH_AUTHORIZATION_CODE_TTL_SECONDS` | Authorization code life (at least 60). | `180` | no | public |
| `MCP_OAUTH_REFRESH_TOKEN_TTL_SECONDS` | Refresh token life (at least 300). | `2592000` (30 days) | no | public |
| `MCP_IDENTITY_PROVIDER` | External token checker: `oidc` or `zitadel`. | `oidc` | no | maintainer |
| `MCP_OIDC_ISSUER` | Issuer of external access tokens and of Zitadel website sign-in. Linked identities are stored under this issuer. | none | no | maintainer |
| `MCP_OIDC_AUDIENCE` | Comma-separated audiences that external and website sign-in tokens must carry. | none | no | maintainer |
| `MCP_OIDC_DISCOVERY_URL` | OIDC discovery document. | `{MCP_OIDC_ISSUER}/.well-known/openid-configuration` | no | maintainer |
| `MCP_OIDC_JWKS_URL` | JWKS URL. Overrides discovery. | from discovery | no | maintainer |
| `MCP_OIDC_SIGNING_ALGORITHMS` | Comma-separated JWT algorithms. | RS256, RS384, RS512 and others in code | no | maintainer |
| `MCP_OIDC_INTROSPECTION_ENDPOINT` | Token introspection URL (`zitadel` provider). | from discovery | no | maintainer |
| `MCP_OIDC_INTROSPECTION_CLIENT_ID` | Introspection client id. | none | no | maintainer |
| `MCP_OIDC_INTROSPECTION_CLIENT_SECRET` | Introspection client secret. | none | yes | maintainer |
| `MCP_OIDC_AUTHORIZATION_ENDPOINT`, `MCP_OIDC_TOKEN_ENDPOINT` | Zitadel authorize and token URLs for website sign-in and account linking. | `{MCP_OIDC_ISSUER}/oauth/v2/authorize` and `/oauth/v2/token` | no | maintainer |
| `MCP_ZITADEL_CLIENT_ID` | Zitadel client for website sign-in and account linking. | none | no | maintainer |
| `MCP_ZITADEL_REDIRECT_URI`, `MCP_ZITADEL_SCOPES`, `MCP_ZITADEL_AUDIENCE`, `MCP_ZITADEL_RESOURCE` | Request settings for website sign-in and account linking. `AUTH_ZITADEL_REDIRECT_URI` overrides the redirect for website sign-in. | derived in `backend/routes/auth/zitadel_config.py` | no | maintainer |
| `MCP_ZITADEL_ROLE_SCOPE_MAP` | Comma-separated `role=scope` pairs that map Zitadel roles to scopes. | none | no | maintainer |
| `OPENAI_APPS_CHALLENGE_TOKEN` | Domain-verification token served at `/.well-known/openai-apps-challenge`. The path answers 404 while unset. | none | no | maintainer |

### Website auth, email and other services

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `AUTH_SECRET_KEY` | Signs session tokens and cookies. Auth routes answer 503 without it. | none | yes | public (any local value) |
| `AUTH_ZITADEL_REDIRECT_URI` | Website sign-in callback. | `{PUBLIC_FRONTEND_BASE_URL}/auth/zitadel/callback` | no | maintainer |
| `AUTH_ZITADEL_GOOGLE_IDP_HINT` | Sends "Continue with Google" straight to the Google IdP in Zitadel. | none | no | maintainer |
| `AUTH_ZITADEL_GOOGLE_IDP_ID` | Google IdP id. | `AUTH_ZITADEL_GOOGLE_IDP_HINT` | no | maintainer |
| `AUTH_ZITADEL_API_TOKEN` | Static Zitadel API token. Its service account needs the same rights as the key below. | none | yes | maintainer |
| `AUTH_ZITADEL_API_CLIENT_ID`, `AUTH_ZITADEL_API_KEY_ID`, `AUTH_ZITADEL_API_PRIVATE_KEY` | Service-app key that mints the Zitadel API token. The service account must create, change and delete users in the organization that holds them, and check passwords (`user.write`, `user.delete`, `session.write`). One role may not give all of these: `IAM_LOGIN_CLIENT` cannot delete users, so add `IAM_USER_MANAGER` or `ORG_USER_MANAGER` to it, not in its place. Sign-up for an unverified account, the emailed link on another device and account deletion delete Zitadel users. A refusal is logged as `zitadel_user_delete_refused`. | none | private key: yes | maintainer |
| `AUTH_ZITADEL_DEFAULT_ROLE_KEYS` | Comma-separated roles given to new users. | none | no | maintainer |
| `AUTH_ZITADEL_PROJECT_ID` | Zitadel project id. Some Zitadel routes answer 503 without it. | none | no | maintainer |
| `AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY` | Checks the `Zitadel-Signature` header on the email webhook. | none | yes | maintainer |
| `AUTH_ZITADEL_NOTIFICATION_MAX_AGE_SECONDS` | Oldest webhook call that is accepted. | `300` | no | maintainer |
| `RESEND_API_KEY` | Resend email API key. | none (no email) | yes | maintainer |
| `RESEND_FROM_EMAIL`, `RESEND_FROM_NAME` | Sender address and name. | name: `Pandects` | no | maintainer |
| `ADMIN_NOTIFICATION_EMAIL` | Recipient of sign-up and issue-report emails. | an address in code | no | maintainer |
| `TURNSTILE_ENABLED` | Cloudflare Turnstile check. `1` turns it on and `0` turns it off everywhere. When unset, it is off locally; on Fly it is on when both keys are set, and the guarded endpoints answer 503 when a key is missing. | off locally, required on Fly | no | maintainer |
| `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET_KEY` | Turnstile keys. | none | secret key: yes | maintainer |
| `LEAKED_PASSWORD_CHECK_ENABLED` | Refuses a new password that Have I Been Pwned lists as leaked. Sends the first five characters of the password's SHA-1 hash to `api.pwnedpasswords.com`. `1` turns it on and `0` turns it off everywhere. | on on Fly, off elsewhere | no | maintainer |
| `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | Cloudflare R2 read access for the dump list and manifests. | none | yes | maintainer |

### Test switches

| Variable | Purpose |
|---|---|
| `MCP_ENABLE_LIVE_TRANSPORT_TESTS` | `1` makes the live MCP transport tests in `backend/tests/test_mcp.py` fail instead of skip when they cannot start. CI sets it. |

## Frontend

Vite reads `VITE_*` values at build time from `frontend/.env.local` or the shell. The production build gets its values from `[build.args]` in `frontend/fly.toml`.

| Variable | Purpose | Default | Access |
|---|---|---|---|
| `VITE_API_BASE_URL` | API base URL. | `http://localhost:5113` in dev, the production API in a production build, `/api` through `npm run dev:https` | public |
| `VITE_AUTH_SESSION_TRANSPORT` | `cookie` or `bearer`. | `cookie` | public |
| `VITE_DISABLE_ANALYTICS` | `1` turns off Google Analytics and first-party telemetry. | off | public |
| `VITE_GA_MEASUREMENT_ID` | Google Analytics id. | the site's id in code | public |
| `VITE_GA_DEBUG_MODE` | `1` sends GA events with `debug_mode`. | off | public |
| `VITE_TRANSACTION_CHARTS` | `1` shows transaction structure charts. | off | public |
| `VITE_DISABLE_PANDA_EASTER_EGG` | `1` turns off the easter egg. | off | public |
| `VITE_PANDA_END_STYLE` | Easter egg end style. | default style | public |
| `VITE_DEV_HOST` | Dev server host. | `localhost` | public |
| `VITE_DEV_HTTPS_CERT`, `VITE_DEV_HTTPS_KEY` | TLS files for `npm run dev:https`. | generated with OpenSSL | public |
| `PUBLIC_ORIGIN` | Site origin for the sitemap and the prerendered pages' SEO tags, at build time. | `https://pandects.org` | public |

No frontend value is a secret: every `VITE_*` value ships to the browser.

## ETL

ETL work needs private data. Most variables are `maintainer`.

| Variable | Purpose | Default | Secret |
|---|---|---|---|
| `MARIADB_USER`, `MARIADB_PASSWORD`, `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_DATABASE` | Main MariaDB connection for Dagster resources and tools. | port `3306` in some tools; none elsewhere | password: yes |
| `ETL_ALLOWED_DB_HOSTS` | Comma-separated database hosts that `DBResource` may connect to besides `localhost`, `127.0.0.1` and `::1` (`etl/src/etl/defs/resources.py`). Any other `MARIADB_HOST` stops the run with an error before it connects. Names that end in `.flycast` or `.internal` are always refused, even when listed. Each engine logs its `host:port/database` once. | empty (local hosts only) | no |
| `SEC_CONTACT_EMAIL` | Contact email sent in the User-Agent of every SEC EDGAR request, as `Pandects <email>` (`etl/src/etl/utils/sec_utils.py`). Required by staging, pre-processing, `etl.agent` review fetches, `backfill_auto_verify_edgar`, `staging_cli` and `create_agreement_data`. Dagster, `etl.agent` and `backfill_auto_verify_edgar` read it from `etl/.env`; `staging_cli` and `create_agreement_data` do not load that file, so export it in the shell for them. A missing, blank or malformed value stops the step with an error before any request is sent. | none | no |
| `PANDECTS_ALLOW_BILLED_PROVIDERS` | `1` lets ETL code build OpenAI, Anthropic, Voyage and DeepSeek clients (`etl/src/etl/utils/billed.py`). Off by default: a billed step then stops with an error before any request. For code outside a Dagster run (scripts, the agent commands); set it for one command and never in a `.env` file. Inside a Dagster run it is ignored: the `allow_billed_providers` field of the `pipeline_config` resource decides. Set either one only with the owner's go-ahead for the spend. | off | no |
| `OPENAI_API_KEY` | OpenAI calls (AI repair, XML verify, transaction metadata). Billed. Used only when billed providers are on. | none | yes |
| `VOYAGE_API_KEY` | Voyage embeddings. Billed. Used only when billed providers are on. | none | yes |
| `ANTHROPIC_API_KEY` | Read by `etl.utils.billed.anthropic_client`. No ETL step uses it today. Billed. Used only when billed providers are on. | none | yes |
| `TYPESAFE_API_KEY` | TypeSafe page judgments in the page classifier. Billed. | none | yes |
| `TYPESAFE_JUDGMENT_CACHE_PATH` | A JSONL file where page classification keeps each TypeSafe judgment it paid for. With it set, a second classification of the same page text costs nothing. Use an absolute path, and keep the file outside the repository. | none (no cache) | no |
| `DEEPSEEK_API_KEY` | Read by `etl.utils.billed.deepseek_client`. No ETL step uses it today. Billed. Used only when billed providers are on. | none | yes |
| `PANDECTS_NER_ROOT`, `PANDECTS_REPO_ROOT` | Root of the NER folder (configs, data, eval metrics, logs, model files) in `etl/src/etl/models/ner/paths.py`. `PANDECTS_REPO_ROOT` is the older name; `PANDECTS_NER_ROOT` wins when both are set. | found from the file location | no |
| `PANDECTS_ETL_ENV_FILE` | Path of the `etl/.env` that the `python -m etl.agent` commands read when `--env-file` is not given. A git worktree has no `etl/.env`, so a command run from one names the main checkout's file. | `etl/.env` beside the code | no |
| `SKIP_MAIN_DB_REFLECTION` | Set to `1` when ETL tools import backend modules. | unset | no |
| `MNA_SCRATCH_ROOT` | Cluster scratch folder that holds `mna/ner/` and `overlays/mna.ext3`, for the NER training jobs (`etl/src/etl/models/ner/run-ner*.sbatch`). Pass it on the `sbatch` command line together with `--account`; see "HPC" in `etl/src/etl/models/ner/README.md`. A job without it stops at once with an error. | none | no |
| `DATA_PATH`, `SPLIT_VERSION`, `GIT_COMMIT`, `FINAL_FLAGS`, `FROZEN_CONFIG_PATH`, `SEED`, `NUM_WORKERS` | Overrides for the NER training jobs (`etl/src/etl/models/ner/run-ner*.sbatch`). | set at the top of the script | no |

Test switch: `REGEN_READER_CONTRACT=1` rewrites the expected fixture of `etl/tests/test_reader_offset_contract.py`.

## Bulk

`bulk/push_to_r2.sh` loads the `MARIADB_*` values from `backend/.env` and reads only `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` from `bulk/.env`. `bulk/restore_from_r2.py` and `bulk/schema_docs/generate_schema_docs.py` read the same names from the environment. All bulk work is `maintainer`.

| Variable | Purpose | Default | Secret |
|---|---|---|---|
| `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_USER`, `MARIADB_PASSWORD` | Source or target database. For `restore_prod.sh`, `MARIADB_PASSWORD` is a secret on the `pandects-bulk` app, not a shell value. | port `3306` | password: yes |
| `MARIADB_DATABASE` | Database name. `push_to_r2.sh` requires it; its `pdx` fallback comes after that check. `restore_prod.sh` passes `pdx` to the restore machine. | none | no |
| `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | Cloudflare R2 credentials for publishing and updating the serving marker on the maintainer machine. The restore machine uses read access. | none | yes |
| `MYDUMPER_THREADS`, `MYDUMPER_ROWS` | Dump tuning in `push_to_r2.sh`. | `6` and `100000` | no |
| `EXPECTED_PUBLIC_SHA256` | Public dump hash pinned by the production restore preflight. | unset outside production restore | no |
| `MYLOADER_THREADS` | Restore tuning. | `2` in `restore_from_r2.py`, `4` in `restore_prod.sh` | no |
| `BULK_ARTIFACT_ROOT` | Folder for the dump files of `push_to_r2.sh` (several GB). | `/tmp/db_sync_artifacts` | no |
| `DB_APP`, `BULK_APP` | Fly app names in `restore_prod.sh`. | `pandects-db`, `pandects-bulk` | no |
| `RESTORE_VM_SIZE`, `RESTORE_VM_MEMORY`, `BULK_VM_SIZE` | Machine sizes during a restore in `restore_prod.sh`. | `performance-2x`, `4096`, `performance-2x` | no |
| `RESTORE_TIMEOUT_SECS`, `DB_READY_TIMEOUT_SECS` | Timeouts in `restore_prod.sh`. | `28800`, `600` | no |

## Emails

| Variable | Purpose | Secret |
|---|---|---|
| `RESEND_API_KEY` | Template sync with Resend (`emails/scripts/sync-template.ts`). Local template preview needs nothing. | yes |
| `npm_config_template_id` | Template id when the script gets no `--template-id` argument. | no |

## DB

`db/` holds the Fly deployment of the main MariaDB. See `db/.env.example`. Only the maintainer uses it.

| Variable | Purpose | Secret |
|---|---|---|
| `MARIADB_ROOT_PASSWORD`, `MARIADB_PASSWORD` | Database passwords, set as Fly secrets on the `pandects-db` app. | yes |

## Docs

The docs site (`docs/`) reads no environment variables of its own.
