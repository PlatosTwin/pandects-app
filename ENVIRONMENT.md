# Environment Reference

This file lists every environment variable that the code reads, by area. Each area that reads variables also has a `.env.example` file.

`python3 scripts/check_env_docs.py` scans the tracked source and fails when the code reads a variable that this file and the area's `.env.example` do not name. Run it after you add a variable.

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
| `TEMPORARY_ACCESS_LOCKDOWN` | When on, new sign-ups are blocked and the data API serves only accounts created before the current day. Set `0` for local work. The test suite sets `0`. | `1` (on) | no | public |
| `EXPOSE_SWAGGER_UI` | `1` or `0` forces Swagger UI on or off. | on locally, off on Fly | no | public |
| `PUBLIC_API_BASE_URL` | Base URL of this API, used in links and as the MCP base URL fallback. | none | no | public |
| `PUBLIC_FRONTEND_BASE_URL` | Base URL of the web app, used in redirects and emails. | none | no | public |
| `CORS_ORIGINS` | Comma-separated extra CORS origins. `*` is rejected. The production origins stay allowed. | built-in list | no | public |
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
| `MARIADB_PORT` | Main MariaDB port, read by `backend/scripts/transaction_charts_run.py`. | `3306` | no | maintainer |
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
| `DUMP_VERSION_CACHE_TTL_SECONDS` | Active dump version cache. | `3600` |
| `DUMP_VERSION_FAILURE_TTL_SECONDS` | Back-off after a failed dump version fetch. | `120` |
| `CHANGELOG_CACHE_TTL_SECONDS` | `/v1/changelog` cache. | `300` |
| `CHANGELOG_JSON_URL` | Source of the changelog that the MCP capabilities tool reads. | the public `dumps/changelog.json` URL |
| `MCP_CHANGELOG_FETCH` | `0` turns off that fetch. The tests set `0`. | `1` |
| `SEARCH_COUNT_CACHE_TTL_SECONDS` | Exact search-count cache. | `120` |
| `SEARCH_COUNT_CACHE_MAX_KEYS` | Size limit of that cache. | `10000` |
| `SEARCH_EXPLAIN_ESTIMATE_ENABLED` | `0` turns off planner-based count estimates. | `1` |
| `FULLTEXT_SEARCH_SLOTS` | Number of text searches that can run at the same time on the server. | `2` |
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

See `backend/MCP.md` for how these fit together.

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `MCP_PUBLIC_BASE_URL` | Public base URL of the MCP server. | `PUBLIC_API_BASE_URL`, else `http://localhost:5000` | no | public |
| `MCP_RESOURCE_URL` | OAuth protected-resource URL. | `{MCP_PUBLIC_BASE_URL}/mcp` | no | public |
| `MCP_SERVER_NAME` | Server name in `initialize`. | `pandects-mcp` | no | public |
| `MCP_SERVER_VERSION` | Server version in `initialize`. | `0.1.0` | no | public |
| `MCP_PROTOCOL_VERSION` | MCP protocol version. | `2025-11-05` | no | public |
| `MCP_SUPPORTED_SCOPES` | Comma-separated scopes in the resource metadata. | the four Pandects scopes | no | public |
| `MCP_OAUTH_ISSUER` | Issuer of the built-in OAuth server. | `{PUBLIC_API_BASE_URL}/v1/auth/oauth` | no | public |
| `MCP_OAUTH_ACCESS_TOKEN_TTL_SECONDS` | Access token life (at least 60). | `600` | no | public |
| `MCP_OAUTH_AUTHORIZATION_CODE_TTL_SECONDS` | Authorization code life (at least 60). | `180` | no | public |
| `MCP_OAUTH_REFRESH_TOKEN_TTL_SECONDS` | Refresh token life (at least 300). | `2592000` (30 days) | no | public |
| `MCP_IDENTITY_PROVIDER` | External token checker: `oidc` or `zitadel`. | `oidc` | no | maintainer |
| `MCP_OIDC_ISSUER` | Issuer of external access tokens. | none | no | maintainer |
| `MCP_OIDC_AUDIENCE` | Comma-separated audiences that external tokens must carry. | none | no | maintainer |
| `MCP_OIDC_DISCOVERY_URL` | OIDC discovery document. | `{MCP_OIDC_ISSUER}/.well-known/openid-configuration` | no | maintainer |
| `MCP_OIDC_JWKS_URL` | JWKS URL. Overrides discovery. | from discovery | no | maintainer |
| `MCP_OIDC_SIGNING_ALGORITHMS` | Comma-separated JWT algorithms. | RS256, RS384, RS512 and others in code | no | maintainer |
| `MCP_OIDC_INTROSPECTION_ENDPOINT` | Token introspection URL (`zitadel` provider). | from discovery | no | maintainer |
| `MCP_OIDC_INTROSPECTION_CLIENT_ID` | Introspection client id. | none | no | maintainer |
| `MCP_OIDC_INTROSPECTION_CLIENT_SECRET` | Introspection client secret. | none | yes | maintainer |
| `MCP_OIDC_AUTHORIZATION_ENDPOINT`, `MCP_OIDC_TOKEN_ENDPOINT` | Zitadel authorize and token URLs for account linking. | `{MCP_OIDC_ISSUER}/oauth/v2/authorize` and `/oauth/v2/token` | no | maintainer |
| `MCP_ZITADEL_CLIENT_ID` | Zitadel client for account linking. | none | no | maintainer |
| `MCP_ZITADEL_REDIRECT_URI`, `MCP_ZITADEL_SCOPES`, `MCP_ZITADEL_AUDIENCE`, `MCP_ZITADEL_RESOURCE` | Account-linking request settings. | derived in `backend/routes/auth/zitadel_config.py` | no | maintainer |
| `MCP_ZITADEL_ROLE_SCOPE_MAP` | Comma-separated `role=scope` pairs that map Zitadel roles to scopes. | none | no | maintainer |
| `OPENAI_APPS_CHALLENGE_TOKEN` | Domain-verification token served at `/.well-known/openai-apps-challenge`. The path answers 404 while unset. | none | no | maintainer |

### Website auth, email and other services

| Variable | Purpose | Default | Secret | Access |
|---|---|---|---|---|
| `AUTH_SECRET_KEY` | Signs session tokens and cookies. Auth routes answer 503 without it. | none | yes | public (any local value) |
| `AUTH_ZITADEL_REDIRECT_URI` | Website sign-in callback. | `{PUBLIC_FRONTEND_BASE_URL}/auth/zitadel/callback` | no | maintainer |
| `AUTH_ZITADEL_GOOGLE_IDP_HINT` | Sends "Continue with Google" straight to the Google IdP in Zitadel. | none | no | maintainer |
| `AUTH_ZITADEL_GOOGLE_IDP_ID` | Google IdP id. | `AUTH_ZITADEL_GOOGLE_IDP_HINT` | no | maintainer |
| `AUTH_ZITADEL_API_TOKEN` | Static Zitadel API token. | none | yes | maintainer |
| `AUTH_ZITADEL_API_CLIENT_ID`, `AUTH_ZITADEL_API_KEY_ID`, `AUTH_ZITADEL_API_PRIVATE_KEY` | Service-app key that mints the Zitadel API token. | none | private key: yes | maintainer |
| `AUTH_ZITADEL_DEFAULT_ROLE_KEYS` | Comma-separated roles given to new users. | none | no | maintainer |
| `AUTH_ZITADEL_PROJECT_ID` | Zitadel project id. Some Zitadel routes answer 503 without it. | none | no | maintainer |
| `AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY` | Checks the `Zitadel-Signature` header on the email webhook. | none | yes | maintainer |
| `AUTH_ZITADEL_NOTIFICATION_MAX_AGE_SECONDS` | Oldest webhook call that is accepted. | `300` | no | maintainer |
| `RESEND_API_KEY` | Resend email API key. | none (no email) | yes | maintainer |
| `RESEND_FROM_EMAIL`, `RESEND_FROM_NAME` | Sender address and name. | name: `Pandects` | no | maintainer |
| `ADMIN_NOTIFICATION_EMAIL` | Recipient of sign-up and issue-report emails. | an address in code | no | maintainer |
| `TURNSTILE_ENABLED` | `1` turns on the Cloudflare Turnstile check. | off | no | maintainer |
| `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET_KEY` | Turnstile keys. | none | secret key: yes | maintainer |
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
| `VITE_DISABLE_ACCESS_GATE` | `1` turns off the access gate. Works only in a dev build. | off | public |
| `VITE_DISABLE_ANALYTICS` | `1` turns off Google Analytics and first-party telemetry. | off | public |
| `VITE_GA_MEASUREMENT_ID` | Google Analytics id. | the site's id in code | public |
| `VITE_GA_DEBUG_MODE` | `1` sends GA events with `debug_mode`. | off | public |
| `VITE_SMART_READER` | `1` turns on the smart reader for everyone in a production build. It is always on in dev. | off | public |
| `VITE_TRANSACTION_CHARTS` | `1` shows transaction structure charts. | off | public |
| `VITE_DISABLE_PANDA_EASTER_EGG` | `1` turns off the easter egg. | off | public |
| `VITE_PANDA_END_STYLE` | Easter egg end style. | default style | public |
| `VITE_DEV_HOST` | Dev server host. | `localhost` | public |
| `VITE_DEV_HTTPS_CERT`, `VITE_DEV_HTTPS_KEY` | TLS files for `npm run dev:https`. | generated with OpenSSL | public |
| `VITE_ZITADEL_AUTHORITY`, `VITE_ZITADEL_CLIENT_ID` | Zitadel website sign-in. Sign-in through Zitadel is off when either is unset. | none | maintainer |
| `VITE_ZITADEL_REDIRECT_URI`, `VITE_ZITADEL_SCOPES`, `VITE_ZITADEL_RESOURCE`, `VITE_ZITADEL_AUDIENCE`, `VITE_ZITADEL_AUTHORIZATION_ENDPOINT`, `VITE_ZITADEL_TOKEN_ENDPOINT` | Optional Zitadel request settings. | defaults in `frontend/client/lib/zitadel-link.ts` | maintainer |
| `PUBLIC_ORIGIN` | Site origin for the sitemap, prerendered pages and the Node server's SEO tags. | `https://pandects.org` | public |
| `PUBLIC_DOCS_URL` | Docs site URL for the Node server. | `https://docs.pandects.org` | public |

No frontend value is a secret: every `VITE_*` value ships to the browser.

## ETL

ETL work needs private data. Most variables are `maintainer`.

| Variable | Purpose | Default | Secret |
|---|---|---|---|
| `MARIADB_USER`, `MARIADB_PASSWORD`, `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_DATABASE` | Main MariaDB connection for Dagster resources and tools. | port `3306` in some tools; none elsewhere | password: yes |
| `OPENAI_API_KEY` | OpenAI calls (AI repair, XML verify, taxonomy, transaction metadata, tax module). Billed. | none | yes |
| `VOYAGE_API_KEY` | Voyage embeddings. Billed. | none | yes |
| `TYPESAFE_API_KEY` | TypeSafe page judgments in the page classifier. Billed. | none | yes |
| `DEEPSEEK_API_KEY` | Taxonomy experiment scripts under `etl/src/etl/models/taxonomy/deepseek/`. Billed. | none | yes |
| `ETL_HTML_FORMATTER_MODE` | `legacy` or `rendered` HTML-to-text mode in pre-processing. | `legacy` | no |
| `CHROME_BIN` | Chrome binary for the `rendered` mode. | the macOS Chrome path | no |
| `PANDECTS_REPO_ROOT` | Repo root for NER model paths. | found from the file location | no |
| `PAGE_CLASSIFIER_XGB_*` | Training settings of the XGBoost page classifier in `etl/src/etl/models/page_classifier/classifier_xgb.py` (trials, boost rounds, early stopping, mode and the `MOE_*` settings). See that file for each default. | in code | no |
| `SKIP_MAIN_DB_REFLECTION` | Set to `1` when ETL tools import backend modules. | unset | no |

Test switch: `REGEN_READER_CONTRACT=1` rewrites the expected fixture of `etl/tests/test_reader_offset_contract.py`.

## Bulk

`bulk/push_to_r2.sh` loads the `MARIADB_*` values from `backend/.env` and reads only `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` from `bulk/.env`. `bulk/restore_from_r2.py` and `bulk/schema_docs/generate_schema_docs.py` read the same names from the environment. All bulk work is `maintainer`.

| Variable | Purpose | Default | Secret |
|---|---|---|---|
| `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_USER`, `MARIADB_PASSWORD`, `MARIADB_DATABASE` | Source or target database. | port `3306` | password: yes |
| `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | Cloudflare R2 credentials. | none | yes |
| `MYDUMPER_THREADS`, `MYDUMPER_ROWS` | Dump tuning in `push_to_r2.sh`. | see the script | no |
| `MYLOADER_THREADS` | Restore tuning. | `2` in `restore_from_r2.py` | no |

`bulk/restore_prod.sh` also takes overrides for the Fly app names, machine sizes and timeouts. The comment at the top of the script lists them.

## Emails

| Variable | Purpose | Secret |
|---|---|---|
| `RESEND_API_KEY` | Template sync with Resend (`emails/scripts/sync-template.ts`). Local template preview needs nothing. | yes |
| `npm_config_template_id` | Template id when the script gets no `--template-id` argument. | no |

## DB

`db/` holds the Fly deployment of the main MariaDB. See `db/.env.example`. Only the maintainer uses it.

| Variable | Purpose | Secret |
|---|---|---|
| `MARIADB_ROOT_PASSWORD`, `MARIADB_PASSWORD` | Database passwords. | yes |
| `MARIADB_HOST` | Database host. | no |
| `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | R2 credentials for bulk work next to the database. | yes |

## Docs

The docs site (`docs/`) reads no environment variables of its own.
