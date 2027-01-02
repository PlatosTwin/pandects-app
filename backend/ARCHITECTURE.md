# Backend API Architecture

The backend is a Flask app (`backend/app.py`) that serves the `/v1` REST API, the web client's internal UI routes, the auth routes, and the MCP server. It reads the main MariaDB dataset (schema `pdx` by default), in read-only sessions, and keeps users, sessions, API keys, favorites, usage, legal acceptances, MCP feedback and OAuth state in a separate auth database (SQLite locally, Postgres in production).

## Layers

```
app.py            composition: config, deps, hooks, blueprints
  routes/*        HTTP wiring, argument parsing, response shaping
    services/*    query and side-effect orchestration
      models/*    ORM models and main-DB reflection
schemas/*         request/response schemas (marshmallow)
core/*            config, errors, hooks, rate limits, caches
auth/*            session, API key, OAuth, email, captcha runtimes
mcp/*             MCP routes and tools
```

| Layer | Owns | May import |
|---|---|---|
| `app.py` | `create_app`, the typed deps builders, request hooks and blueprint registration, CLI commands, the exact search-count cache | everything |
| `routes/` | One blueprint module per resource. Parses arguments, applies route caches, shapes responses. | `services`, `schemas`, `core`, `auth`, `models`, `extensions` |
| `services/` | Queries and side effects shared by REST and MCP | `models`, `schemas`, `core` (including deps types from `core/deps.py`), `auth`, `extensions` |
| `models/` | `auth.py` (auth DB models), `main_db.py` (main DB reflection and connection) | `extensions` |
| `schemas/` | Request and response schemas, the OpenAPI source | `services/filtering.py`, `core/text_search.py`, `services` (labels only) |
| `core/` | Shared runtime plumbing and the deps contracts (`core/deps.py`) | `models`, `extensions`, `auth` (rate limits only) |
| `auth/` | Auth runtimes | `core` (including `AuthDeps` from `core/deps.py`), `models`, `extensions` |
| `mcp/` | `/mcp`, its metadata routes, and the tools | `services`, `auth`, `core`, `schemas`, `models`, `extensions` |

Services, core, models, auth and MCP never import `backend.app` or `backend/routes/`. Core and models also stay below services, MCP and auth. `backend/tests/test_import_layering.py` enforces this. Its allowlist names the only exception: `core/rate_limit.py` imports `auth/session_runtime.py`. The test also fails when an allowlist entry is no longer needed.

Top-level helper modules:

| Module | Owns |
|---|---|
| `extensions.py` | The SQLAlchemy `db` and the flask-smorest `api` |
| `init_auth_db.py` | The Alembic entry point for the auth DB (the Fly release command) |

`services/`: the agreement metadata filter chain and the public-eligibility rule (`filtering.py`; every REST route and MCP tool that filters agreements uses it), exact counts, the search-count cache key and the table estimate of an unfiltered section search (`search_counts.py`), redaction of agreement XML and of the reader index (`redaction.py`), agreement queries (the `agreements/` package: `metadata.py` holds the one agreement metadata projection, `listing.py` the list and index, `search.py` agreement search, `reads.py` single-agreement and single-section reads, `summaries.py`, `trends.py` and `filter_options.py` their payloads), section search (`sections_service.py`, which runs `run_sections`), the text-search plan engine shared by section and agreement search (`text_search_plans.py`: the capped count of candidates that picks the first plan, the plan race, its remembered-plan cache, and the time budget that every search count runs under, `budgeted_exact_count` and `budgeted_page_total`), the counts over the whole corpus that each worker builds once per release (`release_counts.py`), favorites (`favorites_service.py`), usage telemetry (`usage_events.py` for the per-request API-key event, `usage_buffer.py` for its buffered writer, `usage_rollups.py` for the hourly MCP and web-session rollups; `usage.py` re-exports them), `dumps.py` (R2 client, the `/v1/dumps` list, active dump version), `reference_data_service.py` (NAICS, counsel and changelog payloads), `notifications.py` (maintainer emails, and the notices to an account's owner), `side_effects.py` (background workers, usage recorder), `async_tasks.py` (the queue behind async side effects), `snippets.py` (XML excerpts for search), `reference_labels.py` (labels next to raw codes), `taxonomy_service.py` (taxonomy trees, labels, counts), `tax_clauses_service.py` (tax-clause search and the tax-clause reads for one agreement or section), `counsel_leaderboards.py`, `transaction_charts_service.py` and `transaction_chart_schema.py` (stored transaction structure charts).

`core/`: `config.py`, `deps.py` (deps contracts), `ids.py` (shared UUID patterns), `errors.py`, `hooks.py`, `rate_limit.py`, `caching.py` (`ttl_cached`, `TtlStore`), `responses.py` (`public_cached_json`), `fulltext_slots.py` (caps on concurrent full-text searches and on sorts that no index can serve, for the server, and for each process, with lower limits for a caller with many slow ones), `pagination.py`, `request_body.py` (the time limits for reading a request body and for writing an answer. Slow clients together hold at most three of the four threads of a process, and when a place is needed, the oldest slow transfer of the caller with the most is ended. An answer is never cut off in its first 1.5 seconds, so people who load large answers at the same moment get all of them. gunicorn has no time limit for request headers, and relies here on Fly's proxy, which hands over complete ones), `runtime_utils.py`, `text_search.py` (parsing and compiling full-text search queries).

## Route dependency injection

- Route registration is explicit and typed. `backend/core/deps.py` holds the protocols and the deps that services and auth helpers take (`SectionsServiceDeps`, `AgreementsDeps`, `ReferenceDataDeps`, `AuthDeps`). `backend/routes/deps.py` holds the route-only wrapper `SectionsDeps`. `TaxClausesDeps` is in `backend/routes/tax_clauses.py`, `TransactionChartsDeps` in `backend/routes/transaction_charts.py`, `FavoritesDeps` in `backend/services/favorites_service.py`, and `McpDeps` in `backend/mcp/routes/deps.py`.
- `backend.app._build_route_deps()` builds `SectionsDeps`, `AgreementsDeps`, `ReferenceDataDeps`, `TaxClausesDeps` and `AuthDeps` once per app. `_build_favorites_deps()` builds `FavoritesDeps`.
- `McpDeps` reuses the sections, agreements, reference-data and tax-clauses deps.
- `AccessContextProtocol` is the shared typed access-context contract for route and service calls.

Registration functions (called in `backend.app._register_blueprints`):

| Function | Returns |
|---|---|
| `register_sections_routes(*, deps: SectionsDeps)` | `Blueprint` |
| `register_agreements_routes(target_app, *, deps: AgreementsDeps)` | 3 blueprints |
| `register_reference_data_routes(*, deps: ReferenceDataDeps)` | 6 blueprints: taxonomy, NAICS, counsel, dumps, tax-clause taxonomy, changelog |
| `register_tax_clauses_routes(*, deps: TaxClausesDeps)` | `Blueprint` |
| `register_transaction_charts_routes(...)` | `Blueprint`, registered only when `TRANSACTION_CHARTS_ENABLED=1` |
| `register_telemetry_routes()` | `Blueprint` (`POST /v1/page-views`) |
| `register_mcp_routes(...)` | `Blueprint` |
| `register_auth_routes(app, *, deps: AuthDeps)` | `Blueprint` (prefix `/v1/auth`) |
| `register_favorites_routes(target_app, *, deps: FavoritesDeps)` | `Blueprint` (prefix `/v1/me`) |

## How to add a route

1. Put the query logic in `backend/services/`. Use `services/filtering.py` for agreement filters.
2. Add the handler to the resource's module in `backend/routes/`. Take what it needs from its deps object, not from module lookups.
3. A public route documents its body with `@blp.response(status, Schema)` from `backend/schemas/`. An internal UI route adds a `UiOperation` in `backend/schemas/ui_api.py` (or `ui_auth.py`, `ui_favorites.py`).
4. A new blueprint gets a `register_*` function and a call in `backend.app._register_blueprints`.
5. Regenerate the specs and the frontend types (root `ARCHITECTURE.md`, "Generated files"). Commit the generated files.
6. A change to the public API or the MCP tool surface needs an entry in `bulk/changelog/changelog.yml`.

## Contracts that must not change by accident

- Public paths, operationIds, payloads and status codes (`backend/tests/test_route_contracts.py`).
- The MCP tool names, arguments, outputs and descriptions (snapshot fixtures in `backend/tests/`).
- The error envelope (below).
- Search counts: `/v1/sections`, `/v1/search/agreements` and `/v1/tax-clauses` never return a current-page lower bound such as `(page * page_size) + 1` as `total_count`. They return an exact count or a database estimate that stays meaningful across pages. Two cases fall back to a lower bound, marked `filtered_lower_bound`, which clients do not show as a total: a count that passes its time budget, and a keyword search with `count_mode=auto` whose words are in more than about 1,000 sections (`word_frequency` in `text_search_plans.py`), because that count would run out of time. Sections search is the reference.
- Page plans: a search without a keyword finds its page from the small `agreements` table, because all sections of an agreement share its date, target and acquirer. It takes the first `offset + page_size + 1` agreements with a match and then sorts only their sections or tax clauses. An order over all matches reads one wide row for each of them, which takes longer than the 20-second limit for a common clause type. Run `backend/scripts/query_budget.py` on a production-sized MariaDB after a change to these queries.

## API contract (OpenAPI)

- `backend/scripts/export_openapi.py` writes the public spec (`frontend/public/openapi.yaml`, rendered by the docs site) and the UI spec (`backend/openapi/ui-openapi.json`, the public spec plus the internal UI routes) from the app, with no database. The root `ARCHITECTURE.md` ("Generated files") lists what is generated from them.
- Internal routes that are plain Flask views (summaries, filter options, page views, auth, favorites) are listed as `UiOperation`s. Those schemas are documentation only and never serialize a response.
- Schemas must match what the route returns: `required=True` when the key is always present, `allow_none=True` when it can be null. Response schemas only dump, so these flags change the spec, not the payload. A `@blp.response` schema drops undeclared keys, so a new response field needs a schema field. When a route returns a `Response` object, the schema is documentation only.
- Errors are documented as `Error` (`backend/schemas/errors.py`) through `PandectsApi.ERROR_SCHEMA` in `backend/extensions.py`.
- `backend/tests/test_openapi_spec.py` fails when a `/v1` Flask rule is in neither spec nor the short `UNDOCUMENTED_V1_RULES` allowlist, or when a `UiOperation` names a route that does not exist.

## Error envelope

- Every `/v1` error body is `{"error": <code>, "message": <text>}` (`backend/core/errors.py`). `error` is a stable snake_case code. `message` is text for people.
- Generic errors get the code for their status from `ERROR_CODES_BY_STATUS` (`bad_request`, `unauthorized`, `forbidden`, `not_found`, `validation_error` for 422, `rate_limited`, `internal_error`, and others).
- A route with a more specific condition returns `json_error(status, error=<code>, message=...)`, for example `captcha_required` or `legal_required`. Pass the response to `abort(...)` to raise it.
- `/mcp` keeps JSON-RPC 2.0 error objects.
- Public docs: `docs/docs/guides/error-model.md`.

## Caching

- `backend/core/caching.py` provides `ttl_cached(seconds, *, key=None, max_keys=None, retry_none_after=None, require_dump=False, wait_for_refresh=None)`. The decorated function is thread-safe, keyed by its arguments, bounded by `max_keys`, and has `.cache_clear()`, `.cache_set(value, *args)` and `.cache_len()`. `clear_all_ttl_caches()` clears every instance.
- It is bypassed when the app has `testing = True`. A test of caching itself sets `app.config["TTL_CACHE_IN_TESTS"] = True`.
- `retry_none_after` treats a `None` result as an upstream failure: the last good value keeps serving and the call is not retried for that many seconds.
- `wait_for_refresh` is for the functions that read R2 or the bulk host. One request runs the function. The others wait that many seconds at most and go on with the last good value or `None`.
- Route payload caches are module-level `ttl_cached` functions in `routes/agreements`, `services/reference_data_service.py` and `services/dumps.py`. Each TTL constant also sets the response's `Cache-Control: max-age` (through `core/responses.public_cached_json`, or `public_cache_control` for `/v1/changelog`, whose answer its schema must still dump). The TTLs come from env vars (see `ENVIRONMENT.md`).
- `TtlStore` in the same module holds values that the caller computes and stores itself: the exact search-count cache in `services/search_counts.py` and the text-plan caches in `services/text_search_plans.py`. It stays active under `testing`, and `clear_all_ttl_caches()` clears it too.
- For database summaries, reference data and taxonomy expansions, include `database_cache_scope()` in the key and set `require_dump=True`. The key includes the database, schema and verified release hash. During a restore or a marker outage, reuse these values only within the request. While the release is unknown, exact search counts bypass the shared cache and `public_cached_json` sends `Cache-Control: no-store`.
- `services/taxonomy_service.py` uses a bounded `TtlStore` for trees and labels with the same database and release scope. `mcp/tools/changelog_info.py` keeps its own cache.
- `services/release_counts.py` holds the counts that read a large part of an index: sections and tax clauses per agreement, and both taxonomy counts. A value lasts as long as the release. The first `/v1` or `/mcp` request of a gunicorn worker starts a thread that builds them, one worker at a time. Until then a search counts for itself, and the taxonomy count routes wait two seconds and answer 503 with `Retry-After`. They must not wait longer: each waiting request holds one of the four threads of the worker, and `/healthz` needs one. While the release is unknown the same limits apply, but each request builds its own counts. If someone hides an agreement by hand during a release, search and its totals follow after 10 minutes (`excluded_agreement_uuids` in `sections_service.py`): the counts of a taxonomy node are then not used for totals, and the stored search counts have that list in their key. The taxonomy count routes keep the old numbers until the next release or restart.
- Use `ttl_cached` for a new cache, or `TtlStore` when the caller computes the value.

## Favorites

The favorites page loads everything that an account saved in one `GET /v1/me/favorites`, and the machine has 512 MB. So `services/favorites_service.py` limits an account to 5,000 favorites, 10 MB of notes and excerpts (bytes of JSON, not characters), 20,000 tags on favorites and 20,000 places in projects. A new way to save something must call the matching `_refuse_…` function when it adds rows or text. An account over a limit can still remove and shorten. A worker makes one large answer at a time, in batches: the list, or the tags of several favorites after a bulk change. Others wait three seconds and then get 503 with `Retry-After`. The section details of the page hold only the first words of each section.

## Auth

`backend/auth/`:

| Module | Owns |
|---|---|
| `session_runtime.py` | Session transport, cookies, auth DB, session tokens |
| `access.py` | Resolving a request into an `AccessContext`, the `require_user` and `require_verified_user` gates, 503 responses when the data API cannot check credentials |
| `api_keys.py` | API key issuance, lookup, last-used throttling |
| `account.py` | Account self-service |
| `identity_links.py` | Linking Zitadel identities to local users, parsing Zitadel notifications |
| `email_runtime.py` | Email normalization and Resend delivery |
| `oauth_runtime.py` | Provider token exchange and JSON fetch |
| `captcha_runtime.py` | Turnstile checks |
| `leaked_passwords.py` | Check of a new password against Have I Been Pwned |
| `legal_runtime.py` | Legal acceptance and sign-on event logging |
| `mcp_runtime.py`, `mcp_oauth_runtime.py` | MCP bearer-token identity and the built-in OAuth server (see `backend/MCP.md`) |

Website sign-in uses pages in the web app backed by Zitadel. On the first successful sign-in the backend checks the Zitadel token. It reuses the local user linked to that issuer and subject (`auth_external_subjects`), or links a verified local user with the same verified email, or creates a user and links it. Only an emailed code or Google proves who owns an email, so only they open an unverified local account; a password check or an unproven link does not. The maintainer hears of a sign-up at once. The welcome email goes out once, when the account gets its verified email. If current legal acceptance is missing, the web app shows a legal-acceptance step before the session is issued. A browser can answer that step for 20 minutes. After that `/zitadel/finalize` answers `400 terms_prompt_expired`, and only a new sign-in, or `/oauth/authorize` for a signed-in person, starts another step.

The main website auth routes (prefix `/v1/auth`) are the Zitadel start, complete and finalize routes, password sign-in and sign-up, email verification and password reset. They are in `backend/routes/auth/__init__.py`, which also registers the routes for API keys, usage, account deletion and data reports (`account_routes.py`), linked external identities (`external_subjects.py`) and the OAuth server (`mcp_oauth.py`). A Zitadel email HTTP provider can call `POST /zitadel/notifications/email`. The backend checks the `Zitadel-Signature` header with `AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY`, and sends an email only when its link is on the website (`parse_auth_notification`): a Zitadel user can have a code sent to any address in a link of their own choice. The variables are in `ENVIRONMENT.md` ("Website auth, email and other services").

Anyone can type any email into the sign-up form, so an unverified account may hold someone else's password. These rules keep that person out:

- Each sign-up for an unverified account deletes its Zitadel user and creates a new one with only the new password. A Zitadel user whose verified email is the account's stays: the sign-up proves nothing, and the emailed link asks for a password. A Zitadel user with another address is never adopted, and one that belongs to another account is never touched. The answer sets a signed cookie, `pdcts_signup`, that names the new user by a keyed digest.
- A sign-up gets the same answers for a new, a pending and a verified email: the terms step, then "check your email", with the same body, headers and cookies (`_signup_response` and `verification_required_response` in `website_auth.py`). The first answer takes the same time for each (`hold_answer` in `auth/provider_calls.py`). The user id in them is a placeholder made from the email. The terms step comes each time, also for a pending account that accepted the terms before, and a new sign-up deletes the acceptances of the earlier ones. Only the prompt of the sign-up that made the account's current Zitadel user records an acceptance: the prompt's cookie names that user by the same digest as `pdcts_signup`. An older prompt gets the same answer and records nothing. When someone opens the account from another browser or with Google, the acceptances of the sign-up are deleted and the terms step comes again, because a stranger may have sent that sign-up. A sign-up changes nothing in a verified account. When its terms step or a resend would send the verification email, the owner gets the "You already have an account" email in its place, at most three in 24 hours. `account_exists_email` sign-on events count them, so the limit holds across workers. Over the limit no email goes out and the answer stays the same.
- `/email/verify/confirm` accepts the emailed link alone only from the browser whose cookie names that Zitadel user. Any other browser gets `password_required` before the code is used, and sends the code again with a new password. The backend then replaces the Zitadel user, which ends the old password and sessions. A link whose Zitadel user is gone, and an expired, used or wrong code all get `400 verification_link_invalid`.
- Pandects sends such links only for unverified accounts. The code of a Zitadel user that belongs to a verified account, or that has the address of one, gets `verification_link_invalid` and stays unused. Otherwise a person could verify someone else's address on their own Zitadel user, or sign another browser in to their own account.
- The local account stays unverified, and so closed, until the last step commits. Zitadel accepts a code once, so a failure after the code check sets a short-lived signed cookie, `pdcts_code_accepted`, that lets the same browser repeat the request.
- Google sign-in on an unverified account replaces the Zitadel user in the same way.
- A failed step can leave an unverified account with no Zitadel user. The next verification email creates one with a random password, and its link asks for a password.
- If Zitadel refuses to delete a user, the step stops with a 503 and the log has `zitadel_user_delete_refused`. Account deletion logs it and still finishes.
- Requests that can send a verification email are limited per email address and caller, with a higher cap per email address (`count_verification_mail_request` in `core/rate_limit.py`). The limits count a verified and an unknown email in the same way.

A password reset also signs out every browser of the account and disconnects its MCP apps (sessions, consents, refresh tokens and unused codes). API keys keep working. MCP access tokens are not stored, so they last until they expire. Zitadel changes the password first; if a later step fails, the answer is `503 sign_out_incomplete`, and the same browser can repeat the later steps alone. A `password_reset` sign-on event marks the time. A sign-in or a terms prompt whose proof is older than that gives no session. The event also ends the lock after failed sign-ins for that account: each worker keeps its own failures in memory and drops those from before the reset (`check_account_login_rate_limit` in `core/rate_limit.py`). The limits per IP address stay. A reset also deletes the account's other sign-in links (`auth_external_subjects`), so a provider account that an intruder linked no longer opens it. It also removes every identity, such as a Google account, that is linked to the Zitadel user inside Zitadel, where Pandects cannot see who linked it. A Google account with the account's email still signs in. A provider account with the account's verified email links again at its next sign-in. The owner gets one email about the reset, also when only the removal of those identities failed. The owner also gets an email about each sign-in that is added to an open account, and about each of the first five API keys made in a day. An account holds 25 active keys and makes at most 50 a day.

The reset email goes only to a linked Zitadel user that has the account's email, never to another linked one (`password_reset_subject`). If there is none, the request creates one with a random password. Only a code for a Zitadel user with the account's email removes the other links and the identities inside Zitadel, and a code for a user without an account is refused.

"Sign out everywhere" in Settings (`/logout/everywhere`) ends the same sessions, consents, refresh tokens and codes, and changes nothing else. A `logout_everywhere` sign-on event marks the time, and refuses older sign-ins as a reset does, but it does not end the lock after failed sign-ins.

A new password is checked against the leaked passwords that Have I Been Pwned lists: at sign-up, at a reset, and when a verification link sets a password (`auth/leaked_passwords.py`). The check runs before any code is used. Only the first five characters of the SHA-1 hash leave the server. When the list does not answer within 2 seconds, the password is accepted and the log has `leaked_password_check_failed`. Sign-in does not check, so nobody is locked out.

A new password has at most 72 bytes of UTF-8, because Zitadel hashes with bcrypt (`auth/account.py`). Sign-in takes up to 128 characters: an old local password can be longer, and then stays local.

A failed sign-in takes the same time for an email with and without a password account (`hold_answer`), so one try does not show which it is. After several failures Zitadel slows down a known account, and that still shows. When Zitadel refuses the backend's own account (401, 403, or a 404 that is not about the user), a sign-in and a reset request answer 503 and the log has `zitadel_service_account_refused`; the try does not count as a failed sign-in.

The first sign-in of a new account is a `register` sign-on event. The `pdcts_attr` cookie of the browser that signed up goes to `auth_signup_attributions`. A sign-up with a password writes that row at once, so count only accounts with `email_verified_at`.

Failed sign-ins count per caller and email, and with a higher cap per email, so one person cannot lock another out. Requests for a password reset email have limits of the same kind (`count_password_reset_request`). For every limit per IP address, an IPv6 /64 network counts as one caller (`caller_address`).

`/mcp` has one limit per account for all methods (`count_mcp_request`), and the search tools have lower ones. Tokens that Pandects did not issue can need a call to the identity provider, so each address gets a limited number of wrong ones a minute.

The API has four threads in each process, so a service that does not answer must not hold all of them:

- At most two requests call Zitadel or the captcha check at a time (`auth/provider_calls.py`). Others wait 2 seconds and then answer 503. The wait of a failed sign-in or a sign-up holds a turn too.
- After a failed connection to the auth database, new ones fail at once for 5 seconds (`ConnectPause` in `core/config.py`).
- Page views go to their own background queue, and a process stores at most 5,000 a day. Nothing deletes them.
- `/healthz` reads neither a database nor the bulk host.
- One React Email render runs at a time, and the process keeps the result without its links.
- The usage writers keep at most 5,000 events while they cannot write. A request over its rate limit is counted but gets no row in `api_request_events`, and a path that matches no route is stored as `(unmatched)`.

Google sign-in through a Zitadel intent carries a random `state` in the signed cookie and in the return URL. `/zitadel/complete` refuses an intent without the matching state. Otherwise a link could sign a person in to someone else's account.

API keys are random, so they are stored with a fast hash (`auth/api_keys.py`). A lookup runs before the rate limit, and a slow hash there let made-up keys use up the CPU. A key with an old slow hash gets a fast one at its first use.

These steps run one after the other through a lock on the user's row (`identity_links.lock_user`). Code that writes a session, an MCP token, an MCP consent or a sign-in link takes the lock, checks for a later reset or an ended consent, and writes in the same transaction. A reset and an account deletion take the exclusive form before they end anything. Do not commit between the lock and the write. On PostgreSQL, a request waits at most 5 seconds for the lock and then answers 503 (a resend of the verification email logs a warning and answers as usual, because the answer must not show whether the account exists). A reset and a deletion wait for up to 20 seconds. SQLite ignores the lock, so the tests check the order of the statements.

Logout also clears the cookie of an open terms prompt. A prompt that `/oauth/authorize` started needs the live session of the same person.

Auth DB schema changes go through Alembic only (`backend/alembic.ini`, `backend/migrations/`). Never add DDL at startup.

## Main database

`backend/models/main_db.py` reflects the main tables at import. With `SKIP_MAIN_DB_REFLECTION=1` it defines test-mode copies of them instead. A new main table goes into `_REFLECTED_MAIN_TABLES` and into the test-mode tables, and `backend/tests/test_main_db_startup.py` checks that each test-mode table matches the columns its model annotates.

The connection URI is `MAIN_DATABASE_URI`, or one built from the `MARIADB_*` variables. The image ships only the PyMySQL driver, so a `MAIN_DATABASE_URI` with no driver or with `mysqldb` is switched to `pymysql` at startup, with a warning.

The schema name comes from `MAIN_DB_SCHEMA` (default `pdx`) and reaches SQL in two ways:

- ORM and Core queries name the placeholder schema `__main_schema__`, and the engine's `schema_translate_map` puts the real name in its place.
- Raw `text()` SQL puts `schema_prefix()` (for example `pdx.`) in front of table names in an f-string.

The raw form pastes the name into SQL, so startup refuses a schema name with characters other than letters, digits and underscores.

## Testing guardrails

- `backend/tests/test_route_contracts.py`: route and operationId stability.
- `backend/tests/test_auth_dependencies.py`: auth deps wiring.
- `backend/tests/test_runtime_typing_guards.py`: blocks broad file-level pyright suppressions in every tracked backend runtime file, allows no inline `type: ignore` or `pyright: ignore`, and guards `Callable[..., Any]` use in `backend/core/deps.py`.
- `backend/tests/test_import_layering.py`: the import layering described under Layers.
- `backend/tests/test_core_caching.py`: `ttl_cached`. `backend/tests/test_api_validation.py`: error envelope codes.
- Run the backend tests with `SKIP_MAIN_DB_REFLECTION=1`. No test needs the main dataset.

## Where new code goes

| Code | Place |
|---|---|
| Endpoint logic | `backend/routes/*` and `backend/services/*` |
| Request or response schema | `backend/schemas/*` |
| DB model or reflection | `backend/models/*` |
| Plumbing shared across routes (limits, caches, error shapes) | `backend/core/*` |
| Auth or account behavior | `backend/auth/*`, wired into routes through `AuthDeps` |
| New deps wiring and app config | `backend/app.py` |
| Developer and CI scripts | `backend/scripts/` (run as `python -m backend.scripts.<name>`) |
| Tests | `backend/tests/` (`unittest`) |
