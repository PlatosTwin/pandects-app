# MCP Server

The backend serves an MCP server at `POST /mcp` (JSON-RPC). Every tool is read-only except `submit_feedback`, which stores feedback rows in the auth database. The server also adds each call to the hourly usage counts there. `GET /mcp` answers 405 because the server offers no server-initiated stream, and `DELETE /mcp` answers 204. The server is an OAuth protected resource. Every request must send `Authorization: Bearer <access-token>`. Browser sessions and `X-API-Key` do not work on `/mcp`.

Code:

| Path | What it owns |
|---|---|
| `backend/mcp/routes/` | `/mcp` and the `/.well-known/*` metadata routes |
| `backend/mcp/tools/` | Tool specs, argument and output schemas, handlers, the `initialize` instructions |
| `backend/auth/mcp_runtime.py` | Bearer token checks and the MCP principal |
| `backend/auth/mcp_oauth_runtime.py` | Issuer, endpoint URLs, token lifetimes and metadata of the built-in OAuth server |
| `backend/routes/auth/mcp_oauth.py` | The OAuth server routes |

## Built-in OAuth server

The backend runs its own OAuth 2.0 authorization server under `/v1/auth/oauth`. MCP clients find it through discovery and register themselves (Dynamic Client Registration). No identity-provider setup is needed for a client to connect.

| Route | Purpose |
|---|---|
| `GET /.well-known/oauth-protected-resource` | Resource metadata. `authorization_servers` names the built-in issuer. |
| `GET /.well-known/oauth-authorization-server` (also with the issuer path as a suffix) and `GET /.well-known/openid-configuration` | Authorization server metadata at the root. |
| `GET /v1/auth/oauth/.well-known/oauth-authorization-server`, `GET /v1/auth/oauth/.well-known/openid-configuration` | The same metadata under the issuer. |
| `POST /v1/auth/oauth/register` | Dynamic Client Registration. Clients are public (`token_endpoint_auth_method` `none`). |
| `GET /v1/auth/oauth/authorize` | Authorization code flow with PKCE (`S256` only). |
| `POST /v1/auth/oauth/token` | Grants `authorization_code` and `refresh_token`. |
| `GET /v1/auth/oauth/jwks.json` | Public keys of the active signing keys. |
| `GET /v1/auth/oauth/consent/client`, `POST /v1/auth/oauth/consent` | Consent data and consent record for the web app's `/oauth/consent` page. |

The flow:

1. The client reads the resource metadata, then the authorization server metadata, and registers.
2. `/authorize` sends a signed-out user to the web app's `/login` page with a `next` link back to `/authorize`.
3. `/authorize` sends a signed-in user who has not accepted the current legal documents to `/login` with `terms=required`. The page shows the terms prompt, then returns to `/authorize`.
4. A signed-in user who has not granted the client the requested scopes goes to `/oauth/consent`. The page records the grant and returns to `/authorize`. A password reset or an account deletion revokes the grant.
5. `/authorize` redirects to the client with a code. The client trades the code at `/token` for an access token and a refresh token. A code exchange or a refresh fails with `invalid_grant` when the grant is revoked.

An error on `/authorize`, or Deny on the consent page (`deny=1`), also goes back to the client. Anyone can register a client, so the browser leaves at once only for a loopback address, for a client that the signed-in user has granted before, or for a Deny in the browser that was just sent to the consent page for this client (the signed cookie `pdcts_oauth_consent`, for an hour). Otherwise a page names the host and asks for a click.

Users sign in to the web app through Zitadel or with email and password (see "Auth" in `backend/ARCHITECTURE.md`). The OAuth server issues tokens for the local Pandects user.

State lives in the auth database: tables `auth_oauth_clients`, `auth_oauth_user_grants`, `auth_oauth_authorization_codes`, `auth_oauth_refresh_tokens` and `auth_oauth_signing_keys`. The server creates an RSA signing key on first use when no active key exists.

## How `/mcp` checks a token

`authenticate_mcp_request` in `backend/auth/mcp_runtime.py`:

1. It tries each active signing key of the built-in server. The token audience must be `MCP_RESOURCE_URL`. The subject must be a verified Pandects user. A token that one of these keys signed and that has expired is refused here with 401.
2. If no key matches, it asks the external identity provider named by `MCP_IDENTITY_PROVIDER` (`oidc` or `zitadel`) to check the token with the `MCP_OIDC_*` settings. The token's issuer and subject must be linked to a verified Pandects user (table `auth_external_subjects`).

A failed check answers 401 with a `WWW-Authenticate: Bearer` challenge that names the resource metadata URL. A server-side configuration error answers 503.

## Environment variables

`ENVIRONMENT.md` ("MCP server and MCP OAuth") lists every variable with its default. For local work with the built-in server you need none of them: the issuer defaults to `{PUBLIC_API_BASE_URL}/v1/auth/oauth` and the resource to `{MCP_PUBLIC_BASE_URL}/mcp`.

Set these only to change the defaults:

```env
MCP_PUBLIC_BASE_URL=
MCP_RESOURCE_URL=
MCP_OAUTH_ISSUER=
MCP_OAUTH_ACCESS_TOKEN_TTL_SECONDS=600
MCP_OAUTH_AUTHORIZATION_CODE_TTL_SECONDS=180
MCP_OAUTH_REFRESH_TOKEN_TTL_SECONDS=2592000
MCP_SUPPORTED_SCOPES=sections:search,agreements:search,agreements:read,agreements:read_fulltext
```

To also accept tokens from an external identity provider (step 2 above). Website sign-in through Zitadel reads `MCP_OIDC_ISSUER`, `MCP_OIDC_AUDIENCE`, `MCP_OIDC_AUTHORIZATION_ENDPOINT`, `MCP_OIDC_TOKEN_ENDPOINT` and the `MCP_ZITADEL_*` client settings too, so production needs them even when no external MCP token is used:

```env
MCP_IDENTITY_PROVIDER=zitadel
MCP_OIDC_ISSUER=https://<your-zitadel-domain>
MCP_OIDC_AUDIENCE=<audience the provider puts in MCP tokens>
# Discovery is the default source of the JWKS and introspection URLs.
MCP_OIDC_DISCOVERY_URL=
MCP_OIDC_JWKS_URL=
MCP_OIDC_INTROSPECTION_ENDPOINT=
MCP_OIDC_INTROSPECTION_CLIENT_ID=
MCP_OIDC_INTROSPECTION_CLIENT_SECRET=
MCP_OIDC_SIGNING_ALGORITHMS=
MCP_ZITADEL_ROLE_SCOPE_MAP=
```

The `zitadel` provider checks the JWT first and falls back to token introspection.

## Manual identity linking

These routes link an external (Zitadel) identity to a Pandects account by hand:

- `GET /v1/auth/external-subjects`
- `POST /v1/auth/external-subjects`
- `DELETE /v1/auth/external-subjects/<id>`

## Tool surface

This file does not list the tools. The list is what `tools/list` returns, and the maintained description is in `docs/docs/mcp/technical-details.md`.

The surface is built for progressive tool discovery: some hosts show the model only tool names and the `initialize` instructions, and load a definition on demand. See "Progressive Tool Discovery" in that file. When you add a tool:

- give it a `title` and a description that starts with the words a search would match;
- give it a `selection_hint` and `negative_guidance` (both are appended to the description that `tools/list` serves);
- name it under the right job in `backend/mcp/tools/instructions.py`.

Tests fail when a description or the instructions pass 4,096 characters, or when the instructions miss a tool.

Each tool declares its required scopes in `backend/mcp/tools/__init__.py`. The four scopes:

- `agreements:search`: agreement discovery and listing
- `agreements:read`: one agreement's metadata
- `sections:search`: section, snippet, taxonomy and reference-data tools
- `agreements:read_fulltext`: unredacted XML from the agreement-fetch tools

Without `agreements:read_fulltext`, agreement XML stays redacted. The exception is the home page example (`OPEN_AGREEMENT_UUIDS` in `services/redaction.py`), which `get_agreement` returns in full.

A change to the tool surface needs an entry in `bulk/changelog/changelog.yml` (`changelog-guard.yml` checks it) and an update to `docs/docs/mcp/`.
