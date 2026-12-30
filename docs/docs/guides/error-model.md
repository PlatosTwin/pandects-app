---
id: error-model
title: REST API errors and retries
sidebar_label: Error Models
description: Interpret Pandects HTTP status codes, validation errors, rate limits, and OAuth failures. Learn when to retry a request.
sidebar_position: 3
---

# REST API errors and retries

Error responses from the public data endpoints include an `error` code and a `message`. For example, a request with an invalid page size can return this JSON:

```json
{
  "error": "validation_error",
  "message": "page_size: Not a valid integer."
}
```

- `error` is a stable, snake_case machine code. Branch on it (together with the HTTP status).
- `message` is human-readable text for logs and UIs. Its wording can change; do not parse it.

## Codes

| Status | `error` | Meaning |
| --- | --- | --- |
| `400` | `bad_request` | The request is malformed or a parameter value is not allowed. |
| `400` | `validation_error` | A JSON body or query string failed validation before it reached the endpoint. |
| `401` | `unauthorized` | The endpoint needs a signed-in session or a valid API key. |
| `403` | `forbidden` | The caller is authenticated but may not perform this action. |
| `404` | `not_found` | The resource (for example an agreement or section UUID) does not exist or is not public. |
| `405` | `method_not_allowed` | The path exists but not for this HTTP method. |
| `409` | `conflict` | The request conflicts with existing state (for example a duplicate name). |
| `422` | `validation_error` | At least one query or path parameter failed validation. `message` names the field. |
| `429` | `rate_limited` | Too many requests. Wait for the `Retry-After` header (seconds) before retrying. |
| `500` | `internal_error` | Unexpected server error. |
| `503` | `service_unavailable` | A backing service (usually the database) is temporarily unavailable. |

Any other status uses the snake_case form of its HTTP reason phrase (for example `410` is `gone`).

Some endpoints return a more specific code for a condition the status alone does not describe:

- Sign-in and account endpoints: `captcha_required`, `captcha_failed`, `legal_required`, `auth_failed`, `sign_out_incomplete`.
- The OAuth authorization endpoint can redirect with an error such as `invalid_request`, `invalid_scope`, or `unsupported_response_type`.
- The OAuth token and client-registration endpoints use OAuth error codes such as `invalid_grant` and `invalid_client_metadata`. They include `error_description` alongside `error` and `message`.

For JSON-RPC errors from `/mcp`, see [MCP tool error codes](../mcp/technical-details.md#tool-error-codes).

## Client recommendations

- Validate parameter types before sending requests, and send repeated list parameters using repeated query keys (form style). Retry a `422` only after correcting input.
- Retry `429`, `500`, and `503` with bounded backoff and jitter. Honor `Retry-After` when present.
- Do not retry other `4xx` responses unchanged.
- Log the endpoint, status, `error`, and `message`.
- Fail closed for downstream writes if agreement or section payloads are incomplete.
