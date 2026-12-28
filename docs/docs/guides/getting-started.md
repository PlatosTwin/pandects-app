---
id: getting-started
title: Getting started with the Pandects REST API
sidebar_label: Getting Started
description: Search SEC-filed M&A agreements and sections with curl. Learn when to use an API key, how to page through results and how to identify a data release.
sidebar_position: 1
---

# Getting started with the Pandects REST API

Use the REST API to search SEC-filed M&A agreements and read section text as JSON. For a local copy of the dataset, [download the MariaDB dump](https://pandects.org/bulk-data). To work in an AI client, [connect via MCP](../mcp/setup.md).

## Base URL

```bash
https://api.pandects.org
```

The public data endpoints use the `/v1` prefix.

## First request

Try [section search](../pandects/list-sections.api.mdx) without an API key:

```bash
curl "https://api.pandects.org/v1/sections?page=1&page_size=10"
```

Each item in `results` has a `section_uuid` and an `agreement_uuid`. Use these IDs to [fetch the section or its agreement](./request-patterns.md). Check `has_next` before requesting another page. If `total_count_is_approximate` is true, the total is an estimate.

## API keys and access

For `/v1/sections` and `/v1/search/agreements`, the maximum page size is 10 for anonymous requests and 100 for authenticated requests. The API reduces larger requests to the limit. Check `page_size` in the response for the size it used.

To authenticate a script, sign in to [your account](https://pandects.org/account), then select **New key** under **API keys**. Copy the key while it is visible and keep it in the `PANDECTS_API_KEY` environment variable. Send it in the `X-API-Key` header:

```bash
curl -H "X-API-Key: $PANDECTS_API_KEY" \
  "https://api.pandects.org/v1/sections?page_size=25"
```

Check `access.tier` in this response. It should be `api_key`. Anonymous requests for a single agreement receive redacted XML. [Listing agreements](../pandects/list-agreements.api.mdx) with `include_xml=true` requires authentication.

## Response conventions

- `200`: request succeeded
- `422`: a query or path parameter failed validation
- For errors, check the HTTP status and the `error` field. See [Error Models](./error-model.md) for codes and retry guidance.

## Data provenance

The `X-Pandects-Dump-Hash` header identifies the public dump that matches the verified API database. A newer download may be available while the database is being updated. Save the hash with your results to identify the release.

Four endpoints also include `dump_version.hash` and `dump_version.dump_ts` in the JSON response by default: `/v1/sections`, `/v1/agreements`, `/v1/search/agreements` and `/v1/tax-clauses`. Pass `include_dump=false` to omit the body field. This leaves the header unchanged.

During a restore or when the release cannot be verified, both the header and the body field can be absent. A successful response alone does not identify the release. See [Request Patterns](./request-patterns.md#track-data-provenance-across-requests) for a command that prints the header.

## For LLMs and agents

Plaintext, machine-readable mirrors of these docs are published for use by coding assistants and agents:

- [`/llms.txt`](pathname:///llms.txt) — index of guides and endpoints in the [llms.txt](https://llmstxt.org/) format
- [`/llms-full.txt`](pathname:///llms-full.txt) — concatenated full documentation in one file
- [`/openapi.yaml`](pathname:///openapi.yaml) — canonical OpenAPI 3 spec
- [`/llms/pandects/<operationId>.md`](pathname:///llms/pandects/searchAgreements.md) — one plain-markdown page per endpoint

## Next step

Try the [API notebooks](https://github.com/PlatosTwin/pandects-app/tree/main/examples) for Python examples. For bulk analysis, the [schema guide](./bulk-data-schema.md) covers the tables and how to load the dump. The [changelog](./changelog.md) tracks changes by release.
