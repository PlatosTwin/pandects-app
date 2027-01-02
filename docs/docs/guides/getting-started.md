---
id: getting-started
title: Getting started with the Pandects REST API
sidebar_label: Getting started
description: Search SEC-filed M&A agreements and sections with curl. Learn when to use an API key, how to page through results, and how to identify a data release.
sidebar_position: 1
---

# Getting started with the Pandects REST API

Use the REST API to search SEC-filed M&A agreements and read section text as JSON. For a local copy of the dataset, [download the MariaDB dump](https://pandects.org/bulk-data). To work in an AI client, [connect via MCP](../mcp/setup.md).

## First request

The public endpoints start with `https://api.pandects.org/v1`. Find two agreements where “ticking” and “fee” appear in the same section, in any order. This [agreement search](../pandects/search-agreements.api.mdx) needs no API key.

```bash
curl -G "https://api.pandects.org/v1/search/agreements" \
  -d text_match_mode=all_terms -d page_size=2 \
  --data-urlencode "text_query=ticking fee"
```

Each item in `results` represents one agreement. Look for the parties in `target` and `acquirer`, the SEC exhibit in `url`, and the first excerpts in `matched_sections`. The [Python example](./request-patterns.md#read-a-matching-section-in-python) uses the first match to fetch a complete section.

For another page, check `has_next` and pass `next_num` as `page` with the same filters and page size. See [pagination and counts](./request-patterns.md#pagination-and-counts) for text search limits and estimates.

## API keys and access

For `/v1/sections`, `/v1/search/agreements`, and `/v1/tax-clauses`, the maximum page size is 10 for anonymous requests and 100 for authenticated requests. The API reduces larger requests to the limit. Check `page_size` in the response for the size it used.

To authenticate a script, sign in to [your account](https://pandects.org/account), then select **New key** under **API keys**. Copy the key while it is visible and keep it in the `PANDECTS_API_KEY` environment variable. Send it in the `X-API-Key` header.

```bash
curl -H "X-API-Key: $PANDECTS_API_KEY" \
  "https://api.pandects.org/v1/sections?page_size=25"
```

Check `access.tier` in this response. It should be `api_key`. Anonymous requests for a single agreement receive redacted XML, except for the [example agreement](https://pandects.org/#example) on the home page. [Listing agreements](../pandects/list-agreements.api.mdx) with `include_xml=true` requires authentication and returns at most 10 agreements per page.

### Request limits

The API limits the number of requests per minute. Without a key, the limit is for your IP address. For IPv6, addresses in the same /64 network share it. All API keys of one account share one limit.

| Requests per minute | Without a key | Signed in | With an API key |
| --- | --- | --- | --- |
| Search: `/v1/sections`, `/v1/search/agreements`, and `/v1/tax-clauses` together | 300 | 600 | 1,200 |
| `/v1/agreements/<id>`, its `/sections`, and its `/reader-index`: each | 60 | 120 | 300 |
| `/v1/changelog`, `/v1/dumps`, and the `/v1/taxonomy` endpoints together | 300 | 300 | 300 |
| All other endpoints together | 60 | 120 | 300 |

Above a limit, the API answers `429`. The `Retry-After` header gives the number of whole seconds to wait. The limits can change, and each server process counts its own requests, so you can sometimes send more. Do not rely on a fixed number: when you get a `429`, wait and try again.

The server runs each kind of slow search one at a time. These are keyword searches, searches for sections or tax clauses in the order of target or acquirer, and pages from about row 1,000 of a filtered section search or of any tax clause search. If you send several at once, some get a `503` with `Retry-After`. Ask for the pages of a long result one after another. For a whole result, the [bulk data](https://pandects.org/bulk-data) is faster.

## Response conventions

- `200`: request succeeded
- `422`: a query or path parameter failed validation
- For errors, check the HTTP status and the `error` field. See [Error models](./error-model.md) for codes and retry guidance.

## Data provenance

The `X-Pandects-Dump-Hash` header identifies the public dump that matches the verified API database. A newer download may be available while the database is being updated. Save the hash with your results to identify the release.

Four endpoints also include `dump_version.hash` and `dump_version.dump_ts` in the JSON response by default: `/v1/sections`, `/v1/agreements`, `/v1/search/agreements`, and `/v1/tax-clauses`. Pass `include_dump=false` to omit the body field. This leaves the header unchanged.

During a restore or when the release cannot be verified, both the header and the body field can be absent. A successful response alone does not identify the release. See [Request patterns](./request-patterns.md#track-data-provenance-across-requests) for a command that prints the header.

## For LLMs and agents

Plaintext, machine-readable mirrors of these docs are published for use by coding assistants and agents:

- [`/llms.txt`](pathname:///llms.txt) — index of guides and endpoints in the [llms.txt](https://llmstxt.org/) format
- [`/llms-full.txt`](pathname:///llms-full.txt) — concatenated full documentation in one file
- [`/openapi.yaml`](pathname:///openapi.yaml) — canonical OpenAPI 3 spec
- [`/llms/pandects/<operationId>.md`](pathname:///llms/pandects/searchAgreements.md) — one plain-markdown page per endpoint

## Next step

Try the [API notebooks](https://github.com/PlatosTwin/pandects-app/tree/main/examples) for Python examples. For bulk analysis, the [schema guide](./bulk-data-schema.md) covers the tables and how to load the dump. The [changelog](./changelog.md) tracks changes by release.
