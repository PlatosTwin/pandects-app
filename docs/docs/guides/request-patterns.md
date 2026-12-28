---
id: request-patterns
title: Search and retrieve agreements with the REST API
sidebar_label: Request Patterns
description: Filter M&A agreements by year and clause type, retrieve sections or agreement XML by UUID, and match the dump hash to a release.
sidebar_position: 2
---

# Search and retrieve agreements with the REST API

Use [section search](../pandects/list-sections.api.mdx) for one result per matching section. Use [agreement search](../pandects/search-agreements.api.mdx) for one result per agreement with a preview of matching sections.

## Search by year and clause type

Look up the `standard_id` in the [taxonomy](https://pandects.org/taxonomy) or call `/v1/taxonomy`. This request finds sections labeled Governing Law in 2023 filings:

```bash
curl -G "https://api.pandects.org/v1/sections" \
  -d year=2023 -d standard_id=ma.governing_law \
  -d page=1 -d page_size=10
```

Repeat `-d year=2024` to include a second year. An unknown ID matches nothing. Only some agreements have taxonomy labels, so an empty result does not rule out the clause. To search the text across labeled and unlabeled agreements, leave out `standard_id`:

```bash
curl -G "https://api.pandects.org/v1/sections" \
  --data-urlencode "text_query=governing law" -d year=2023
```

## Drill into an agreement

Replace `<agreement_uuid>` with the `agreement_uuid` from a result to [retrieve the agreement](../pandects/get-agreement.api.mdx). Use an [API key](./getting-started.md#api-keys-and-access) for the full XML.

```bash
curl -H "X-API-Key: $PANDECTS_API_KEY" \
  "https://api.pandects.org/v1/agreements/<agreement_uuid>"
```

## Fetch a specific section

Use the same result's `section_uuid` to [read just that section](../pandects/get-section.api.mdx). Replace `<section_uuid>` below.

```bash
curl "https://api.pandects.org/v1/sections/<section_uuid>"
```

## Track data provenance across requests

To compare releases, capture the [dump hash](./getting-started.md#data-provenance) from the response headers. This command discards the response body and prints only the hash header when present:

```bash
curl -fsS -D - -o /dev/null \
  "https://api.pandects.org/v1/sections?page_size=1" \
  | grep -i '^X-Pandects-Dump-Hash:'
```

Pass the hash to `GET /v1/changelog?dump_sha256=<hash>` to see the [changes for that release](./changelog.md). The hash identifies a release. It does not pin future API requests to it. For a reproducible local analysis, use the matching [dated database download](https://pandects.org/bulk-data).

## Taxonomy bootstrap

```bash
curl "https://api.pandects.org/v1/taxonomy"
```

For tax clauses, get IDs from `/v1/taxonomy/tax-clauses` and pass them as `tax_standard_id` to [tax clause search](../pandects/list-tax-clauses.api.mdx).
