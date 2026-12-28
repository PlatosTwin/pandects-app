---
id: technical-details
title: Pandects MCP tools and technical reference
sidebar_label: Technical Details
description: Choose a Pandects MCP tool, filter SEC filings, interpret counts and troubleshoot OAuth or JSON-RPC errors.
sidebar_position: 3
---

# Pandects MCP tools and technical reference

For a first search, [connect your client](./setup.md) and try an [example prompt](./using.md#example-prompts). For a programmatic integration, use `tools/list` for current parameter names, types and limits. Call `get_server_capabilities` with `{"sections":["tool_index"]}` for each tool’s scope and pagination method.

## Find agreements

| Task | Tool | How to use it |
| --- | --- | --- |
| Find a party or deal | `search_agreements` | Use `query` for discovery. Narrow the results with filing dates, party names or counsel. |
| Page through a filtered set | `list_agreements` | Pass `next_cursor` back as `cursor`. Keep the same filters and sort order. |
| Read one agreement | `get_agreement` | Supply `agreement_uuid` for metadata. Add `include_xml: true` to request the document. |
| Read several agreements | `get_agreements_batch` | Pass `agreement_uuids` for metadata only. |
| Find valid filter values | `list_filter_options` | Request catalog groups such as `target_industries`. Use the returned codes in `target_industry`. |
| Resolve a firm or industry | `get_counsel_catalog`, `get_naics_catalog` | Look up canonical counsel names and industry codes before filtering. |

`year`, `year_min` and `year_max` refer to SEC filing years. To filter by deal value, pass an array of price buckets such as `["1B - 2B", "2B - 5B"]` to `transaction_price_total`. Private equity filters take strings, for example `"acquirer_pe": ["true"]`.

In `search_agreements`, four digits select a filing year. Other queries match the start of a target or acquirer name. For example, `3` finds names starting with 3. Both this search and `get_counsel_catalog` treat `%` and `_` as literal characters.

For private equity filters, use arrays of strings such as `"target_pe": ["true"]` or `"acquirer_pe": ["false"]`. Other values return a validation error.

## Search and read sections

Pass these arguments to `search_sections` to find a phrase and return excerpts with source links.

```json
{
  "text_query": "reasonable best efforts",
  "text_match_mode": "phrase",
  "year": [2024],
  "include_snippet": true,
  "metadata": ["url"],
  "page_size": 8
}
```

Look in `results` for `agreement_uuid`, `section_uuid`, `section_title`, `snippet` and `metadata.url`. Several sections can refer to the same agreement.

- **Wording.** Choose `phrase`, `all_terms` or `any_terms`. A trailing asterisk matches a word prefix, as in `sandbag*`. Use `snippet_focus_terms` to center the excerpts without changing the match criteria.
- **Concepts.** Use `suggest_clause_families` to map a description to candidate IDs and `get_clause_taxonomy` to inspect the hierarchy. Check `coverage` and each match’s `fit` before passing a `standard_id` array to a search. Taxonomy filters only find labeled records. Check `interpretation.unrecognized_standard_ids` if an old query stops working. An unrecognized ID stays in the filter. If none of the supplied IDs match, the search returns no rows.
- **Context.** Browse headings with `list_agreement_sections` or `list_agreement_sections_batch`. Both lists use the same current XML as section retrieval and break ties by section UUID. A `standard_id` filter matches the labels on those sections, even if the search index is still updating. Fetch one complete section with `get_section` or several with `get_sections_batch`. Check `sections_truncated` for outlines and `xml_truncated` for section text.
- **Excerpts.** For known IDs use `get_section_snippet` or `get_section_snippets_batch`. During search, `include_snippet: true` already returns excerpts.
- **Missing records.** Check batch responses for `unresolved_agreement_uuids` or `unresolved_section_uuids` before counting results.

See the [worked covenant comparison](./examples/research-examples.mdx) for a taxonomy search with source checks.

## Tax clauses

Use `get_tax_clause_taxonomy` or call `suggest_clause_families` with `taxonomy: "tax_clauses"`. Pass the resulting `tax.*` IDs as `tax_standard_id` to `search_tax_clauses`. Set `include_rep_warranty: true` to include clauses inside representations and warranties.

Check `interpretation.unrecognized_tax_standard_ids` when you filter by ID. An unknown ID matches no clauses. If you mix valid and unknown IDs, only the valid IDs can match.

For a known record, use `get_agreement_tax_clauses` or `get_section_tax_clauses`. Both tools count and return clauses from the latest verified XML. The `extraction_status` and `extraction_note` describe the whole record before filtering or pagination. A record with `found` can have an empty page. With `not_extracted`, coverage is unknown. Inspect the source before concluding that a provision is absent.

## Counting search results

`search_sections` counts matching **sections**. `page_unique_agreement_count` counts distinct agreements **on the current page**. For a distinct agreement total, collect `agreement_uuid` values across all matching pages and count each ID once. Adding the page counts can double-count agreements. Multiple agreements may describe one deal.

Inspect `count_metadata.mode` and `total_count_is_approximate` before citing `total_count`. With `count_mode: "exact"`, check the response anyway. A request can still return an estimate. If the method is `filtered_lower_bound`, report the result as a lower bound. For a complete analysis across a fixed release, use the [bulk database](https://pandects.org/bulk-data).

## Corpus counts

Call `get_agreements_summary` without arguments. Record the retrieval date alongside the totals.

| Field | Coverage |
| --- | --- |
| `agreements` | Publicly eligible agreements with a retrievable latest XML version. |
| `sections` | Rows in the section search index. |
| `pages` | Pages across all ingested filings, including those outside the searchable set. |

The page and agreement counts cover different populations. Dividing them would give a misleading average. The [Agreement Index](https://pandects.org/agreement-index) distinguishes searchable and ingested agreements. Use `get_agreement_trends` for aggregate analysis.

## Authentication

MCP uses browser OAuth. [Sign in through your client](./setup.md) and let it manage the bearer token. Pandects REST API keys are separate. Full agreement XML requires `agreements:read_fulltext`. Check `xml_included` and `is_redacted` when requesting XML.

### OAuth discovery and Dynamic Client Registration

Start with the [protected resource metadata](https://api.pandects.org/.well-known/oauth-protected-resource). The [authorization server metadata](https://api.pandects.org/.well-known/oauth-authorization-server) publishes the issuer and registration, authorization and token endpoints. Use automatic client registration and the authorization code flow with PKCE (`S256`).

## Transport

Send JSON-RPC requests to `POST https://api.pandects.org/mcp`. Initialize the connection, discover tools with `tools/list` and invoke them with `tools/call`. Read the data from `result.structuredContent`. The text blocks include a summary and a JSON copy of the data.

The server uses the first supported media type in `Accept` to choose between JSON and server-sent events (SSE). Authenticated `GET /mcp` returns an SSE retry probe. Authenticated `DELETE /mcp` returns `204`.

### Progress notifications

For progress events, put `text/event-stream` before `application/json` in `Accept` and supply `params._meta.progressToken`. A successful tool call emits start and completion notifications followed by the result. A failed call can end with an error instead of a completion event.

### Tool error codes

| JSON-RPC code | Next step |
| --- | --- |
| `-32602` | Check the arguments. If `data.category` is `rate_limited`, wait for `data.retry_after_seconds` before retrying. |
| `-32001` | Sign in again if the bearer token is missing or expired. |
| `-32003` | Check the account’s authorization and the tool’s required scopes. |
| `-32002` | Look up the missing agreement or section ID again. |
| `-32004` | Retry a temporary server failure when `data.retryable` is true. |
| `-32603` | The result failed schema validation. Record the tool and error for a bug report. |

Use `get_server_metrics` for operational counters. Research tools are read-only. Only `submit_feedback` writes data. It sends a note to the maintainer when you ask, or when you agree to your client’s offer. Omit credentials and confidential material.
