---
id: technical-details
title: Pandects MCP tools and technical reference
sidebar_label: Technical details
description: Choose a Pandects MCP tool, filter SEC filings, interpret counts, and troubleshoot OAuth or JSON-RPC errors.
sidebar_position: 3
---

# Pandects MCP tools and technical reference

For a first search, [connect your client](./setup.md) and try an [example prompt](./using.md#example-prompts). For a programmatic integration, use `tools/list` for current parameter names, types, and limits. Call `get_server_capabilities` with `{"sections":["tool_index"]}` for each tool’s scope and pagination method.

For the full response contract, request `{"sections":["tools"]}` from `get_server_capabilities` and use each tool’s `output_schema`. The `response_examples` show excerpts and can omit required fields.

Request `{"sections":["field_inventory"]}` to look up a field. `accepted_by_tools` lists tools that take that exact argument name. `returned_by_tools` lists tools that can return the field, including optional metadata and taxonomy IDs. `applies_to_tools` combines both lists. For example, `search_tax_clauses` accepts `year` and `target_pe` but returns only `year` of the two. `get_agreements_batch` returns both and takes `agreement_uuids` as its only argument.

## Link to Pandects or the SEC

Results carry `pandects_url`, a page on pandects.org that you can open or share. The SEC filing is a separate link, `url`.

A person who is not signed in can read the linked section and the ones next to it. They sign in to read the full agreement.

| Result | `pandects_url` opens |
| --- | --- |
| An agreement from `search_agreements`, `list_agreements`, `get_agreement`, or `get_agreements_batch` | The agreement |
| A section from `search_sections`, `get_section`, `get_section_snippet`, or their batch tools | The agreement at that section |
| A clause from `search_tax_clauses`, `get_agreement_tax_clauses`, or `get_section_tax_clauses` | The agreement at the clause’s section |
| An outline from `list_agreement_sections` or `list_agreement_sections_batch` | The agreement. Its headings have no links of their own. |

To link to a heading in an outline, add its section ID to the agreement’s `pandects_url`:

```text
https://pandects.org/agreements/<agreement_uuid>?focusSectionUuid=<section_uuid>
```

For a long list, pass `"fields": ["pandects_url", "url"]` to `search_agreements` or `list_agreements`. Each row then has only the two links and `agreement_uuid`. Section results leave out the SEC link unless you request `"metadata": ["url"]` in `search_sections`.

## Find agreements

| Task | Tool | How to use it |
| --- | --- | --- |
| Find a party or deal | `search_agreements` | Use `query` for discovery. Narrow the results with filing dates, party names, or counsel. |
| Page through a filtered set | `list_agreements` | Pass `next_cursor` back as `cursor`. Keep the same filters and sort order: with others, the call is refused. |
| Read one agreement | `get_agreement` | Supply `agreement_uuid` for metadata, including canonical counsel names by side. Add `include_sources: true` to also get the sources recorded for the deal details: a link, its date, and supporting text. The text can be shortened or paraphrased, so check it against the link before you quote it. `uncited_fields` lists the deal details that have a value but no source. Add `include_xml: true` to request the document. For a redacted document, pass the section ID from search as `focus_section_uuid`. This also works for text indexed under an article ID. |
| Read several agreements | `get_agreements_batch` | Pass up to 25 IDs in `agreement_uuids` for the same metadata in one call. |
| Find valid filter values | `list_filter_options` | Request just the groups you need, e.g. `{"fields":["target_industries"]}`. Use the returned codes in `target_industry`. Without `fields`, the company and law firm lists are left out, and `omitted_fields` gives the size of each. If a filter value or an ID matches nothing, `interpretation.notes` in the search result names it. |
| Resolve a firm or industry | `get_counsel_catalog`, `get_naics_catalog` | Look up canonical counsel names and industry codes before filtering. |

`year`, `year_min`, and `year_max` refer to SEC filing years. To filter by deal value, pass an array of price buckets such as `["1B - 2B", "2B - 5B"]` to `transaction_price_total`.

Private equity filters take strings. Use `"target_pe": ["true"]` for targets under a buyout sponsor's majority ownership or control. Use `"acquirer_pe": ["true"]` for purchases by a sponsor, its fund, or its acquisition vehicle. A portfolio company buying in its own name falls under `"acquirer_pe": ["false"]`. See [private equity filters](../guides/request-patterns.md#filter-by-private-equity-involvement).

Use `target_counsel` or `acquirer_counsel` for a particular side. In `search_agreements` and `list_agreements`, use `any_counsel` to find a firm on either side. Supply canonical names from `get_counsel_catalog`. Its `query` takes part of a name and ignores punctuation, accents, “and” or “&”, and an ending such as LLP. For example, `Paul Weiss` finds “Paul, Weiss, Rifkind, Wharton & Garrison.” Omit unused filters or pass `[]`. A blank firm name returns a validation error. In `search_agreements`, check `interpretation.applied_filters` to see which filters ran.

Agreements with no recorded value for a price or counsel filter do not match it, so do not divide a count with that filter by one without it. `interpretation.notes` says this when a search uses such a filter.

`target_industry` and `acquirer_industry` take NAICS codes. A two-digit sector code also matches its subsectors, so `["62"]` finds agreements coded 62, 621, 622, 623, or 624. NAICS splits three sectors over several codes. Pass `["31", "32", "33"]` for all of Manufacturing, `["44", "45"]` for Retail Trade, and `["48", "49"]` for Transportation and Warehousing. With only some of these codes, `interpretation.notes` names the missing ones.

For the largest deals, set `sort_by` to `value` in `search_agreements`. It sorts by the total deal value, adds `transaction_price_total` and `deal_status` to each row, and puts agreements without a value last. Pending and cancelled deals are included unless you filter by `deal_status`.

For `transaction_consideration`, pass an array with one or more of `cash`, `stock`, `mixed`, `assets`, and `unknown`.

In `search_agreements`, four digits in `query` select a filing year. Another query matches the start of any word in a target or acquirer name: `Kroger` finds “The Kroger Co.” Case, accents, punctuation, “and” or “&”, and a full or short legal form such as “Company” or “Co.” do not matter. A short query can match many companies. `interpretation.notes` gives the number of matching names. If nothing matches, it says what to try next.

For the next page of `search_agreements`, pass `next_num` as `page` while `has_next` is true. The default sort uses the full filing date, newest first, then agreement UUID. Both agreement tools use `sort_dir`. The [REST search endpoints](../guides/request-patterns.md) use `sort_direction`.

In `list_agreements`, use `fields` to select metadata. Each result keeps `agreement_uuid`. To include the document alongside those fields, set `include_xml: true` with the `agreements:read_fulltext` scope. Leave `xml` out of the `fields` list.

In `search_agreements` and `list_agreements`, setting both `section_uuid` and `standard_id` requires the named section to carry a matching label. Searches normalize `standard_id` and `tax_standard_id` to lowercase. Omit unused ID filters or pass `[]` for an empty list. A blank string inside a list returns a validation error.

Agreement and section searches exclude agreements without current verified XML before counting and paging. A taxonomy match must refer to the same agreement and section in both the search index and the current XML. If an agreement on the requested page has no current match for its indexed labels, both agreement tools return a retryable `-32004` error. Retry that page with the same filters after the index updates.

## Search and read sections

Pass these arguments to `search_sections` to find sections containing both “ticking” and “fee” in any order. Request excerpts, SEC links, and counts in one call.

```json
{
  "text_query": "ticking fee",
  "text_match_mode": "all_terms",
  "count_mode": "exact",
  "include_snippet": true,
  "metadata": ["url"],
  "page_size": 8
}
```

Look in `results` for `agreement_uuid`, `section_uuid`, `section_title`, `snippet`, `pandects_url`, and `metadata.url`. Several sections can refer to the same agreement. For the exact wording “ticking fee”, switch `text_match_mode` to `phrase`. Read [Counting search results](#counting-search-results) before reporting either total.

Read the transaction price from `results[].transaction_price_total`. Even if you request this field in `metadata`, the tool returns it only once, directly on the result.

To find sandbagging language, try `{"text_query":"sandbag*","text_match_mode":"all_terms","year_min":2020,"include_snippet":true}`. Leave out `standard_id` to include sections without taxonomy labels.

With `text_query`, page 100 is the last page you can request. For larger searches, split the results by filing date. For example, `"filed_after": "2024-01-01"` and `"filed_before": "2024-04-01"` cover January through March. The first date is inclusive and the second is exclusive. Without `text_query`, the largest `page` value is 10,000,000.

- **Wording.** `text_query` searches section bodies, not headings. Choose `phrase`, `all_terms`, or `any_terms`. It matches whole words: `pandemic` does not find “pandemics”, but `pandemic*` finds both. Set `include_snippet` to `true` for excerpts. With several words, an excerpt shows the first place where the most of them stand close together. The `matched_terms` field preserves the source wording, even when a printed ligature matches two letters. For example, `sandbag*` can return `sandbagging`. With `standard_id` and no `text_query`, an excerpt shows the words that the label rests on, and `matched_terms` holds those words. Set `snippet_focus_terms` to center excerpts on other terms without changing which sections match. With explicit focus terms, `matched_terms` returns the requested terms found in the section, spelled as you supplied them.
- **Quotes and apostrophes.** Straight and curly forms match each other: `arm's length` also finds “arm’s length.” This holds for excerpts, `matched_terms`, and focus terms too. In `all_terms` and `any_terms`, each word needs an indexed part of at least three characters. A contraction such as `it's` has none, so search for it in a phrase with a longer word, as in `it's successors`.
- **Concepts.** Use `suggest_clause_families` to map a description to candidate IDs and `get_clause_taxonomy` to inspect the hierarchy. Check `coverage` and each match’s `fit` before passing a `standard_id` array to a search. Taxonomy filters only find labeled records. Check `interpretation.unrecognized_standard_ids` if an old query stops working. An unrecognized ID stays in the filter. If none of the supplied IDs match, the search returns no rows. Only part of the agreements have labels, so an empty result does not prove that a clause is absent.
- **Context.** Browse headings with `list_agreement_sections` or `list_agreement_sections_batch`. Both lists use the same current XML as section retrieval and break ties by section UUID. A `standard_id` filter matches the labels on those sections, even if the search index is still updating. With this filter, `interpretation` carries the label coverage note and any unrecognized IDs. Fetch one complete section with `get_section` or several with `get_sections_batch`. Check `sections_truncated` for outlines and `xml_truncated` for section text. `get_sections_batch` cuts each section after `max_xml_chars` characters (default 10,000, at most 20,000), and definitions sections are usually longer.
- **Excerpts.** For known IDs use `get_section_snippet` or `get_section_snippets_batch`. During search, `include_snippet: true` already returns excerpts. To read one definition in a long section, put the words that open it in `focus_terms`, such as `Material Adverse Effect" means`, and set `max_chars` to about 6,000. The limit is 8,000 characters of plain text for each section, and 60,000 for a whole batch (`max_chars` times the number of IDs).
- **Amounts.** `monetary_values` lists up to 20 distinct dollar expressions detected in the section. It preserves currency prefixes, scale markers, and leading decimals, including `C$5 million`, `US$5 million`, `Cdn.$1.25 million`, `$1.25mn`, and `$.50 million`. A range with one scale, such as `$20–30 million`, is one expression. In `$500,000, 100,000 cash-settled awards`, only `$500,000` is a dollar amount. The flag `monetary_values_truncated` tells you whether the cap omitted matches. Check each amount against the section, especially where a line break might look like a list separator.
- **Batch requests.** Send up to 10 IDs for full sections or 20 for snippets or agreement outlines. Batch tools count repeated IDs once, in request order. UUIDs and 16-digit hexadecimal section IDs ignore letter case.
- **Missing records.** Check batch responses for `unresolved_agreement_uuids` or `unresolved_section_uuids` before counting results. An available agreement can have an empty outline. Check `total_agreement_sections` to distinguish it from a filter that matched no headings.

The section tools and search excerpts use the same rules for amounts. A comma and space can mark either a line break or a new quantity. The parser uses the words that follow the digits to distinguish them. Unusual spacing or wording can still produce a partial match.

| Section text | Extracted amounts |
| --- | --- |
| `$1, 500,000 representing 5% of the price` | `$1, 500,000` |
| `$1, 500,000 individually or in the aggregate` | `$1, 500,000` |
| `$1, 500,000 individually and $5,000,000 in total` | `$1, 500,000`, `$5,000,000` |
| `$2, 125,000 adjusted for working capital` | `$2, 125,000` |
| `$15, 000,000` | `$15, 000,000` |
| `$2, 500,000 termination fee` | `$2, 500,000` |
| `$10, 500,000 immediately` | `$10, 500,000` |
| `$3, 500,000 within ten business days` | `$3, 500,000` |
| `$2, 125,000 solely in cash` | `$2, 125,000` |
| `$500,000, 100 million dollars in stock` | `$500,000` and `100 million dollars` |
| `$500,000, 200 thousand US dollars` | `$500,000` and `200 thousand US dollars` |
| `US$10-million cap` | `US$10-million` |
| `March 30, 150 million dollars` | `150 million dollars` |
| `$1,000, 100 newly issued shares` | `$1,000` |
| `$250,000, 100,000 of Parent’s common shares` | `$250,000` |
| `$3,000,000, 100,000 each of Class A and Class B shares` | `$3,000,000` |
| `$500,000, 100,000 8.5% Series A preferred shares` | `$500,000` |
| `above $250,000, 100 percent` | `$250,000` |

See the [worked covenant comparison](./examples/research-examples.mdx) for a taxonomy search with source checks.

## Tax clauses

Use `get_tax_clause_taxonomy` or call `suggest_clause_families` with `taxonomy: "tax_clauses"`. Pass the resulting `tax.*` IDs as `tax_standard_id` to `search_tax_clauses`. Selecting the tax representations branch or one of its descendants includes representations and warranties automatically. Other searches leave out clauses inside representations and warranties, and a note in the answer says so. Set `include_rep_warranty: false` to exclude them or `true` to include them with other filters.

To filter `search_tax_clauses` by filing date, pass a list of years in `year`. This tool does not accept date ranges. Search counts and returns a clause only if its parent section belongs to the same agreement and the same verified XML version. Check `interpretation.unrecognized_tax_standard_ids` when you filter by ID. An unknown ID matches no clauses. If you mix valid and unknown IDs, only the valid IDs can match.

Counsel filters match canonical firm names. Tax search results show the extracted counsel text, which can be blank even for a matching firm. Use `get_agreement` for canonical names by side.

For a known record, use `get_agreement_tax_clauses` or `get_section_tax_clauses`. Both tools count and return clauses from the latest verified XML. The `extraction_status` and `extraction_note` describe the whole record before filtering or pagination. A record with `found` can have an empty page. With `not_extracted`, coverage is unknown. An ID that `get_agreement` or `get_section` does not find gives the same not-found error here. Inspect the source before concluding that a provision is absent.

## Counting search results

`search_sections` counts matching **sections** in `total_count`. Before citing it, check `count_metadata.mode` and `total_count_is_approximate`. Even `count_mode: "exact"` can return an estimate after a timeout. Report `filtered_lower_bound` as a minimum. Without `count_mode: "exact"`, a keyword search returns it if more than about 1,000 sections contain the words. Report `fulltext_candidate_count` as a maximum. It counts the sections that contain the indexed words of a phrase in any order, and it can be far above the number of matches. Use `count_mode: "exact"` to request a count of the matches themselves. On an empty page past the end, a minimum of zero tells you nothing about earlier pages.

`search_tax_clauses` counts matching **clauses**, and its count can time out in the same way. The total is then a minimum (`filtered_lower_bound`). For a few minutes after a data release or a restart of the server, the total of a search without filters can be an estimate (`table_estimate`).

For **distinct agreements** in either search, request `count_mode: "exact"` and read `total_agreement_count`. If that separate count times out, the field can be absent even when `total_count` is exact. In that case, count each `agreement_uuid` once across all matching pages. Adding `page_unique_agreement_count` values can double-count agreements that span pages. Multiple agreements can describe one deal.

## Research prompts

Use `prompts/list` to see the available arguments and `prompts/get` to load a research plan. A missing required argument returns error `-32602`. Your client runs the searches.

- **Compare agreements** with `compare_agreements`. Supply two agreement UUIDs or party names. For a name, check the parties, filing date, and returned `url` before using the UUID. An SEC link can confirm a match. The tools have no URL filter.
- **Survey clause wording** with `clause_family_survey`. Call `search_agreements` with the agreement filters and the selected `standard_id` values. Its `labeled_agreement_count` is the denominator, and its `total_count` counts the agreements with the clause. Apply the same agreement filters to `search_sections` with the selected labels. Count each agreement once per variant across all pages. Skip percentages if the denominator is zero or the review is incomplete. A text search without labels can find unlabeled agreements, so use those hits only as examples.
- **Summarize filings** with `deal_trend_brief`. Use the filtered `search_agreements` count and page through `list_agreements` with the same filters for the consideration mix and counsel. If you review a sample, report its size and limit conclusions to that sample.

## Identify the release

`search_agreements`, `list_agreements`, and `search_sections` return `dump_version` by default when the server can verify its release. Match `dump_version.hash` to a published SHA-256 checksum. If the field is missing, the release is unknown. Pass `include_dump: false` to omit it.

If the hash changes between pages, start the search over. For a complete analysis across a fixed release, use the [bulk database](https://pandects.org/bulk-data).

## Corpus counts

Call `get_agreements_summary` without arguments. Record the retrieval date alongside the totals.

For a verified release, Pandects reuses section totals and lists of industry codes and deal categories for up to 60 seconds. A release change forces a fresh lookup. Party and counsel names are queried separately.

| Field | Coverage |
| --- | --- |
| `agreements` | Agreements with verified current XML. Searches and counts exclude agreements marked invalid and gated agreements awaiting verification. |
| `agreements_with_clause_labels` | Agreements that a `standard_id` filter can return, over all years and deals. |
| `agreements_with_tax_clause_labels` | Agreements that a `tax_standard_id` filter can return, over all years and deals. |
| `sections` | Indexed sections available through `search_sections`. |
| `pages` | Pages across eligible ingested filings, including those without verified current XML. Invalid filings and unverified gated agreements are excluded. |

To say how often a clause appears, call `search_agreements` with `standard_id` and divide `total_count` by `labeled_agreement_count`. That is the number of agreements with labels that match all your other filters. For example, if 150 of 5,000 labeled agreements have a go-shop, that is 3%. With a year filter, both numbers cover that year only. The totals of `search_sections` and `search_tax_clauses` count sections and tax clauses, so do not divide them by a number of agreements.

For a tax clause, call `search_tax_clauses` with `tax_standard_id` and `count_mode: "exact"`. Divide `total_agreement_count` by `labeled_agreement_count`, which is the number of agreements with tax clause labels that match all your other filters. For example, if 1,000 of 4,000 labeled agreements have a clause on tax-free reorganization treatment, that is 25%. Both numbers cover all pages, so a `page_size` of 1 is enough. Clauses inside representations and warranties do not count unless the search includes them.

The page and agreement counts cover different populations. Dividing them would give a misleading average. The [Agreement index](https://pandects.org/agreement-index) distinguishes searchable and ingested agreements. Use `get_agreement_trends` for aggregate analysis.

Without `sections`, `get_agreement_trends` returns `ownership`, and `omitted_sections` gives the number of rows in the other sections. The tool groups industries by name. For example, NAICS codes 22 and 221 both appear as Utilities. Their agreement counts and reported values add together within each year and each target and acquirer pairing. If a code has no entry in the catalog, Pandects uses its two-digit sector. If the sector is also missing, the report keeps the original code. A subsector has its own row, so the row of a sector leaves out its subsectors. For the total of a sector, use its two-digit code in `search_agreements`.

## Authentication

MCP uses browser OAuth. [Sign in through your client](./setup.md) and let it manage the bearer token. Pandects REST API keys are separate. Full agreement XML requires `agreements:read_fulltext`, except that `get_agreement` returns the [example agreement](https://pandects.org/#example) from the home page in full. Check `xml_included` and `is_redacted` when requesting XML.

### OAuth discovery and Dynamic Client Registration

Start with the [protected resource metadata](https://api.pandects.org/.well-known/oauth-protected-resource). The [authorization server metadata](https://api.pandects.org/.well-known/oauth-authorization-server) publishes the issuer and registration, authorization, and token endpoints. Use automatic client registration and the authorization code flow with PKCE (`S256`).

## Transport

Send JSON-RPC requests to `POST https://api.pandects.org/mcp`. Initialize the connection, discover tools with `tools/list`, and invoke them with `tools/call`. Read the full result from `result.structuredContent`.

The text blocks include a summary and a JSON copy of the data. If the JSON exceeds 250,000 characters, a notice replaces the copy. If your client only shows text, request a smaller page, select fewer fields, or omit the XML.

The server honors the quality weights in `Accept` for JSON and server-sent events (SSE). When the weights match, the first supported type wins. A wildcard alone selects JSON. The server sends no messages on its own, so authenticated `GET /mcp` returns `405`. Authenticated `DELETE /mcp` returns `204`.

The `initialize` response reports the same protocol version in its body and `MCP-Protocol-Version` header. For an unrecognized version the server offers its configured version, which defaults to `2025-06-18`. Send the negotiated version in the same header on later requests. The server echoes supported versions in its responses.

### Progress notifications

For progress events, put `text/event-stream` before `application/json` in `Accept` and supply `params._meta.progressToken`. A successful tool call emits start and completion notifications followed by the result. A failed call can end with an error instead of a completion event.

Read the final JSON-RPC message even when the stream opens with HTTP 200. If the database becomes unavailable after the first event, the stream ends with error `-32004` and `data.category` set to `database`. The same failure in a JSON response returns HTTP 503.

### Tool error codes

| JSON-RPC code | Next step |
| --- | --- |
| `-32602` | Check the arguments. If `data.category` is `rate_limited`, wait for `data.retry_after_seconds` before retrying. |
| `-32001` | Sign in again if the bearer token is missing or expired. |
| `-32003` | The token lacks the permission that `data.required_scope` names. Sign in again and allow it. The `WWW-Authenticate` header of a JSON response lists the scopes to ask for. |
| `-32002` | Look up the missing agreement or section ID again. |
| `-32004` | Retry a temporary server failure when `data.retryable` is true. If `data.category` is `authentication`, the server could not check the token, so do not sign in again. |
| `-32603` | The tool failed internally or returned a result that failed schema validation. Record the tool and error for a bug report. |

Use `get_server_metrics` for operational counters. Research tools are read-only. The server adds every call to the usage counts of your account, and only `submit_feedback` stores text that you write. It sends feedback to the maintainer, so omit credentials and confidential material.
