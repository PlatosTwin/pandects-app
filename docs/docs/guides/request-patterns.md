---
id: request-patterns
title: Search and retrieve agreements with the REST API
sidebar_label: Request patterns
description: Filter M&A agreements by year and clause type, retrieve sections or agreement XML by UUID, and match the dump hash to a release.
sidebar_position: 2
---

# Search and retrieve agreements with the REST API

Use [agreement search](../pandects/search-agreements.api.mdx) for one result per agreement. Use [section search](../pandects/list-sections.api.mdx) for one result per matching section. A single agreement can contain many matches.

## Read a matching section in Python

Run the [first request](./getting-started.md#first-request) with the Python 3 standard library. For each agreement, print the parties, SEC link, and an excerpt, then fetch the first matching section in full. No API key is needed.

```python
import json
from urllib.parse import urlencode
from urllib.request import urlopen


def get(path, **filters):
    url = "https://api.pandects.org/v1/" + path
    if filters:
        url += "?" + urlencode(filters, doseq=True)
    with urlopen(url, timeout=30) as response:
        return json.load(response)


page = get(
    "search/agreements",
    text_query="ticking fee",
    text_match_mode="all_terms",
    page_size=2,
)
for row in page["results"]:
    match = row["matched_sections"][0]
    print(row["target"], row["acquirer"], row["url"])
    print(match["section_title"], match["snippet"])
    section = get("sections/" + match["section_uuid"])
    print(section["xml"])
```

With `text_query`, `standard_id`, or `section_uuid`, each result gives a `match_count` and previews up to three matching sections in document order. For a year or party search alone, `match_count` is zero and `matched_sections` is empty.

## Search for wording

To get section XML directly, send the same two words to `/v1/sections`. Repeat `metadata` to get both the SEC link and filing date.

```bash
curl -G "https://api.pandects.org/v1/sections" \
  -d text_match_mode=all_terms -d page_size=2 \
  --data-urlencode "text_query=ticking fee" \
  -d metadata=url -d metadata=filing_date
```

Read `xml`, `metadata.url`, and `metadata.filing_date` on each result. Agreement search returns `url` and `filing_date` directly and rejects the `metadata` parameter.

`text_query` searches the body of a section, not its heading. A section titled “Governing Law” matches only if its body has those words too. To find a clause by its subject, use `standard_id`, which returns labeled agreements only.

Both endpoints ignore case and accents: “Société Générale” and “societe generale” find the same sections. Letters such as “ø” and “æ” are separate letters. Choose a `text_match_mode` for the words in `text_query`.

- `phrase` (default) matches consecutive words in order. Use it if you need the exact phrase “ticking fee.”
- `all_terms` requires every word in the same section, in any order.
- `any_terms` requires at least one word. It accepts up to eight terms.

In the last two modes, each word needs an indexed part of at least three characters. Common words such as “the” are excluded from the index. For a prefix, type at least three characters before the final `*`, as in `sandbag*`. A prefix that also matches a common word, such as `wit*` for “with,” needs another word in the query, and `any_terms` refuses it.

An apostrophe inside a word is part of the spelling: `borrower's` does not match “borrower.” Straight and curly apostrophes match each other, so `arm's length` also finds “arm’s length.” A contraction such as `it's` has no indexed part. Search for it in a phrase with a longer word, as in `it's successors`.

For a company, use the exact name in `target` or `acquirer`. The [MCP tool](../mcp/technical-details.md#find-agreements) `search_agreements` also accepts part of a name in `query`. On these REST endpoints, `query` or `sort_dir` returns HTTP 422. Use `sort_direction=asc` or `sort_direction=desc` to control the order.

Use `target_counsel` or `acquirer_counsel` with a canonical law firm name from `/v1/counsel`. Omit the parameter if you have no name. A blank name returns HTTP 422. To find either side in REST, run one search per side and deduplicate the results by ID. The MCP agreement tools also accept `any_counsel`.

## Search by year and clause type

Look up the `standard_id` in the [taxonomy](https://pandects.org/taxonomy) or call `/v1/taxonomy`. This request finds sections labeled Governing Law in 2023 filings.

```bash
curl -G "https://api.pandects.org/v1/sections" \
  -d year=2023 -d standard_id=ma.governing_law \
  -d page=1 -d page_size=10
```

Add `-d year=2024` alongside `-d year=2023` to include both filing years. For lists, repeat the exact parameter name for each value. Array keys such as `year[]` and `year[0]` return HTTP 422. Use a single value for `agreement_uuid`, `section_uuid`, and other scalar parameters. Conflicting values return HTTP 422.

For keyword searches, use `text_query` and `text_match_mode`. The website's `q` and `match` keys return HTTP 422.

An unknown ID matches nothing. Only some agreements have taxonomy labels, so an empty result does not rule out the clause. To search the text across labeled and unlabeled agreements, leave out `standard_id`.

```bash
curl -G "https://api.pandects.org/v1/sections" \
  --data-urlencode "text_query=choice of law" -d year=2023
```

## Filter by industry

`target_industry` and `acquirer_industry` take the NAICS codes from `/v1/naics`. A two-digit sector code also matches its subsectors. For example, `target_industry=62` finds Health Care and Social Assistance: codes 62, 621, 622, 623, and 624. NAICS splits three sectors over several codes. Send 31, 32, and 33 for all of Manufacturing, 44 and 45 for Retail Trade, and 48 and 49 for Transportation and Warehousing.

## Filter by deal details

`deal_type`, `deal_status`, `attitude`, `purpose`, `transaction_consideration`, `target_type`, and `acquirer_type` each have a short list of values. The [section search reference](../pandects/list-sections.api.mdx) gives the values of each one.

An unknown value in these filters or in the industry filters is not an error. It matches nothing, so the response has a total of 0.

## Filter by private equity involvement

Use `target_pe=true` for targets where a named private equity buyout sponsor holds a majority stake or controls the company. A minority investment alone does not qualify.

Use `acquirer_pe=true` when the buyer is a sponsor, its fund, or its acquisition vehicle. A portfolio company buying in its own name has `acquirer_pe=0`, even if its sponsor controls it.

Both filters accept `true` and `false`. Responses use `1` for yes, `0` for no, and `null` for unknown. Omit the filter to include unknowns.

## Pagination and counts

Use `page` on both search endpoints. To search tax clauses, use `/v1/tax-clauses` with `tax_standard_id` and repeat `year` for each filing year.

Keep the filters, sort order, and page size fixed. While `has_next` is true, pass `next_num` as `page`. With `text_query`, page 100 is the last page you can request. If more results remain, split the search into filing date ranges or use the [bulk download](https://pandects.org/bulk-data). Each range includes `filed_after` and excludes `filed_before`. Without `text_query`, the largest `page` value is 10,000,000.

`total_count` counts agreements on `/v1/search/agreements`, sections on `/v1/sections`, and clauses on `/v1/tax-clauses`. These searches require the agreement's latest XML to be verified. Even with `count_mode=exact`, check `total_count_is_approximate`. If it is true, `count_metadata.method` tells you what the total is.

- `filtered_lower_bound` is a minimum. The count did not finish in time. With the default `count_mode=auto`, a keyword search also returns it without a count if more than about 1,000 sections contain the words. Send `count_mode=exact` to request a count.
- `fulltext_candidate_count` is a maximum. `/v1/sections` can count the sections that contain the indexed words of a phrase in any order if there is no time to count the phrase. This number can be far above the number of matches. Send `count_mode=exact` to count the phrase itself. That count can time out for a common phrase.
- `table_estimate` is an estimate from the database.

For a [list of agreements](../pandects/list-agreements.api.mdx) without a clause or text search, use `/v1/agreements`. Pass `next_cursor` as `cursor` while `has_next` is true. This endpoint accepts up to 100 rows per page. Use `/v1/search/agreements` for `standard_id` or `text_query`.

The section list for one agreement and the tax clause lists for one agreement or section return the full list. For filtering or pagination, use the corresponding search endpoint. A misplaced filter or page parameter returns HTTP 422.

- For sections, use `/v1/sections?agreement_uuid=<id>`.
- For tax clauses, use `/v1/tax-clauses?agreement_uuid=<id>&include_rep_warranty=true` or `/v1/tax-clauses?section_uuid=<id>&include_rep_warranty=true`. Keep the flag to include representations and warranties, which the full lists include by default.

## Drill into an agreement

Replace `<agreement_uuid>` with the `agreement_uuid` from a result to [retrieve the agreement](../pandects/get-agreement.api.mdx). Use an [API key](./getting-started.md#api-keys-and-access) for the full XML.

The response always includes `year`, `target`, and `acquirer`. Each can be `null` when the filing date or a party name is unknown. Use `agreement_uuid` to join records.

```bash
curl -H "X-API-Key: $PANDECTS_API_KEY" \
  "https://api.pandects.org/v1/agreements/<agreement_uuid>"
```

## Fetch a specific section

Replace `<section_uuid>` with the ID from a section result or an agreement's `matched_sections` preview to [read just that section](../pandects/get-section.api.mdx).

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

Searches accept `standard_id` and `tax_standard_id` in any letter case. Selecting the tax representations branch or a node under it includes representations and warranties automatically. Pass `include_rep_warranty=false` to exclude them.

```bash
curl "https://api.pandects.org/v1/taxonomy"
```

For tax clauses, get IDs from `/v1/taxonomy/tax-clauses` and pass them as `tax_standard_id` to [tax clause search](../pandects/list-tax-clauses.api.mdx).
