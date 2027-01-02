# Pandects Dataset Changelog

<!-- GENERATED FILE — do not edit by hand.
     Edit bulk/changelog/changelog.yml and run
     bulk/changelog/render_changelog.py render (push_to_r2.sh does this
     automatically at release time). -->

Change history for the public Pandects database dumps, the REST API, and
the MCP surface. Machine-readable version:
<https://bulk.pandects.org/dumps/changelog.json>.

## Unreleased

158 changes: 2 breaking, 64 notable, 92 minor.

| Area | Breaking | Notable | Minor | Total |
| --- | ---: | ---: | ---: | ---: |
| Schema | – | – | 2 | 2 |
| Data | – | 3 | – | 3 |
| API | 1 | 28 | 30 | 59 |
| MCP | 1 | 25 | 44 | 70 |
| Docs | – | 1 | 10 | 11 |
| Pipeline | – | 7 | 6 | 13 |

### Breaking (2)

- **API:** REST search reports misplaced filters and invalid calendar dates.

  Common filters copied from a different endpoint now return HTTP 422 with a suggested correction. Use sort_direction and page on search endpoints and tax_standard_id on /v1/tax-clauses. The OpenAPI reference also identifies nullable section fields and removes unsupported agreement search parameters.

  **Migration:** Remove page from /v1/agreements. It used to return the first page again. Pass next_cursor from each response as cursor on the next request.

- **MCP:** MCP agreement search follows the REST filing date and tie order.

  Restart paged searches to avoid skipping or repeating agreements within a filing year. Use page for search_agreements, cursor for list_agreements, and include_xml on get_agreement. Misplaced search arguments, impossible dates, and blank label IDs now return validation errors. Single agreement metadata includes the same canonical counsel names as batch results. Tool discovery now reports the enforced scopes and batch limits.

  **Migration:** Remove cursor and include_xml from search_agreements. Omit unused taxonomy filters or pass an empty list instead of a blank string.

### Notable (64)

- **Data:** The next dataset corrects M&A and tax tags in reviewed sections.

  We added or corrected tags for secondary M&A concepts in these sections. We removed broader tags when a narrower tag covered the same evidence.

  We restored board recommendation and tax tags that stayed hidden after we removed duplicate or narrower labels. We corrected which representations concern buyers, merger subsidiaries, or targets. We also corrected the evidence for tax tags and removed timing tags from statements about accounting methods alone. In the reviewed sections, a reference to a definition alone no longer supports a tag for a substantive tax provision.

  **Tables:** `taxonomy_labeled_agreements`, `section_taxonomy_labels`, `sections`, `latest_sections_search`, `latest_sections_search_standard_ids`, `xml`, `clauses`, `tax_clause_assignments`

- **Data:** Deal details checked against their sources: 1,505 values changed in 1,284 agreements, and better sources in more than 4,000 others.

  We compared dates, prices and party details with the sources stored beside them and reviewed the cases that did not agree or that had only the agreement or an old quote as a source. We changed, filled or cleared 796 announcement dates, 88 closing dates, 503 price values (156 of them were empty), 22 deal statuses, one target name, 70 industry codes, and 25 values for purpose, private equity ownership, public status or type of consideration. Fifty-five of the industry codes were not in the 2017 industry list that the dataset uses, for example 283, 459 and 513. No industry code is outside that list now.

  We looked up the 58 deals announced from 2023 to 2025 that were marked as pending. Seven had closed and four had ended without closing. The other 47 stay pending, because we found no source that shows a final end. Nine pending deals announced in 2026 had also closed. We did not check the status of the other 316.

  A changed announcement date is the earliest day on which we found that a party disclosed the signed agreement. When that disclosure was an SEC filing, it is the filing date, and a later filing counts when we found no earlier disclosure. Most of these dates moved one to seven days later, because the earlier value was the signing day. About 160 moved earlier, often because the earlier value was the filing day. For an amended and restated agreement, the date is the day that version was first disclosed. For a private target it can be later than the closing date. Five closing dates are now empty: for three of them no source that we found gives the day, one agreement was replaced by a later one that closed, and one was terminated.

  For private targets, the cash part now includes assumed or repaid debt when the parties announced a price that includes debt and a source prints each other part or rules it out. Where no source does, the cash part stays as it was or empty, so the parts can add up to less than the total. Some totals, mostly for public targets, changed from the equity value to the value including debt that the parties announced. When the buyer already owned part of the target and the sources give the full size of that stake, we subtracted it from the announced value. Other price values changed for several reasons. Some held the amount paid at closing and now hold the amount agreed at signing. Some used a wrong share count, for example one that included shares that receive nothing. For some public targets, the cash part included debt. In others, the amount that the parties printed replaced a computed one. The parts can add up to as much as 4.5 percent more than the total, for example when the parties announced a rounded total.

  We also replaced about 2,200 older quotes for price values with a quote that prints the value, or each number it is computed from; the locator then shows the arithmetic. We replaced or removed sources that were about another deal or an earlier event, quotes that were not in the document, and links that were not usable addresses. Each new source in metadata_sources names the AI model that judged it.

  **Tables:** `agreements`

- **Data:** Comments stored as source quotes are removed: 28,782 citations now have no quote, and 2,627 have a shorter one.

  In agreements.metadata_sources, the excerpt of a citation is shown as a quotation from the source. Many excerpts were comments that an AI model wrote about the source, for example "no indication that the buyer is a private equity fund". We removed the text of the excerpts that read like such comments, in 8,561 agreements together with the shortened ones. These citations have no excerpt key now. Their link and all other keys stay, and no deal detail value changed. Most of them support private equity ownership, attitude, purpose, industry or public status.

  Many of these excerpts held a quotation followed by a comment. When a saved copy of the source contains a long enough part of the quotation word for word, we kept that part and removed the rest. In the other cases we removed the whole text, including any quotation in it. We chose the excerpts with a rule and tested it on random samples: about 1 in 15 of the other excerpts still reads like a comment or holds one, and some excerpts that were only a quotation were removed. An excerpt can still be shortened or paraphrased: check it against the link before you quote it. In the API and the MCP tools, quote is null for a citation without an excerpt.

  **Tables:** `agreements`

- **API:** GET /v1/counsel and the MCP get_counsel_catalog list only law firms named on a served agreement.

  Both used to list every stored firm name, including names that no served agreement uses, such as ones left over from corrected values. Filtering by such a name returned nothing. Firm IDs and names are otherwise unchanged, and the filter options already worked this way.

- **API:** GET /v1/tax-clauses returns tax representations without a flag when tax_standard_id names them.

  The search still leaves out clauses inside representations and warranties by default. The exception is new: when a value of tax_standard_id is the tax representations branch (tax.nav.reps) or a type below it, the default includes them for the whole request. An explicit include_rep_warranty=true or include_rep_warranty=false always applies.

- **API:** GET /v1/taxonomy/tax-clauses/counts now counts clauses inside representations and warranties.

  Each count equals the total of GET /v1/tax-clauses with the same tax_standard_id and include_rep_warranty=true. Before, the counts left these clauses out.

- **API:** The API identifies the verified database release when a new download becomes available.

  During a restore or when the release cannot be verified, the API omits X-Pandects-Dump-Hash and dump_version. A download can become available before the matching database is ready.

- **API:** REST and MCP reject invalid private equity filters instead of ignoring them.

  Use the strings "true" and "false" for target_pe and acquirer_pe. Omit a filter to include every value.

- **API:** REST and MCP searches no longer count skipped rows as matches on an empty page.

  A page beyond the last result no longer inflates the page count or the minimum number of matches after a timeout. On a complete first page, search_sections can give the exact section and agreement totals from the results. Check count_metadata before citing a total if a count times out.

- **API:** REST and MCP searches reject blank identifier filters.

  Omit unused IDs from a search. An empty or whitespace-only ID could previously return results without the intended constraint. Party name suggestions now treat percent signs and underscores as literal characters.

- **API:** REST and MCP refresh cached taxonomy matches and summaries when the serving release changes.

  A search by parent label could still use the previous release's list of child labels. Server caches now distinguish verified releases. Requests without a verified release do not share these results.

- **API:** Section and agreement searches reject stale section previews.

  If the index points to a missing, unverified, or superseded section, the affected page returns HTTP 503. MCP reports a retryable error. Try the page again later. Bulk release checks also flag missing or stale index entries.

- **API:** REST and MCP searches check the full spelling of words with internal apostrophes.

  In all_terms and any_terms, a base word alone no longer matches a requested possessive. Each term needs an indexed part. Use phrase mode with an indexed word to search for short contractions in context.

- **API:** Guest reader links now accept uppercase and lowercase section IDs.

  Agreement XML and the reader index show the same focus section and neighbors regardless of capitalization in focus_section_uuid.

- **API:** REST rejects misplaced search parameters and blank counsel names.

  Search endpoints and the section and tax clause lists for individual records return HTTP 422 when a filter or pagination option belongs to another search endpoint. For filtered lists, use the search endpoints with agreement_uuid or section_uuid. Omit unused counsel parameters. Repeat the exact parameter name for lists. Bracketed filters and website shortcuts such as q and match also return HTTP 422, as do conflicting values for single-value parameters such as agreement_uuid.

- **API:** REST and MCP searches normalize taxonomy IDs to lowercase.

  Mixed-case IDs now select the same descendants and tax representations as the IDs from the taxonomy. MCP recognizes them in its search notes.

- **API:** Industry charts combine codes that share a label.

  REST and MCP now add the agreement counts and transaction values for each industry name within a year or an industry pairing. For example, codes 22 and 221 both contribute to Utilities. As in agreement search, a code missing from the catalog uses its two-digit sector when available.

- **API:** The Agreement Index and its count check each filing against current eligibility.

  A filing can become ineligible between index refreshes. The API excludes it immediately. Publication and restore checks now require the index to contain exactly the eligible agreements with current verified XML.

  **Tables:** `agreement_index_summary`, `agreements`, `xml`

- **API:** Exclude agreements without current verified XML before counting search results.

  REST and MCP searches check agreement eligibility before pagination. This keeps a pending document on a later page from inflating the exact total on the first page while the search index updates.

  **Tables:** `agreements`, `xml`, `latest_sections_search`

- **API:** The default total of a phrase search is exact more often, and an upper bound is marked as low reliability.

  For text_match_mode=phrase, GET /v1/sections and the MCP tool search_sections could report the number of sections that contain the words of the phrase in any order. For "S&P 500" that total was 21,455, and only 12 sections contain the phrase. The total is now exact for rare phrases. For common phrases, count_metadata.method is still fulltext_candidate_count, but planning_reliability is now low, not medium. Report that total as a maximum, or send count_mode=exact to count the phrase itself. That count can time out for a very common phrase.

- **API:** Phrase searches ignore accents, as the other match modes already do.

  In GET /v1/sections, GET /v1/search/agreements, and the MCP tool search_sections, "Société Générale" and "societe generale" now find the same sections in every text_match_mode. Before, a phrase had to have the same accents as the filing. The snippet is now centered on an accented match, and matched_terms holds its spelling in the filing. Before, matched_terms was empty for such a match. The focus_terms of the MCP snippet tools ignore accents too. Letters such as ø, æ, and ł are still separate letters.

- **API:** Tax clause reads answer 404 for an agreement or section that is not served.

  GET /v1/agreements/{agreement_uuid}/tax-clauses and GET /v1/sections/{section_uuid}/tax-clauses answered 200 with an empty list for an unknown ID. They now answer 404, like the other reads of one agreement or section. The MCP tools get_agreement_tax_clauses and get_section_tax_clauses return the not-found error, not extraction_status not_extracted. A served record without tax clauses still returns an empty list.

- **API:** A keyword prefix that also matches a common word finds all its sections.

  The text index leaves out common words such as "with" and "the". The phrase "wit* prejudice" therefore missed sections with the words "with prejudice", and the total could still say that it was exact. In phrase and all_terms, another word of the query now finds the sections, and the prefix is checked in their text. This applies to GET /v1/sections, GET /v1/search/agreements, and the MCP tool search_sections.

  If no other word can carry the search, or in any_terms, such a prefix now gets the documented 422 (an invalid-arguments error in MCP). The message names the common word.

  **Migration:** Use a longer prefix, such as withh* for withhold, or add another word.

- **API:** The industry filters of REST and MCP searches also match the subsectors of a two-digit NAICS code.

  target_industry=62 now finds agreements coded 62, 621, 622, 623, or 624. Before, it found only the few agreements that store the code 62 itself. The same holds for acquirer_industry and for the industry filters on the website. Manufacturing (31, 32, 33), Retail Trade (44, 45), and Transportation and Warehousing (48, 49) need all their codes for the whole sector. Longer codes match as before. GET /v1/filter-options and the MCP tool list_filter_options now also list the sector of each code in use.

- **API:** Text searches match straight and curly apostrophes to each other.

  A search for arm's length with a straight apostrophe now also finds text printed with a curly one, and the other way around. In agreements filed in 2024, both forms find 332 sections. Before, the straight form found 15 and the curly form 317. REST, MCP, and the website use the same rule in every match mode. Excerpts, matched_terms, and focus terms treat straight and curly apostrophes and double quotes alike too.

- **API:** GET /v1/agreements and the MCP list_agreements return at most 10 agreements per page with include_xml=true.

  A larger page_size is reduced to 10, and page_size in the response shows it. Code that follows next_cursor while has_next is true still gets every agreement. Without include_xml the limit is still 100.

  **Migration:** Follow next_cursor until has_next is false. Do not assume 100 results per page.

- **API:** All API keys of one account now share one request limit.

  Each key used to have its own limit. The limits per minute are unchanged. An account can hold 25 active keys and make 50 a day. Without a key, addresses in the same IPv6 /64 network share one limit. An ID filter longer than 128 characters is now an error.

- **API:** The tax clauses of one agreement come in document order.

  GET /v1/agreements/{agreement_uuid}/tax-clauses and the MCP get_agreement_tax_clauses sorted the sections by their ID, so a client read them out of order. They now follow the document, as the section outline does. The clauses themselves are unchanged.

- **API:** First-time keyword searches are faster, and searches for common words no longer get an automatic total.

  This applies to GET /v1/sections, GET /v1/search/agreements and the MCP tool search_sections with text_query and the default count_mode=auto. If more than about 1,000 sections contain the words, total_count can be a lower bound (filtered_lower_bound), where some of these searches used to wait for an exact total or for an upper bound (fulltext_candidate_count). Rarer words still get an exact total. Use count_mode=exact to request a count. The results and their order are unchanged.

  A search for common words with text_match_mode=all_terms or any_terms on /v1/sections, sorted by year, can now return results where it used to time out with a 422.

- **API:** Section and tax clause searches without a keyword are much faster, and more totals are exact.

  This applies to GET /v1/sections, GET /v1/tax-clauses and the MCP tools search_sections and search_tax_clauses. A search by a common clause type or by a busy law firm, and a section search sorted by target or acquirer, could take longer than 20 seconds and fail with a 422. These searches now return results. The results and their order are unchanged.

  total_count is now usually exact (query_count) for a section or tax clause search without filters, and for a search by common deal filters. These totals used to be a database estimate (table_estimate) or a minimum (filtered_lower_bound). For a few minutes after a new data release or a restart, they can still be one of those.

  GET /v1/taxonomy/counts and GET /v1/taxonomy/tax-clauses/counts can answer 503 with Retry-After in those minutes, where they used to take up to a minute.

  The message of the 422 for a slow search now gives only advice that applies to the request.

- **API:** GET /v1/tax-clauses returns transaction_price_total as a number.

  It was a string such as "8250000.00". Every other endpoint already returned a number. A deal without a recorded price is still null.

  **Migration:** Code that parses the string must accept a number.

- **MCP:** MCP search_tax_clauses returns tax representations without a flag when tax_standard_id names them.

  The default is the same as in GET /v1/tax-clauses. When a value of tax_standard_id is tax.nav.reps or a type below it, the search includes clauses inside representations and warranties for the whole request. An explicit include_rep_warranty always applies.

- **MCP:** MCP list_agreements and search_tax_clauses return an interpretation block on every search with a taxonomy filter.

  Before, interpretation was present only when an ID was not recognized. Now it is present whenever standard_id (list_agreements) or tax_standard_id (search_tax_clauses) is set, and its notes say that labels cover part of the agreements. The keys unrecognized_standard_ids and unrecognized_tax_standard_ids are present only when an ID was not recognized. A client that read the presence of interpretation as an error must check these keys instead.

- **MCP:** Tax clause counts and pages use the same verified XML as the returned clauses.

  get_agreement_tax_clauses and get_section_tax_clauses exclude older revisions before counting and paging. An unknown tax_standard_id matches no clauses. When a filter mixes valid and unknown IDs, the valid IDs can still match.

- **MCP:** Company prefix searches recognize four-digit years and treat other digits as part of a name.

  In GET /v1/agreements-index and search_agreements, a query like 3 now looks for names beginning with 3. These searches and get_counsel_catalog treat percent signs and underscores as literal characters.

- **MCP:** Section outlines and counts follow the XML available for retrieval.

  Outline filters use the labels on the returned sections. Individual and batch outlines now break ties by section UUID so a truncated batch shows the same first headings as an individual request. Search notes clarify that unrecognized standard_id values stay in the filter.

- **MCP:** Agreement searches check the taxonomy label on the specified section.

  When you pass section_uuid and standard_id together to search_agreements or list_agreements, a label on another section no longer satisfies the filter.

- **MCP:** Search results identify the serving release when available.

  search_agreements, list_agreements, and search_sections now honor include_dump. The default response includes dump_version when the serving manifest is available. Set include_dump to false to omit it.

- **MCP:** MCP get_agreements_summary counts only sections visible to search.

  When an agreement becomes ineligible, section search and the summary now exclude its indexed sections together. Cached totals follow the same visibility changes even within a release.

- **MCP:** MCP section search centers excerpts on the matched wording.

  Without explicit snippet_focus_terms, search_sections now uses the same word boundaries, punctuation, and prefix matching as REST. The matched_terms field preserves the wording in the section, including completed prefixes.

- **MCP:** Agreement search reports any_counsel in its applied filters.

  The field inventory identifies the tools that support each counsel filter. Omit unused filters or pass empty lists. A blank name in a counsel list now returns a validation error.

- **MCP:** Agreement tools check taxonomy matches against the current XML.

  If a page includes an agreement whose matching labels have no section in both the search index and the current XML, search_agreements and list_agreements return a retryable error. Retry the page with the same filters.

- **MCP:** Agreement lists keep requested XML and section amounts preserve currency and scale.

  In list_agreements, selecting metadata fields no longer removes XML requested with include_xml. Full text still requires the same scope. Section tools distinguish amounts such as C$5 million and US$5 million and retain abbreviated units such as mn.

- **MCP:** Section tools preserve amounts that start with a decimal point, such as $.50 million.

- **MCP:** Keep dollar amounts together across spaces and line breaks in section text.

  The monetary_values field keeps groups of three digits when a line break interrupts an amount. It also recognizes Canadian dollar prefixes such as Cdn.$. Earlier versions could report only the leading digits or omit the currency prefix. Dates and separate share counts no longer become part of the dollar amount.

- **MCP:** Keep percentages and share quantities separate from dollar amounts in MCP results.

  For example, “above $250,000, 100 percent” now yields $250,000. The parser also checks the unit after a scale or issuer name before treating a comma as a thousands separator.

- **MCP:** Section excerpts preserve printed ligatures and handle more amounts split across pages.

  REST and MCP center excerpts on normalized matches while preserving the source spelling. Excerpt limits include ellipses. MCP recognizes a dollar amount split before a percentage explanation, such as "$1, 500,000 representing 5% of the price", an adjustment, or an individual limit. It separates cash from security counts followed by a coupon rate or "each of" in a share list. Check amounts against the original section.

- **MCP:** Deleting a Pandects account ends its MCP access.

  Existing connections, refresh tokens, and pending authorization codes stop working. The same access checks cover previously deleted accounts.

- **MCP:** MCP suggest_clause_families says when a label is broader than the concept.

  The tool called some labels a direct fit for a concept that is only a part of them. For "section 338(h)(10) election" it returned the label for all Section 338, 336, and similar elections with fit canonical. Such a match still comes first, but its fit and the coverage are now proxy, and scope_note and coverage_note say that the label is broader. Other examples are "reasonable best efforts", "HSR", "stock options", and "Form W-9". The same is true for one part of a combined label, such as "counterparts" in "Severability; Counterparts". "FIRPTA certificate" now finds the label for tax forms, and "fiduciary termination right" the label for termination to accept a superior proposal. The labels and the searches that use them did not change.

- **MCP:** The default answers of MCP list_filter_options and get_agreement_trends are much smaller.

  Without fields, list_filter_options no longer returns the long name lists: targets, acquirers, target_counsels, and acquirer_counsels. The new omitted_fields gives the number of values in each. Without sections, get_agreement_trends returns ownership only, and no longer target_industries. The new omitted_sections gives the number of rows in each section left out. The default answers fell from about 750,000 and 426,000 characters to about 30,000 each.

  **Migration:** Name the lists or sections that you need in fields or sections, for example {"sections": ["ownership", "target_industries"]}.

- **MCP:** get_counsel_catalog finds a law firm by the usual forms of its name.

  The query now ignores punctuation, accents, the difference between "and" and "&", and an ending such as LLP. "Paul Weiss", "Latham and Watkins", and "O'Melveny" returned nothing before. An empty answer now has a note that suggests one distinctive word of the name. The law firm filters on the website follow the same rule.

- **MCP:** get_agreements_summary gives the number of agreements that have taxonomy labels.

  agreements_with_clause_labels and agreements_with_tax_clause_labels count the agreements that a standard_id or tax_standard_id filter can return, over all years and deals. With standard_id, search_agreements also returns labeled_agreement_count: the labeled agreements that match the other filters. Divide total_count by it to say how often a clause appears.

- **MCP:** suggest_clause_families marks fewer matches as canonical.

  A match is canonical only if the concept is most of the label or a known name of the node. Before, one shared word was enough: "damages" was a direct fit for the waiver of consequential damages, and "vote" for the force-the-vote provision. Such matches are now a proxy. The concept_notes of get_server_capabilities agree with the tool on specific performance and antitrust efforts.

- **MCP:** search_agreements finds a company by the start of any word in its name.

  query matched only the start of a target or acquirer name, so "Kroger" and "Boeing" returned nothing for The Kroger Co. and The Boeing Co., and a buyer that was second in a list of names was missed. The query now also ignores accents, punctuation, and the difference between "and" and "&", "Company" and "Co.". Every earlier match stays. A note gives the number of matching names, and an empty answer says that it does not prove that there is no such deal and what to try next.

  Spaces do not matter (ExxonMobil finds Exxon Mobil Corp.), and the usual company endings count as one: Microsoft Corporation finds Microsoft Corp. GET /v1/filter-options/target and /v1/filter-options/acquirer match the same way, with the names that start with the query first.

- **MCP:** search_sections centers a snippet on the words that the label rests on.

  With standard_id, include_snippet=true, and no text_query or snippet_focus_terms, each snippet was the start of its section, which often does not name the subject: no snippet of 50 for ma.mae.definition named a material adverse effect. The snippet now shows the quoted words that support the label, and matched_terms holds them. If a section does not have them, the snippet stays the start of the section, and a note says so. An explicit snippet_focus_terms or a text_query works as before.

- **MCP:** MCP requests have a limit per account, and very large arguments are refused.

  An account can send about 300 requests per minute. Above that, the answer is HTTP 429 with a Retry-After header. A list argument takes up to 500 values. focus_terms and snippet_focus_terms take up to 20 terms of 200 characters each, and the concept of suggest_clause_families takes up to 300 characters.

- **Docs:** Distinguish sponsor control of a target from the role of a private equity buyer.

  The app, REST API, and MCP descriptions now distinguish the two flags. A sponsor must own a majority of the target or control it for target_pe. For acquirer_pe, the buyer must be a sponsor, its fund, or its acquisition vehicle. A portfolio company buying in its own name has acquirer_pe set to zero. This clarification leaves the data and filters unchanged.

  **Tables:** `agreements`

- **Pipeline:** Public SQL exports omit database triggers, routines, and events.

  Some triggers referred to the original database or its users and could stop an import into a new database. For earlier downloads, use the import command in the Bulk Data Schema guide to skip these triggers. The tables and their rows are unchanged.

- **Pipeline:** Keep conflicting groups of similar filings for review during ingestion.

  Every pair in a proposed group must qualify as duplicates. A match to a third filing no longer suffices to combine two distinct exhibits from one SEC filing. The rule applies within a batch and when comparing new filings with the existing corpus. The import excludes invalid filings and manually retired copies from automatic matching. It preserves both sides of open reviews and sends proposed removals of verified or processed agreements to review. Daily staging keeps each candidate until the full comparison. Filings with existing secondary links also stay available for review.

  **Tables:** `agreements`

- **Pipeline:** Keep new filings in the processing queue when regular ingestion resumes.

  Each day's filings, processing list, and progress date now commit together. After a retry, processing includes surviving agreements from earlier days even if no further SEC indexes remain to read.

  **Tables:** `agreements`

- **Pipeline:** Recognize more candidate agreements in SEC filing indexes.

  New scans read exhibit types even when descriptions only give a title. They also distinguish company names from adjacent CIKs in fixed-width form indexes. This change does not add filings to earlier releases.

- **Pipeline:** Keep both filings for review when their covers identify different counterparties.

  A buyer can sign several agreements on one date using the same form. When each cover names a party missing from the other, new scans flag the pair for review even if the two parties have unrelated names. This change does not restore or revise previous releases.

  **Tables:** `agreements`

- **Pipeline:** Keep numbers in company names when checking for duplicate agreements.

  When similar filings differ, the pipeline now requires evidence of two shared parties before it removes a copy automatically. It sends uncertain matches to review. Exact copies retain the existing checks.

  **Tables:** `agreements`

- **Pipeline:** New mixed-deal price calculations distinguish missing amounts from zero.

  A zero means a payment type is absent. It cannot complete a price when another amount is unknown. New deal reviews require a value or a cited zero for cash, stock, and assets before calculating a mixed price, even if the reviewer leaves the payment type blank. This change does not recalculate stored prices or earlier releases.

  **Tables:** `agreements`

### Minor (92)

- **Schema:** Taxonomy labels name the AI model that made them.

  section_taxonomy_labels has two new columns. model is the exact ID of the AI model that made the label. fixed_by is the model whose review changed or added it, and is NULL for the other labels. When a review changed the concept, fixed_by chose the current one and model still names the first reader. The labels themselves did not change.

  **Tables:** `section_taxonomy_labels`

- **Schema:** A citation in metadata_sources can have no quote, and new ones say whether the quote was checked.

  In agreements.metadata_sources, a citation can now have no excerpt. The link still supports the value. New citations have quote_check: exact when the quote was found word for word in the saved text of the agreement, or no saved copy when the source was not saved and the quote was not checked.

  **Tables:** `agreements`

- **API:** Search marks a timed-out count with only a lower bound as low reliability.

  Check count_metadata.method before using total_count. For filtered_lower_bound, use has_next to continue paging.

- **API:** GET /v1/search/agreements accepts sort_by=value to sort by total deal value.

  Results sort by the numeric transaction_price_total, largest first by default. Set sort_direction=asc for the smallest first. Missing values come last in both directions.

- **API:** Agreement searches with both taxonomy and deal filters avoid a slow section scan.

  The search finds matching agreements first, then counts matching sections and loads previews only for agreements on the requested page.

- **API:** Agreement search checks all matched sections on the page, including those beyond the three previews.

  GET /v1/search/agreements returns HTTP 503 if a matched section is outdated, missing from the search index, or linked to the wrong agreement. Retry the page after the index refreshes.

- **API:** Tax search and taxonomy counts require a current parent section.

  GET /v1/tax-clauses, tax taxonomy counts, and MCP search_tax_clauses exclude clauses whose parent section belongs to another agreement or XML version, or is missing.

- **API:** Section search and its exact totals require each label to match both the section and its agreement.

- **API:** The agreement detail schema allows missing years and party names.

  The OpenAPI specification for GET /v1/agreements/{agreement_uuid} now accepts null for year, target, and acquirer. These fields remain required. The API response is unchanged.

- **API:** Article text found in section search opens in the agreement reader.

  REST and MCP now recognize focus_section_uuid for text indexed directly under an article. The reader index follows the same window. Other article introductions stay hidden in redacted responses.

- **API:** REST and MCP exclude agreements marked invalid even if a verified XML version remains.

- **API:** Taxonomy counts use the same section and agreement checks as section search.

  While an index updates, a label with no matching section in that agreement no longer inflates the totals for its category or its parents.

- **API:** List dated public downloads only after all three files are available.

  GET /v1/dumps waits for the SQL archive, checksum, and manifest before listing a new public release. The latest entry links to the dated files named by the release manifest. Cached responses keep the same URLs and checksum together even when a new release goes live. If the latest manifest is unavailable, choose a dated download.

- **API:** The API and MCP can return the sources of the deal details.

  Pass include_sources=true to GET /v1/agreements/{agreement_uuid} or to the MCP tool get_agreement. The response then has sources, with a link, publication date, location, and supporting text, and uncited_fields, the deal details that have a value but no source. The text can be shortened or paraphrased, or be a comment, so check it against the link before you quote it. The data comes from metadata_sources in the agreements table, which the database download already has. Each source names a response field: for example, purchase_price.cash in the table is transaction_price_cash in sources. The model key is null when the model was not recorded, as for most sources.

- **API:** REST and MCP keyword searches no longer fail with 503 when they reach their time limit.

  MariaDB can report the limit in a different way when it ends the full-text part of a search. The API then answered "Database is unavailable". It now returns the page with the fallback total, tries the second search plan, or returns the documented 422.

- **API:** The largest page value is 10,000,000.

  Paged REST endpoints and MCP tools now refuse a larger page with their normal validation error. Before, a page too large for a database integer gave 503. The same maximum applies to limit in the MCP tool get_counsel_catalog. No search has that many pages.

- **API:** A phrase search is faster when its sort changes from date to target, acquirer, or value.

  This applies to GET /v1/sections and GET /v1/search/agreements with a phrase in text_query, and to the MCP tool search_sections. Agreement search is the only one with a sort by value. Such a request can now return an exact total_count where it returned an approximate one before. A very common phrase can still take long or return 422.

- **API:** A clause type search with a deal filter returns its total much sooner, and a slow count no longer fails the page.

  GET /v1/sections with standard_id and another filter, such as year, could take most of a minute to count its results, and then answer 503. The count now checks the filter once for each agreement, not once for each section. The totals did not change. Every count in /v1/sections, /v1/search/agreements, and /v1/tax-clauses, and in the MCP tools search_sections and search_tax_clauses, now stops after 4 seconds. The page then returns a minimum, with total_count_is_approximate true and count_metadata.method filtered_lower_bound. This already applied to keyword searches. A tax clause search without filters returns an estimate instead of a minimum, with the method table_estimate. The server tries a count that timed out again after 2 minutes, not 15. With count_mode=exact, a section search also uses a total that the server already holds after a count timed out.

- **API:** Error messages name the unknown ID, and the API reference gives the range of neighbor_sections.

  A read of an unknown agreement or section still answers 404 with the code not_found. Its message now says that no agreement or section has this ID, not that the URL is wrong. neighbor_sections accepts 0 to 5, and its error message now uses that name. The 422 for a keyword search that is too broad now suggests a filing date range for a phrase, and rarer words or a phrase search for all_terms and any_terms.

- **API:** GET /v1/agreements/{agreement_uuid}/reader-index gives anonymous callers the use count of each term.

  When is_redacted is true, each term has a new field, use_count: how often the whole agreement uses the term. The uses map still lists only the uses in visible text.

- **API:** Search excerpts show the place where the most search words stand close together.

  In all_terms and any_terms, an excerpt could show the first "fee" of a section for the search ticking fee, although the words "ticking fee" came later. The excerpts of REST, MCP, and the website now show the first place with the most words of the query. If the words are always far apart, the excerpt shows the word that the section uses least.

- **API:** The taxonomy note in search answers gives the number of labeled agreements.

  interpretation.notes of GET /v1/sections, search_sections, and search_tax_clauses with a taxonomy filter now says how many agreements have labels of that taxonomy, and that the total counts sections or tax clauses.

- **API:** The API reference and the MCP input schemas give examples that work together.

  The request form of each GET endpoint in the reference can now be sent as it is and returns data. Before, GET /v1/agreements answered 400 and two searches found nothing, because their examples contradicted each other. The input schemas of the MCP search tools no longer give those examples. No endpoint, tool, or parameter changed.

- **API:** The OpenAPI file names the optional X-API-Key header.

  A client that is generated from the file, and the request form of the API reference, can now send an API key. A request without a key stays valid. The endpoints did not change.

- **API:** GET /v1/dumps and GET /v1/changelog answer 503 when the release files are unavailable.

  This happens only when the server has no earlier copy to serve. Before, /v1/dumps answered 500, and /v1/changelog answered 200 with an empty list, as if there were no releases.

- **API:** After several slow searches, a caller runs one at a time, with a shorter time limit.

  After several slow searches in five minutes, the same account or address can run one keyword search at a time. Another one at the same time gets a 503 with Retry-After, and a search stops after about 5 seconds with the usual advice to narrow it. A search for sections or tax clauses in the order of target or acquirer follows the same rules. Without keywords, a page that takes more than 20 seconds now gets a 422 that says how to get a faster one. Before, it got a 503 after 55 seconds. The MCP search tools follow the same rules. A malformed cursor now always gets a 400.

- **API:** Pages from about row 1,000 of a filtered section search or of any tax clause search run one at a time.

  This applies to GET /v1/sections with a clause type or a deal filter, GET /v1/tax-clauses with or without a filter, and the MCP tools search_sections and search_tax_clauses. A few parallel requests for such pages could stop the API for everyone. Now each waits up to 8 seconds for its turn and can then get a 503 with Retry-After. A client that asks for one page after another still reaches the end. Earlier pages are unchanged.

- **API:** GET /v1/tax-clauses returns total_agreement_count with count_mode=exact.

  It is the number of different agreements across all pages, as in GET /v1/sections. The field is missing if that count takes too long.

- **API:** More phrase searches for common words within about a month of filings return results.

  This applies to GET /v1/sections, GET /v1/search/agreements and the MCP tool search_sections with text_match_mode=phrase, sorted by year. A phrase such as "fiduciary out", whose words are common, failed with a 422 even for one filing month. If the year and filing date filters leave at most about 10,000 sections, which is a month or more of filings, the search now has the time to read them all. Searches over longer periods work as before. A search that fails gives advice that works: search one month at a time, or, for sections, find the words in any order with text_match_mode=all_terms. The results and their order are unchanged.

- **API:** GET /v1/changelog can be cached by clients for five minutes.

  The answer now carries a Cache-Control header, as the other reference data does. The body is unchanged.

- **API:** The API reference explains the price ranges, and errors for misspelled parameters are clearer.

  Each transaction_price_* filter now says that its ranges are in US dollars and include only their lower bound. The full tool records of MCP get_server_capabilities say the same. The 422 for a name such as textQuery no longer tells you to remove brackets that the request does not have.

- **API:** The API stays available when some clients send a request or read an answer very slowly.

  A client has 60 seconds to receive an answer, where it had 120. When several clients are slow at the same time, the server can close the oldest of these connections, or answer 503 with Retry-After if the request body has not fully arrived.

- **MCP:** MCP suggest_clause_families ranks direct matches first, and extraction_status follows the new labels.

  suggest_clause_families lists canonical matches before all others, so a match can come before one with a higher score. It knows more common names, such as "choice of law", and it names the other taxonomy when only that one has a direct match. It no longer suggests ma.nav.covenants.tax (Tax Matters), which has no labels.

  In get_agreement_tax_clauses and get_section_tax_clauses, the extraction_status no_tax_clauses now means that the agreement or section has clause-family labels or non-tax clauses but no tax clauses. Before, only non-tax clauses counted.

- **MCP:** Batch lookups accept mixed-case UUIDs and hexadecimal section IDs.

  Each ID counts once, in the order of its first appearance. A difference in letter case no longer marks a matching record as missing.

- **MCP:** Search examples now demonstrate counts and prefix matches on unlabeled sections.

  Compare section and agreement totals with the same two words in REST and MCP. The sandbagging example includes unlabeled sections from filings since 2020.

- **MCP:** Repeat catalog and corpus lookups reuse results for up to one minute.

  The cache covers categorical filter values and the indexed section total. A different or unverified release forces a fresh lookup. The section total also tracks changes to the set of excluded agreements.

- **MCP:** Search tool descriptions now include assets and unknown as consideration filters.

- **MCP:** Agreement outlines distinguish available agreements with zero sections from missing agreements.

  list_agreement_sections and list_agreement_sections_batch return an empty list for an available agreement with no headings. The tax search reference also specifies how to supply filing years.

- **MCP:** The tool catalog labels response examples as excerpts. Use output_schema for required fields.

- **MCP:** Separate dollar amounts from nearby dates and share counts.

  For example, in “March 30, 150 million dollars” the monetary_values field now returns “150 million dollars.”

- **MCP:** Report database failures to MCP clients that request progress events.

  If the database becomes unavailable after a progress event, the response ends with JSON-RPC error -32004 and the original request ID.

- **MCP:** Recognize separate equity quantities with descriptive wording in MCP excerpts.

  For example, in “$1,000, 100 newly issued shares” the dollar amount is $1,000. The check also covers quoted share classes, cash-settled awards, and in-the-money options. Search, snippets, and full section batches use the same check. They also keep all digits in a fee split across lines, such as “$2, 500,000 termination fee”, and retain the scale in “US$10-million”.

- **MCP:** Distinguish cash from other consideration without relying on a list of share classes.

  When a comma and space precede a second quantity, the section tools check whether the wording continues the dollar amount. Check the original text when punctuation or line breaks leave the amount unclear.

- **MCP:** Clarify what the corpus totals count and where section results report the transaction price.

  The section search tool explains which fields appear under metadata and keeps its input descriptions short enough to display in Codex.

- **MCP:** Distinguish input filters from returned fields in the MCP field inventory.

  The inventory includes tax clause search and batch results. Section tools also preserve amounts split across lines before payment terms, such as “solely in cash,” and distinguish share counts from dollar amounts in consideration lists.

- **MCP:** Separate clause examples from counts in the MCP research prompts.

  Prompts distinguish labeled agreements from keyword examples and explain how to confirm identifiers and count filtered filings. The initialization header matches the negotiated version. Subsequent responses honor supported version headers. Unknown versions get the server default. JSON and event streams respect the quality weights in Accept.

- **MCP:** MCP results link to the agreement and section on pandects.org.

  The new pandects_url field opens the agreement on pandects.org. For a section or a tax clause, it opens the agreement at that section. The url field is still the SEC filing. The two section outline tools return one pandects_url per agreement. Append ?focusSectionUuid=&lt;section_uuid> to it to link to a section. In search_agreements and list_agreements, pandects_url is also a value for fields. If your client reports an unexpected field, reconnect so that it loads the current tool list.

- **MCP:** MCP monetary_values keeps a range such as $20–30 million together.

  A range whose two numbers share one scale is now one expression. Before, the list held only $20. A count of cash awards after an amount, as in "$1,000, 100 cash awards", no longer becomes part of the amount.

- **MCP:** MCP submit_feedback returns recorded_at with its time zone.

  recorded_at now ends in Z, because the time is in UTC, like the times in the API. A summary, detail, or suggestions text with a character that cannot be stored, such as NUL, now gets an invalid-arguments error. Before, the call failed with an internal error.

- **MCP:** A password reset disconnects the MCP apps of the account.

  After a password reset, an app must connect again and ask for consent again. An access token that an app already holds works until it expires. API keys keep working.

- **MCP:** The MCP error for an unavailable database has data.retryable true.

  The error -32004 with data.category database now tells the client to retry, as the error for a busy keyword search already did.

- **MCP:** The MCP server answers every notification with 202 and no body.

  Only notifications/initialized did. Other notifications, such as notifications/cancelled, got HTTP 200 with a JSON-RPC error, which the protocol does not allow. A message without an id is a notification, so a request must send one.

- **MCP:** MCP prompts/get returns an error if a required argument is missing.

  The error code is -32602, and the message names the arguments. Before, the prompt text held "(unspecified)" in their place. An optional argument that is missing still does.

- **MCP:** MCP tool descriptions no longer state old counts.

  get_counsel_catalog said that the full catalog has about 1,300 firms, and it has more. list_agreement_sections_batch named an old maximum of sections per agreement. The results did not change.

- **MCP:** The MCP section outlines explain a standard_id filter.

  With standard_id, list_agreement_sections and list_agreement_sections_batch now return an interpretation, as list_agreements does. Its notes say that labels cover part of the agreements, and unrecognized_standard_ids names ids that are not in the taxonomy. In the batch tool, an interpretation can now be present without unresolved_agreement_uuids.

- **MCP:** MCP searches name a filter value that matches nothing.

  For search_agreements, list_agreements, search_sections, and search_tax_clauses, interpretation.notes now names an unknown company, firm, industry code, or category, such as deal_status "completed", and the tool that finds the valid value. list_agreements and search_tax_clauses can now return an interpretation without a taxonomy filter. The notes cover the first 100 values of each filter. The results did not change.

- **MCP:** The API and the MCP server say that a text search reads section bodies, not headings.

  text_query searches the body of a section and not its article or section heading, so a section titled "Governing Law" matches only if its body has those words too. The search did not change. The text_query descriptions in REST and MCP now say so, and MCP search_sections adds a note to each text search. To find a clause by its subject, use suggest_clause_families and standard_id. Only part of the agreements have labels.

- **MCP:** retry_after_seconds in the MCP search limit is now long enough.

  The value was rounded down, so a client that waited exactly that long could be refused again.

- **MCP:** A refused MCP call names the missing permission.

  The error has data.required_scope, and the WWW-Authenticate header has error="insufficient_scope" with the scopes to ask for. No permission changed.

- **MCP:** An outage of the sign-in service answers with a retryable error.

  The error is now -32004 with retryable true and no sign-in challenge. Before, it was -32003 with reason invalid_token, so a client could send the user to sign in again. The call is still refused.

- **MCP:** MCP answers explain more of what they leave out.

  search_agreements, list_agreements, search_sections, and search_tax_clauses name an agreement_uuid or section_uuid that no search can return. search_tax_clauses says when it leaves out clauses inside representations and warranties. If the count of agreements times out, the note no longer says that all counts are exact. If an answer is too large to repeat as text, the advice fits the tool.

- **MCP:** The changelog section of get_server_capabilities sums up the latest release.

  latest_changes lists the breaking and notable changes of the latest release, 20 at most.

- **MCP:** get_counsel_catalog and get_server_capabilities refuse unknown arguments.

  Both ignored an argument with a wrong name before. get_server_capabilities also refuses a request that names only unknown sections.

- **MCP:** search_agreements can sort by deal value.

  sort_by=value sorts as GET /v1/search/agreements does, with missing values last in either direction, and adds transaction_price_total to each row.

- **MCP:** search_agreements returns deal_status, and tools without arguments refuse a filter.

  fields accepts deal_status. With sort_by=value, each row has deal_status unless fields leaves it out, and a note says that pending and cancelled deals are included if there is no deal_status filter.

  A tool that takes no arguments, such as get_agreements_summary, now refuses a search filter. Before, get_agreements_summary with a year ignored it and answered for the whole dataset.

- **MCP:** MCP texts say how text_query matches words and how to count agreements with a tax clause.

  The description of text_query in search_sections says that it matches whole words, and that pandemic* also finds "pandemics". A note in search_tax_clauses says how to find how common a tax clause is. The searches work as before.

- **MCP:** list_agreements refuses a cursor with other filters, and a reversed range is named.

  A list_agreements cursor worked with other filters than those of its first page and then skipped agreements. The call is now refused and says what to do. A cursor from before this change is refused too: start again without it.

  When year_min is later than year_max, or filed_after is not earlier than filed_before, the MCP searches still return nothing, and a note now says why.

- **MCP:** MCP answers name a law firm filter that matches no agreement.

  A search filtered by a firm that the catalog does not list returned nothing without a reason if an old row of the firm still existed. The note about unknown filter values now covers it. For a query such as "LLP", get_counsel_catalog now says that a legal form is not the name of a law firm.

- **MCP:** MCP tools for one record return its stored ID, and suggest_clause_families knows more names.

  list_agreement_sections, get_agreement_tax_clauses, get_section_tax_clauses, and get_section_snippet returned an ID as the caller typed it. They now return it in lowercase, as it is stored.

  "anti-assignment", "registration rights", "cap on indemnity", "rights agreement", and "cash on hand" now rank the right clause family first.

- **MCP:** MCP clients can register with a logo, privacy policy, or terms link.

  POST /v1/auth/oauth/register used to refuse a client that sent logo_uri, policy_uri, or tos_uri. It now ignores these fields, and the answer leaves them out. Clients that send jwks, jwks_uri, or client_secret are still refused.

- **MCP:** GET /mcp answers 405 instead of an event stream that closed at once.

  The server sends no messages on its own. The old stream ended after one empty event, so an idle client reconnected every second. It now gets 405 with "Allow: POST, DELETE" and stops asking. A request without a token still gets 401. Tool calls are unchanged.

- **MCP:** MCP get_agreement returns the example agreement in full to every signed-in caller.

  The agreement shown on the home page is open to everyone in the API. get_agreement still redacted it for a token without agreements:read_fulltext. Every other agreement still needs that permission for its full XML.

- **MCP:** MCP OAuth /authorize asks before an error sends the browser to an app that the person does not know.

  Anyone can register an app, so a link to GET /v1/auth/oauth/authorize could send a visitor to any site. For an error, the endpoint now answers 400 with a page that names the host and has a link to continue with the same error and state. It still redirects at once to a loopback address, to an app that the signed-in person has approved before, and after Deny on the consent screen. Requests without an error work as before.

- **MCP:** MCP search_tax_clauses counts the agreements that have a tax clause.

  With count_mode=exact, the answer has total_agreement_count, the number of different agreements across all pages. With tax_standard_id it also has labeled_agreement_count, the agreements with tax clause labels that match all the other filters. Divide the first by the second to say how often a tax clause appears. Before, a client had to read every page.

- **MCP:** MCP get_section_snippet can return a whole definition from a long section.

  get_section_snippet and get_section_snippets_batch now take max_chars up to 8000 (it was 1200). For a batch, max_chars times the number of section_uuids is at most 60000. An excerpt usually starts at most 400 characters before the term, and earlier when the section ends soon after it. get_sections_batch cuts long XML as before, and its answer now says how many sections it cut.

- **MCP:** MCP searches say that price and counsel filters leave out agreements without a recorded value.

  list_agreements, search_agreements, search_sections, and search_tax_clauses add one note to interpretation.notes when such a filter is set, so interpretation can now be present where it was not. The results are unchanged. The clause_family_survey prompt now takes its denominator from labeled_agreement_count, which needs one call fewer.

- **Docs:** Clarify when the API returns the release hash.

  The API can omit X-Pandects-Dump-Hash and dump_version if the release manifest is unavailable. This corrects the documentation. API behavior is unchanged.

- **Docs:** The API and bulk data references use consistent punctuation in lists.

- **Docs:** Trends and counsel rankings count agreements separately, including agreements for the same deal.

  The charts and bulk schema guide now explain that deal_count counts agreements. A transaction price can appear more than once. Column names and data are unchanged.

- **Docs:** Explain how to match API eligibility and industry grouping when analyzing the bulk tables.

  **Tables:** `xml`, `latest_sections_search`, `agreement_index_summary`, `agreement_target_industry_summary`, `agreement_industry_pairing_summary`

- **Docs:** Describe target and acquirer counsel fields as text in the bulk schema.

  The guide previously described these fields as JSON arrays. Use agreement_counsel and counsel for individual firms. The guide also identifies summary fields that require unpublished source tables. The data is unchanged.

- **Docs:** The bulk schema says what NULL means in the status columns.

  agreements.status is NULL in about half of the rows. These agreements come from the original corpus, which did not need the check that the column records, and they are served like the others. To select the agreements that the site and the API serve, join agreement_index_summary. agreements.verified is NULL in every row, and the columns that copy or count it are NULL or 0. The descriptions of paginated, gated, metadata, deal_status, and the xml status columns also say what NULL means. The data did not change.

  **Tables:** `agreements`, `xml`, `latest_sections_search`, `summary_data`, `agreement_index_summary`

- **Docs:** The bulk schema says that sections.embedding is empty.

  The schema described the column as an embedding used for semantic search. It is NULL in every row, and no search in the app, the API, or MCP uses it. The column stays, and its VECTOR type still needs MariaDB 11.7.1 or later. A release now stops if a column has no value in any row and the schema does not say so. The data did not change.

  **Tables:** `sections`

- **Docs:** The bulk schema relates taxonomy labels to taxonomy_nodes.

  tax_clause_assignments.standard_id and latest_sections_search_standard_ids.standard_id were related to the third taxonomy level only, but a label can be a node of another level. A join on that relationship lost those rows. Both now relate to taxonomy_nodes.node_id. The data did not change.

  **Tables:** `tax_clause_assignments`, `latest_sections_search_standard_ids`

- **Docs:** The API reference describes every search filter.

  deal_type, deal_status, attitude, purpose, transaction_consideration, target_type, and acquirer_type now list their values. The industry and law firm filters name the endpoint that lists theirs. The text also says that an unknown value matches nothing and gives no error. The endpoints did not change.

- **Docs:** The bulk schema names all four values of agreement_status_summary.color.

  The description left out yellow, the color of agreements that wait for an automatic processing step. It now says what gray, yellow, red, and green mean. The data is unchanged.

  **Tables:** `agreement_status_summary`

- **Pipeline:** Two articles with the same heading in one agreement no longer share a section ID.

  When both had text outside their numbered sections, only the text of the last one was in section search and in the sections table. Now each has its own section_uuid: the first keeps the old ID and a later one gets a new ID. So the old ID now returns the text of the first article, where it returned the text of the last one before. Taxonomy labels stay with the text they describe. The fix reaches an agreement the next time its XML is rebuilt. No other section_uuid changes.

- **Pipeline:** Release checks reject section labels without a matching section and agreement in the search index.

- **Pipeline:** All-time buyer medians include positive prices even if the filing year is missing.

  The next summary refresh will use all reported positive prices in each buyer and target group. Annual charts still require a filing year.

- **Pipeline:** Skip article rows that contain only page numbers or page identifiers.

  During section extraction, an article heading at the bottom of a page no longer adds an empty section before the first numbered section.

  **Tables:** `sections`

- **Pipeline:** Check the full text before merging same-day copies of an agreement.

  The duplicate check sends a similar filing to review when the complete text of the shorter copy cannot be confirmed inside the longer one. A legal description such as “a Delaware Corporation” no longer supplies a second party name.

  **Tables:** `agreements`

- **Pipeline:** New deal detail citations name the AI model that wrote them.

  In agreements.metadata_sources, each new citation has a model key with the exact model ID, for example claude-opus-5-6. Citations from before this change do not have the key, because the model was not recorded.

  **Tables:** `agreements`

## 2026-12-26 — released 2026-12-27

- Dump: `dumps/public_2026-12-26_21-31-56.sql.gz`
- SHA-256: `c6bb780060dce0ce4c6564ced53f1672fcd27480626c6b7276db1d1051f5088e`
- Stats: 34 tables, 4,520,698 total rows (per-table counts in the machine-readable changelog)

13 changes: 2 breaking, 5 notable, 6 minor.

| Area | Breaking | Notable | Minor | Total |
| --- | ---: | ---: | ---: | ---: |
| Schema | – | 1 | – | 1 |
| Data | 2 | 3 | 1 | 6 |
| API | – | – | 2 | 2 |
| MCP | – | 1 | 3 | 4 |

### Breaking (2)

- **Data:** A new taxonomy replaces the clause taxonomy and the tax clause taxonomy: every standard_id changes, and only 4,148 agreements have labels so far.

  The clause taxonomy (taxonomy_l1, _l2, _l3) and the tax clause taxonomy (tax_clause_taxonomy_l1, _l2, _l3) now hold a new provision taxonomy, release 2026.2. The tables keep their names and columns. The clause taxonomy has 351 nodes (15 branches, 54 groups and 282 concepts) instead of 172. The tax clause taxonomy has 160 nodes instead of 150. Every standard_id is new: a 16-character code such as d75eeddb4839a607 is now a readable id such as ma.notices, and a tax id such as tax.1.1.1 is now an id such as tax.rep.section_355. No old id is valid any more. A search with an old id finds nothing.

  The labels were written again from the text. A label now quotes the words that support it, and a section can have several. The new labels cover 4,148 of the 12,332 served agreements (34%), which is about 36% of the US agreements. The old labels were removed from the other agreements, so a clause-type filter returns only labeled agreements, and an agreement that is missing from the results can still contain the clause. taxonomy_labeled_agreements lists the labeled agreements. More will be added in later releases.

  392,595 sections have at least one id, against 458,562 with an old label. agreement_overview_summary.taxonomy_covered_sections is now 392,595 and taxonomy_coverage_pct is 32.4 (37.9 before).

  In sections, the ids moved: section_standard_id now holds them, as a JSON array, and section_standard_id_gold_label and gold_label_model are NULL in every row. latest_sections_search.section_standard_ids, latest_sections_search_standard_ids and the standardId attributes in xml.xml hold the same ids. The attribute keeps its form: a JSON array, or &lt;placeholder> for a section with no label.

  **Tables:** `taxonomy_l1`, `taxonomy_l2`, `taxonomy_l3`, `tax_clause_taxonomy_l1`, `tax_clause_taxonomy_l2`, `tax_clause_taxonomy_l3`, `sections`, `latest_sections_search`, `latest_sections_search_standard_ids`, `xml`, `agreement_overview_summary`

  **Migration:** Replace every stored standard_id. To find the new ids, read GET /v1/taxonomy and GET /v1/taxonomy/tax-clauses, or call MCP get_clause_taxonomy and get_tax_clause_taxonomy. In the dump, search taxonomy_nodes by label and description, for example SELECT node_id, label FROM taxonomy_nodes WHERE label LIKE '%notice%'. There is no one-to-one map from the old ids: many old categories are now split. In SQL, read sections.section_standard_id instead of sections.section_standard_id_gold_label. To count how common a clause is, divide by the agreements in taxonomy_labeled_agreements, not by all agreements.

- **Data:** Tax clauses are rebuilt from the new taxonomy: 100,588 clauses with 157,447 tax ids, against 27,776 clauses in 243 agreements before.

  clauses and tax_clause_assignments are rebuilt. A tax clause is now the paragraph of a section that holds the quote of a tax label. If the quotes of several tax labels are in one paragraph, that clause has all of their ids. For 12 clauses no single paragraph holds the quote, so the clause text is the quote. The clauses come from the labeled agreements only.

  Every clause_uuid is new. source_method has two new values, taxonomy_paragraph and taxonomy_quote, in place of paragraph_split, enumerated_split, section_title_match and whole_section_fallback. context_type keeps its two values. It is rep_warranty when the clause is in an article of representations and warranties, or when all its ids are tax representations, and operative otherwise. In tax_clause_assignments, is_gold_label is 0 and model_name is NULL in every row.

  **Tables:** `clauses`, `tax_clause_assignments`

### Notable (5)

- **Schema:** Three new tables hold the taxonomy and its labels with their quotes: taxonomy_nodes, section_taxonomy_labels and taxonomy_labeled_agreements.

  taxonomy_nodes has the 511 nodes of both parts of the taxonomy (ma for merger agreement provisions, tax for tax provisions), each with a label, a description and its parent. section_taxonomy_labels has 972,122 labels. Each points a concept at a section and gives the quote, the party it is about and a confidence rating. 895,418 are current; the others were replaced by a more specific label and have superseded_by set. taxonomy_labeled_agreements has one row for each of the 4,148 labeled agreements.

  Some columns are wider. standard_id and parent_id in taxonomy_l1, taxonomy_l2 and taxonomy_l3 go from CHAR(16) to CHAR(64). latest_sections_search.section_standard_ids goes from VARCHAR(512) to VARCHAR(2048), and its index idx_lss_standard_id now covers the first 191 characters. sections.gold_label_model, which is now always NULL, allows one more value, agent.

  **Tables:** `taxonomy_nodes`, `section_taxonomy_labels`, `taxonomy_labeled_agreements`, `taxonomy_l1`, `taxonomy_l2`, `taxonomy_l3`, `latest_sections_search`, `sections`

- **Data:** Monthly load: 136 agreements filed 2026-10-13 to 2026-12-11 added, with 14,644 searchable sections.

  Served agreements go from 12,198 to 12,332: 136 were added and 2 are no longer served. The newest served filing is 2026-12-11 (2026-10-09 in the previous release). All 136 have the deal metadata, a reader index and labels from the new taxonomy. The transaction price is empty where the filing and the public sources give none.

  **Tables:** `agreements`, `agreement_counsel`, `counsel`, `xml`, `sections`, `latest_sections_search`, `reader_index`

- **Data:** reader_index rebuilt with enricher 0.10.0: 2,488,796 cross-references in the main agreement text now link to their target, 28,447 more than at 0.9.0.

  The reader index of every served agreement was rebuilt, and each row for a served agreement's current XML now carries enricher_version 0.10.0 (0.7.0 in the previous release). Enricher 0.8.0 stopped linking a bare "Section 8" to "ARTICLE VIII" when that article holds sections 8.1, 8.2; this took the link from 11,351 references in 2,289 agreements, and in a sample about 1 in 10 of those links was right. Enricher 0.9.0 reads "Section 1. 6(c)" as Section 1.6(c); 1,263 references in 271 agreements changed, and 932 of them gained a link. Enricher 0.10.0 makes the changes below.

  Main agreement text. The body is the main agreement text, including its front matter. Each reference has a status: resolved (it links to a place in the outline, the list of articles, sections and paragraphs), section_fallback (the exact clause has no place, so it links to the section or to the nearest paragraph that has one), unresolved (it seems to cite this agreement, but no place was found) or ambiguous (more than one place fits). The body holds 3,940,063 references. 2,488,796 have a link (2,394,234 resolved, 94,562 section_fallback), against 2,460,349 at 0.9.0, and 270,339 are unresolved or ambiguous, against 340,524. Against 0.9.0, 189,902 body references in 11,667 agreements changed: 30,960 gained a link, 2,513 lost one and 31,979 point to a different place. 30,373 of the last group keep the status section_fallback, and most of them are citations with several paragraph levels: "Section 6.4(e)(ii)", where item (ii) has no place of its own, used to link Section 6.4 and now links paragraph 6.4(e). The status stays section_fallback and the linked text is the whole citation. Of the 94,562 body section_fallback references, 44,034 now link a paragraph and 50,528 a section. Clause references gained links: "clauses (i) through (xxi) of Section 6.3(b)" links to that section's clauses, and "this clause (b)" inside paragraph (b) links to that paragraph. Lost section numbers gained links (see below). Split or glued numbers gained links: "Exhibit C-1" is now one label, and "Sections 7.16-17" links to 7.16 and 7.17. "Exhibit L-1", where the filing has one heading "Exhibit L" whose title names the same document, links that heading; 39 body references gained a link this way. Of the 2,513 lost links, 2,219 are now disclosure_schedule (a citation of a disclosure schedule, which the filing does not include), such as "Section 5.03(s) of Seller's Disclosure Schedule", whose old link pointed back at the citing sentence. 182 are now external (a citation of another document, a statute or a rule), 87 are no longer references, 18 are unlocated_attachment (an exhibit, annex or schedule that the filed text does not include) and 7 are unresolved.

  Lost section numbers. In 135 agreements the filed text lost its section numbers: the headings print "Section i.. Merger.", ".1 Consideration" or "Section 1.1" in every article. The XML stays as filed. The reader infers each number from the agreement's own "this Section N.M" citations and from position, and numbers a stretch only when the count agrees. Outline nodes have a new optional boolean field, inferred. It is true on 6,094 sections and 146 articles, on the paragraphs under them and on the run-on paragraphs below (11,420 paragraphs in 154 agreements in all), and absent on every other node. The labels and link targets of these nodes use the inferred number.

  Run-on paragraph letters. In 29 agreements the paragraph letters do not restart in each section: Section 3.1 prints (a) to (c), Section 3.2 prints (d) to (g), and so on. The drafters cite the real letters, so "Section 3.02(d)" means the fourth paragraph of Section 3.2. The reader now numbers the paragraphs of such sections by position: the paragraph printed "(d)" is node 3.2(a), its text stays as filed, and the node carries inferred: true. An agreement qualifies only when at least 3 sections continue the letters of the section before, and nothing changes when its own citations fit the printed letters better. 10 of the 29 agreements also have inferred section numbers; in the other 19, 1,797 paragraphs now carry inferred: true. Against the same build without this rule, 1,618 body references that linked only the section now link the cited paragraph, 52 move to another paragraph, 85 fall back to another paragraph, 14 gain a link, and 2 that linked a wrong paragraph now link the section or nothing. A read of 96 of these changed references found 94 better, 2 the same and none worse. Among the 31,979 references above that point to a different place, 29 keep the node id they had at 0.9.0 ("s3.2(d)"), which now names another paragraph.

  Statuses. References to another agreement, a statute or a rule that were unresolved are now external, for example "Section 280G" in an agreement with no such section, or "Section 7.3 of Revenue Procedure 2004-53". 40,295 body references changed in this way. "Disclosure Statement", "Schedule of Exceptions" and a possessive name ("Seller's Disclosure Schedule") now count as a disclosure schedule. The parser no longer lists fragments of one citation as separate references: "Section 1.1502-6(a)" is one reference, and "D&O" or "U.S." is a name. 41,473 body references of 0.9.0 are gone, nearly all for this reason.

  Attached material. Back matter is the text after the body: exhibits, annexes, schedules, glossaries and indexes. The headings and contents lines of attached forms ("Section 9.1 Amendments.") are no longer references. The section numbers of an attachment with its own numbering no longer link into the main agreement; these stay unlinked, because the outline has no places for an attachment's own sections. A back-matter index of defined terms now links to the main agreement. In back matter 69,707 links were removed and 23,657 added. Most of the fall in n_xrefs comes from back matter.

  Outline and defined terms. The outline changed in 691 agreements, which now hold 228,185 nodes against 214,678 at 0.9.0. In 439 of them only attachment nodes changed (1,811 ids added, 955 removed): an attachment heading keeps its enumerators, so "SCHEDULE 3.3(a)" and "SCHEDULE 3.3(b)" are two nodes, where 0.9.0 made one node "3.3". In 84 agreements only article nodes were added (824): articles titled "VI. CONDITIONS" (678 in 70 agreements) or "ARTICLE SEVEN" (146 in 14 agreements) had no node at 0.9.0. In 114 agreements section nodes changed, with their paragraphs in 73 of them (net 3,200 more sections and 5,958 more paragraphs). These are agreements with inferred section numbers: a section that had no node, a repeated id such as "s1.6~2" or an id read from a broken number ("s5" for "5. 16") now has its inferred number. The other 54 agreements combine these changes or have run-on paragraph letters, except 4 where a paragraph that opens "Section 3.16.1 of the Company Disclosure Schedule" is no longer read as a numbered paragraph. The ids of the changed nodes differ from the previous release. Term uses do not change, and every agreement has as many defined terms as before. In 91 agreements, all with inferred section numbers, 7,509 term entries change only the name of the place of the definition, for example "body" at 0.9.0 and "Section 1.1" now.

  Quality. One reviewer read a blind sample of body references from 200 agreements. 59 of 60 links were right, and all 30 references marked external, disclosure_schedule or unlocated_attachment were right. Of 60 references without a link, 10 should have had one; the sample was drawn before the last three clause rules, which target most of these. A later read of 60 changed body references found 57 better, 2 worse and 1 the same; the 2 worse ones led to the "Exhibit L-1" rule above.

  Totals over the 12,198 served agreements, against the previous release (0.7.0): n_xrefs falls from 4,543,554 to 4,432,965, n_xrefs_resolved from 2,652,005 to 2,623,978 and n_xrefs_unresolved from 717,094 to 630,397. 11,655 agreements have a changed count. n_xrefs_resolved counts resolved and section_fallback references in the body and back matter, and n_xrefs_unresolved counts unresolved, ambiguous and unlocated_attachment references. The total of resolved references falls only because of back matter; body links rise. n_terms and n_term_uses are the same in every agreement, and text_hash and xml_version are unchanged; the terms of 91 agreements change as described above.

  **Tables:** `reader_index`

  **Migration:** No action is needed for most consumers. The reader-index endpoint's ETag includes the enricher version, so a client that caches payloads fetches the new ones. A consumer that checks outline nodes against a closed schema must allow the new optional boolean field inferred. A consumer that stores outline node ids should read them again for the 691 agreements whose outline changed.

  **Refs:** #280, #285, #286, #287, #290

- **Data:** Three more SEC lookups for transaction_price_buyer_owned filled 4 values and lowered 2 totals; 294 served agreements now hold a buyer-owned value, $281.39 billion in all.

  In the 2026-11-18 release, 7,250 served agreements had been screened for a prior stake of the buyer but not read for it. Three lookups in SEC filings then covered more of them, and readers read every agreement that a lookup flagged: a first reader, a second reader for every proposed change, and a third reader where the two did not agree or both held a field open.

  First, an EDGAR full-text search of the acquirer's own 10-K, 10-Q, 8-K, 20-F and 6-K filings, from 12 months before signing to 24 months after, for the target's name together with step-acquisition and equity-method wording such as "previously held", "step acquisition" or "equity method". It searched 5,054 of the 7,250. The other 2,196 were not covered: on 1,062 the acquirer was not found in EDGAR, on 583 it does not file periodic reports, on 418 its name matches more than one filer, 118 were signed before 2001 (full-text search starts in 2001), 14 have no target name that can be searched, and 1 was not searched. The search flagged 246 agreements. Readers found a prior stake on 9 of them, and on 1 more they could not tell whether the buyer side holds one. 2 values were filled: Mandarin Drilling / Vantage Drilling $114.26 million (Vantage held 45% and paid $139.65 million for the other 55%) and Ralph Lauren Media / Polo Ralph Lauren $175.00 million (50%, bought for $175.00 million). On 6 no source gives an accepted size, for example Factiva / Dow Jones, where one price covers three agreements. On Optichron / NetLogic the buyer held only warrants, so the row has no buyer-owned value; its total and cash leg were lowered from $80.05 million to $77.26 million, the price of the shares bought, which the signing release gives as about $77 million. On the stored stakes that the search could cover, it flagged 79 of 150, so it does not find every stake.

  Second, the deal documents outside the agreement (merger proxy, tender offer document, Schedule 14D-9, S-4, signing 8-K and release) were fetched again for agreements where sec.gov had refused them. Of the 7,250, the agreements with no document that the screen could read fell from 490 to 220. The screen was then scored again with a lower cut (3 instead of 4.5) and flagged 73 more agreements, 2 of them because of a newly fetched document. Readers found one stake: Gulf Island Fabrication / IES Holdings, 565,886 shares worth $6.79 million; the total and cash leg, which had counted those shares as paid, were lowered from $192.00 million to $185.21 million and $185.19 million.

  Third, the stake of Taiho in Cullinan Pearl, which readers had found with no size, was sized from Cullinan Oncology's 10-Q for the first quarter of 2022: Cullinan held 80% and Taiho 20% on a fully diluted basis, and Taiho paid $275 million for Cullinan's 80%, so the stake is $68.75 million. The total stays $275 million.

  In all, 8 fields changed on 5 agreements: 4 buyer-owned values filled, 2 totals and 2 cash legs lowered. 294 served agreements now hold a buyer-owned value, $281.39 billion in all, 2 of them with no total. Readers have now read the field on 5,267 of the 12,198 served agreements. On the other 6,931 no screen or lookup flagged the agreement and no reader read the field: an empty value there means that no stake was found, not that the buyer held none, and a total that is a headline for the whole company may still include the buyer's stake.

  **Tables:** `agreements`, `latest_sections_search`

- **MCP:** MCP now reports protocol version 2025-06-18 by default, and a search rate-limit error carries details in its JSON-RPC data field.

  The default MCP protocol version changes from 2025-11-05, which is not a published MCP revision, to 2025-06-18. Every /mcp response sends this value in the MCP-Protocol-Version header, and initialize returns it when the client sends no protocolVersion. A client that sends a protocolVersion still gets its own value back in initialize. The MCP_PROTOCOL_VERSION environment variable still overrides the default.

  A search call over the per-account rate limit still returns JSON-RPC -32602 with the same message. The error now also has a data object: category "rate_limited", limit ("search" for the 120 search calls per minute, "text_query" for the 30 search_sections calls with a text_query per minute), limit_per_minute, window_seconds, retry_after_seconds and retryable true. A client can use category to tell a rate limit from a bad argument. Each server worker process counts calls on its own, so an account can make up to the limit once per worker.

### Minor (6)

- **Data:** Two law firms that were listed under several names are merged: Johnston Allison & Hord and Wikborg Rein.

  The counsel table loses four rows. Johnston, Allison & Hord, P.A. and Johnston, Allison & Hord, PA join Johnston Allison & Hord. Wikborg, Rein & Co. and Wikborg Rein Advokatfirma AS join Wikborg Rein. agreement_counsel and the leaderboard and filter-option summaries use the kept name. The counsel text printed in each agreement (raw_name) does not change.

  **Tables:** `counsel`, `agreement_counsel`, `agreement_counsel_leaderboard_summary`, `agreement_filter_option_summary`

- **API:** ReaderOutlineNode has a new optional boolean field, inferred, for outline numbers the filed text does not print.

  The reader-index endpoint returns the outline of an agreement as nodes. A node now carries inferred: true when the filed text does not print its number and the reader index took the number from the agreement's own references and section order (see the reader_index entry above). The field is absent on every other node, and on every node of a payload built before enricher 0.10.0. The OpenAPI schema lists it as an optional property of ReaderOutlineNode.

  **Migration:** No action is needed, unless a client rejects unknown properties on outline nodes. Such a client must allow the optional field before the next data release.

  **Refs:** #288

- **API:** The API and the MCP tools serve an agreement only when its latest XML has passed validation.

  The serving rule used to accept a latest XML with an empty validation status, which means the XML has not been checked yet. It now requires the status "verified". The search tables behind /v1/sections follow the same rule from their next build, and the MCP list_filter_options tool now uses the shared rule, which also limits it to the latest XML version. In the 2026-11-18 release no latest XML has an empty status and only latest versions are published, so results do not change.

- **MCP:** Internal cleanup: an unused import is removed from the MCP output schema module. Tool names, arguments, results and errors do not change.

- **MCP:** Internal reorganization of the backend modules behind the MCP tools. Tool names, arguments, results and errors do not change.

  Shared backend helpers that the MCP tools use moved to new modules, and the tools now import them directly. A differential snapshot of MCP tool calls and REST responses is identical before and after the change.

- **MCP:** MCP get_counsel_catalog rejects an invalid limit or query, tools/call answers the same over JSON and SSE, and get_server_metrics counts its own call.

  get_counsel_catalog now validates its arguments. A limit that is not a positive integer (for example -1, 0, 2.0, true or "5") or a query that is not a string returns a JSON-RPC -32602 error. Before, a negative or zero limit reached the SQL LIMIT, and a value of the wrong type, such as 2.0, was ignored. Null values and unknown keys are still accepted and ignored.

  The JSON and streamed (SSE) tools/call paths now share one error mapping, so an error has the same JSON-RPC code, message and data on both. A streamed get_server_metrics call used to report the metrics as they were just before the call; it now includes the call itself, as the JSON path always did.

  NAICS industry labels in MCP results, in MCP get_agreement_trends and in REST /v1/agreement-trends now come from one cached map. The map is cached for up to 6 hours (TAXONOMY_TTL_SECONDS), so a change to the NAICS tables can take that long to show. In both trends responses, a NAICS code whose description is empty now shows the raw code instead of an empty label. All other labels are the same as before. Tool names, arguments, input schemas and result shapes do not change.

## 2026-11-18 — released 2026-11-18

- Dump: `dumps/public_2026-11-18_15-27-29.sql.gz`
- SHA-256: `4e119c7e093537a66d271744d53c3d594aa4d4e7e3f41bbad60793840e29b27e`
- Stats: 31 tables, 3,034,988 total rows (per-table counts in the machine-readable changelog)

40 changes: 7 breaking, 15 notable, 18 minor.

| Area | Breaking | Notable | Minor | Total |
| --- | ---: | ---: | ---: | ---: |
| Schema | – | 3 | 1 | 4 |
| Data | 6 | 7 | – | 13 |
| API | – | 4 | 10 | 14 |
| MCP | 1 | 1 | 6 | 8 |
| Docs | – | – | 1 | 1 |

### Breaking (7)

- **Data:** 298 previously served agreements removed: 226 filings outside the dataset's scope and 72 duplicates. agreements now holds 1,432 rows with status = 'invalid'.

  Outside the dataset's scope (226): sponsor drop-downs to a controlled MLP or affiliate, guaranties, voting and support agreements, subscription, registration-rights and note-purchase agreements, financing documents, unexecuted forms and bidder proposals, amendments, proxy statements and an option plan, and 6 side agreements rather than acquisitions (PIPEs, a recapitalization, a block share sale, a JV contribution and a financing), 167 in all.

  59 more were removed after two independent reads. 58 fail the property rule: 52 are bare property or lease packages and 6 are vehicles with no business of their own (companies that only hold property or projects). 1 is the formation of a 50/50 joint venture in which no party gains control, a side agreement rather than an acquisition. Their sections, counsel, clauses and index rows are removed, and so is the XML of all but those 6 side agreements, whose latest XML stays with status 'invalid'; the agreements row stays, with status = 'invalid', so the filing is not re-ingested.

  Duplicates (72 served): 71 originals superseded by their amended and restated version, which is now served under its own agreement_uuid, and 1 agreement filed twice (the earlier copy is kept). The agreements rows of 65 of the superseded originals and of the copy filed twice are deleted (70 agreements rows deleted in all, counting 4 duplicates from the EDGAR queue review).

  The other 6 superseded originals were removed later and keep their agreements row (5 with status 'verified', 1 with no status) and their XML, whose latest version has status 'invalid'; their sections, counsel and index rows are removed. The last of them is the Disney / Fox agreement of December 2017: the amended and restated agreement of June 20, 2018, the version in force at closing, was added and is served, and the 2017 row now has deal_status 'cancelled' and no close date.

  In the previous release no agreements row had status 'invalid'; now 1,432 do (1,118 from the EDGAR queue review, the 226 removed above, 21 rejected new filings, and 67 filings that were not served in the previous release: 66 rejected after their XML failed validation or was never built, and 1 newly served agreement later removed under the property rule).

  **Tables:** `agreements`, `xml`, `sections`, `latest_sections_search`, `latest_sections_search_standard_ids`, `agreement_counsel`, `agreement_index_summary`, `clauses`, `tax_clause_assignments`

  **Migration:** Count or join served agreements through latest_sections_search or agreement_index_summary. Do not derive them from agreements: a plain COUNT(*) includes 1,432 invalid rows and other unserved filings, status is NULL on most served agreements, so `status <> 'invalid'` drops them, and status = 'verified' does not mean served (5 of the 6 superseded originals above are among the exceptions). 70 agreement_uuid values from the previous dump no longer exist; for the 65 amended and restated replacements, look the deal up by target and acquirer. The agreement_uuid values of the other 6 superseded originals still exist in agreements but have no sections.

- **Data:** Section text and structure corrected across the corpus: of the 9,489 agreements served in both releases, 4,820 have changed words, 325 have a different number of sections and 2,580 have a changed outline; 656 keep identical section text, though their titles may differ.

  Every served XML was rebuilt with the current builder (see the refs below), and at least 1,959 agreements (1,932 of them served, 1,130 continuing) also had reviewed corrections to their heading tags, page labels or source text (29,579 text edits, 736 page-label edits).

  Main changes: (1) Page furniture is no longer served as section text: running titles, page numbers, document IDs, "Execution Version" and confidentiality legends ("confidential treatment requested ... omitted and filed separately with the Securities and Exchange Commission"), table-of-contents headers repeated on body pages and EDGAR SGML markup. Across all the changes in this entry, 329,508 words were removed from section text in continuing agreements, 4,697 agreements lost at least one word and 518 lost 50 or more.

  (2) Headings not detected before are now their own sections: final sections folded into the one before, whole articles, sections printed without a number, back-to-back headings of the same kind, and closing sections that sat on a page labeled as a signature page. 277 agreements gained sections and 48 lost some (signature pages, exhibits and schedules that had been served as the last sections, or as the first ones from a table of contents); net +597 sections. Section and article titles were cleaned (cross-references no longer read as titles, glued words split, heading periods and separator dashes dropped), which changes the outline of 2,580 agreements.

  (3) Spacing and punctuation now follow the filed page: no space before closing punctuation, split ordinals and possessives rejoined ("3 rd" -> "3rd"), glued words separated, page-text lines the HTML prints as one block joined, table rows of malformed HTML emitted once, and HTML paragraphs kept in page order. 552 continuing agreements keep the same words in the same order (only spacing, punctuation, markup or section boundaries changed); 136,459 words were added in all (rejoined tokens and recovered text, including the definitions in (5)).

  (4) A final text pass changed 257 agreements (164 continuing, 91 newly served and 2 since removed) with 5,179 text fixes, counted against the text just before that pass; the continuing ones are included in the counts above. In 210 agreements it repaired inline text (5,118 fixes): page furniture left inside sections, words split at a line break ("Sub- sidiary"), leftover Word field codes, glued references ("Section3.3"), and lost spaces and hyphens. In 44 it repaired headings and section structure (58 fixes): headings cut at an abbreviation, body text served as a title, and stray numbers or cross-references tagged as sections. In 3 it restored to the body a title, preamble and recitals that were served only with the table of contents, so those agreements now open at the start of the text.

  (5) Two builder changes were then rolled out, rebuilding 8,754 agreements. A paragraph cut by a page break is now joined into one paragraph where the builder can tell that the sentence continues, with the page number and page id that split it placed after it (about 60,000 cut paragraphs are left as two): 3,461 continuing agreements keep exactly the same words, in a different order, and in nearly all of them only those page markers moved. Stray numbers are no longer promoted to sections, titles cut at an abbreviation or running past the heading now end where the printed heading ends, definitions printed before Article 1 are served as their own article-level section (25 agreements), and table-of-contents lines left above the preamble are no longer served as text (23 agreements).

  Conventions: an article that prints no sections is served as one untitled section holding the article's text (99 agreements have no titled section at all, up from 42; 33,757 untitled sections, up from 24,913; 3,159 sections have no text, up from 2,178); a signature block printed on the same page as the last clause stays in the body; the testimonium may sit inside the last section.

  **Tables:** `xml`, `sections`, `latest_sections_search`

  **Migration:** 96.0% of section_uuid values survive: 916,755 of the 954,483 previous ids still exist. 11,699 ids in 767 continuing agreements changed (resectioned agreements) and 26,029 belong to removed agreements. Re-fetch section ids rather than joining on ids saved from the previous dump; to find changed agreements, compare sections rather than whole XMLs: no continuing XML is byte-identical, while 723,808 of the 916,755 surviving sections (79.0%) are.

  **Refs:** #175, #177, #227, #228, #229, #230, #231, #232, #233, #234, #235, #236, #237, #238, #239, #241, #242, #244, #245, #246, #248, #249, #250, #256, #257, b5a626a2, 54955dea, 5fc61492, 17706a9b

- **Data:** Deal parties and listing status corrected: acquirer changed on 4,351 and target on 3,896 of the 9,489 continuing agreements; acquirer_type on 792, target_type on 544, acquirer_pe on 216, target_pe on 429.

  Parties now follow written rules applied to the whole corpus: the acquirer and target are the parties the agreement prints (a parent counts only when the preamble names it as a party, not when it appears only as a guarantor or owner; no roll-ups to a parent found only in SEC filings), a transitory merger subsidiary gives way to the parent named as a party while a printed buying vehicle stays as printed, a sponsor buying through a vehicle is stored as the printed sponsor funds, a portfolio company buying in its own name is stored as that company, and names are as at signing. One agreement prints its target only under a code name ("Star plc"); the stored target is the real name, Synergy Health plc, from the 8-K that the agreement is attached to.

  A name the agreement prints in all capitals is stored in mixed case, and a long final suffix is stored in its short form (Corp., Inc., Ltd., Co.). A later pass set 1,626 party names on 1,511 agreements served at the time (1,484 of them are still served) to the form the agreement prints outside its all-capital lines (letter case and the comma before the suffix). Of the changes counted here, 1,749 target changes and 1,533 acquirer changes are changes of letter case, suffix form or punctuation only.

  A carve-out target is stored as the seller followed by a business tag between slashes, and the tag uses words the agreement prints. A later pass read every stored tag whose words a script could not find in the agreement and, after an independent second read, changed 679 target names: tags were rewritten in printed words, and a printed target company replaced a parent plus a tag. 1,175 served targets now carry a tag. 18 of them keep their stored tag as an exception: on 11 the agreement prints only a bare term such as "Business", so a descriptive tag stays, and on 7 the readers did not agree. Further passes removed from 139 agreements 150 name tags the agreement does not print (places in brackets and count suffixes such as "(3)"), and 67 EDGAR suffixes such as /Old/, and changed 7 acquirers after two independent reads.

  In a de-SPAC the SPAC is the acquirer and the operating company the target, even where a new holding company is printed. A check of 1,158 served agreements that print "Trust Account" or "Trust Fund" (a list that includes bank and insurance deals) found 11 de-SPAC rows that did not follow this rule: 8 stored the new public company as the acquirer, 1 stored a spelling of the SPAC that the agreement does not print, and 2 had the target and acquirer reversed (Arbe Robotics / Industrial Tech Acquisitions, and the Ardagh metal packaging business / Gores Holdings V). All 11 now store the SPAC as the acquirer. On the 2 swapped rows the types, industries, counsel and price were set again, and the price follows the de-SPAC price rule.

  A deal done under a new holding company that becomes the parent of both companies stores the combining company on the buyer's side first and the holding company second ("CIGNA Corp.; Halfmoon Parent, Inc."). The buyer's side is the combining company that is a party in the preamble and is not the stored target; on most rows the agreement prints it as the owner of the holding company at signing. The same form is used where the buyer merges into the new company, or contributes a business to a new company that it owns, and that company acquires the target. Where both companies own the holding company in equal parts (Dow / DuPont), the holding company alone is the acquirer and both companies are the target. Where the agreement prints "merger of equals" and names the new company (Great Plains Energy / Westar, MB Financial / MidCity), the new company alone is also the acquirer and both companies are the target. On the rows that store both companies as the target, the counsel of both is under target_counsel and acquirer_counsel is empty. Where the stored target owns the holding company, the other company goes first if the target's holders are paid cash or the other company takes printed control of the holding company (WWE / Endeavor). If the agreement prints neither, the owner is the buyer, which swapped the target and acquirer on Veritas DGC / Petroleum Geo-Services.

  This form was set on the largest deals (see the price entry) and then on the other served agreements that three searches of the opening text found. The first search looked for a holding-company term or two named mergers and found 389 candidates of the deal types merger, stock_acquisition and tender_offer. The second search added 665 candidates: the hits of the first search with other deal types or with SPAC words, and agreements with other wording (for example a new holding company, a common parent, or a chain of subsidiaries). The third search read more of the opening text with wider terms (for example "IrishCo") and added 303 candidates.

  A first reader read the opening text of every candidate. A second reader read each agreement that the first reader kept or could not class, 147 in all, and a third reader tried to disprove each proposed change. 46 more kept candidates of the second and third searches are de-SPACs; they had no second read, because the de-SPAC rule above governs them, and each stores the SPAC as the acquirer. Of the 147, 111 agreements changed: 103 now store the buyer's side and the holding company, and 8 store the new company alone with both companies as the target.

  36 keep their stored form (2 of them had a name corrected). The reasons are: the agreement does not have this structure; the holding company has no printed name or is not formed at signing; both companies merge into the new company and the agreement does not print "merger of equals"; the row already stored the new company alone with both companies as the target; the holding company prints the same name as its owner; the holding company is not a party to the agreement; the printed buyer itself acquires the target and the new parent only reorganizes the buyer's owners (U.S. HealthWorks / Concentra); and, on one deal, the stored target's side controls the new company and the stored price is the value of the target's shares (XTEND / JFB Construction). The searches read only the opening text, so a deal that shows the structure only later in the agreement can still be missed.

  Where a parent spins off a company and that company issues the shares in the combination, the spun-off company alone is the acquirer. On Mylan / Upjohn this swapped the target and acquirer, with their counsel: the acquirer is now Upjohn Inc.

  A printed unlisted subsidiary of a listed parent is a public acquirer; OTC-quoted companies are public; non-traded REITs and BDCs and blank-check shells without a quote are private. Most changes of substance were checked against the agreement text by an independent second read before they were written. Missing parties among the served corpus: none (all 12,198 have target and acquirer). Type coverage: target_type 12,198 and acquirer_type 12,198 of 12,198.

  target_pe now counts only named buyout-style sponsors that hold a majority or a stated control group, not venture-capital, hedge, distressed or credit funds or a minority block. All 2,004 served targets stored at 1 were reviewed for venture backing, and hedge and credit holders were then swept by manager name, so a few of those may remain: 547 were set to 0, and 203 with an unclear investor stayed at 1. The final metadata review then returned 2 of the 547 to 1 (4 more are no longer served) and set 45 other served targets from 1 to 0. Of the 541 still at 0 (475 private, 66 public), against the previous release 354 went from 1 to 0, 78 were empty, 9 were already 0 and 100 are newly served.

  The final metadata review read every agreement served at that time (11,973, plus the 6 side agreements later removed) against the agreement text and, where the text did not settle a field, SEC filings or a party's own announcement. Against the values stored just before that review, it changed at least one metadata field (parties, types, sponsor flags, prices, consideration, deal type, dates, deal status or industries) on 3,291 agreements and counsel on 334, or 3,497 agreements in all. These changes, and those of the later check of the largest deals (see the price entry), of the holding-company census and of the de-SPAC check, are included in the counts in this entry and in the price and counsel entries.

  **Tables:** `agreements`, `latest_sections_search`, `agreement_index_summary`, `agreement_filter_option_summary`

- **Data:** Deal price, consideration and dates corrected: price total changed on 4,389, filled on 675 and cleared on 363 continuing agreements; consideration type changed on 1,081; deal type changed on 664; deal status filled on 170 and changed on 170.

  Prices now mean the headline price at signing, including assumed or repaid debt and rolled equity, and as signed (not as later amended). The total is the value of what the deal acquires: shares that the buyer already holds are left out. The rules on stated per-share values, seller notes, "up to" headlines, elections and collars, de-SPAC prices and late filings below came late, and the rules on rolled equity and on shares the buyer already holds came last (see the rollover and buyer-owned rereads below). Two readers applied them first to the price rows held for a ruling (114 agreements). A full price pass then read 12,059 served agreements in four parts (see the end of this entry). Some of the finer points below were settled while that pass ran, and agreements read before a point was settled were not all read again. The other 139 served agreements are on no list of that pass, because the check of the largest deals read them (49 of them had also had a two-reader price read in the earlier, narrower passes). Every served agreement has thus had a two-reader price read, and 12,059 of the 12,198 had the full pass.

  Earnouts, CVRs and other contingent payments are in no leg. They count in the total only where a party prints the combined figure "up to $X" in the signing release or the signing 8-K, which is then stored as X.

  Rolled equity is target equity that sellers, management or other holders exchange for equity of the buyer or its parent instead of selling it. It is part of the price: transaction_price_rollover holds its value at the deal price, and transaction_price_total includes it. It is in no leg and does not change the consideration label, so a cash buyout with a rollover has the label cash. Holders who join a vehicle that an outside sponsor or another buyer controls roll equity. Holders who are themselves the controlling buyer hold buyer-owned shares, which stay out of the total. Stock of a listed acquirer is the stock leg, also where the agreement calls it a rollover; rolled equity is equity of a private buying vehicle. De-SPAC rows keep the de-SPAC rule below.

  The rollover value is a dollar amount that a party prints for the rollover at signing; else the printed count of rolled shares times the per-share deal price (the count may come from the merger proxy, a Schedule 13E-3 or a Schedule 13D filed for the deal); else a percentage of the outstanding shares that a party prints, times the printed outstanding count and the deal price; else the field is empty. An announced headline for the whole company stays the total where it covers rolled equity. Where the total is arithmetic, it is the price of the shares bought plus the rolled equity.

  Left out of the total are shares that the buyer or the holder that controls it already owns, the unsold part of a stake, and employee awards that the buyer assumes; the count of such shares or of rolled shares may come from the merger proxy or a Schedule 13D or 13E-3 where no signing source prints it. The value of shares that the buyer or the holder that controls it already owns is stored in transaction_price_buyer_owned (see the buyer-owned reread below).

  Where the stored total was a headline for the whole company that covers the buyer's stake, the total is the value of the part bought where a party prints it, else the headline less the stake where a source prints the stake's size. A headline that also covers shares of the acquirer itself is not used where the price of the shares bought is printed (GreenLight Biosciences, KnowBe4); the total is then the cash for the shares bought plus the rolled equity. Where the buyer's stake cannot be sized from printed figures, the announced headline stays the total (Jaguar Holding / PPD, $9.05 billion); a total is not emptied only because the headline covers the buyer's own shares. These rules apply to every pass, the check of the largest deals included.

  The headline comes from the signed agreement, except mainly on public-target deals, where the value the parties announced at signing takes precedence (see the separate entry on announced values). Elsewhere a stock leg is valued only where a party states a per-share value that holders get (in the signing release, an investor deck, or the agreement's own collar or reference price) and a signing source prints the share count; a market price quoted in passing does not count. A stock leg with no such value is cleared, and so is the total unless a party release states one.

  Where no single total is printed but its pieces are, the total is arithmetic on printed figures only (a per-share price times a printed share count, or cash plus separately stated assumed debt); a partial purchase is priced at what is actually bought; a served agreement that covers one part of a larger deal holds the price it prints for that part (Westcor Realty LP / Macerich: $284.4 million, not the $1.475 billion of the whole deal); the total of a leveraged joint-venture carve-out is the printed price of the stake the buyer takes (Emerald JV (Emerson Climate Technologies) / Blackstone: the $4.4 billion equity contribution that the joint signing release prints, not the $14.0 billion headline or the $9.5 billion of cash to the seller, which the venture's own debt partly funds); an agreement buying several separately printed companies lists them all as the target and sums their prices; a deal priced in a foreign currency has a USD price only where the agreement or a party's signing release prints one, and a USD value that first appears in a closing document, or a USD figure net of cash where the parties print the equity value only in the foreign currency, does not count (Leitch / Harris); one price that covers this agreement and a sister agreement, with no printed split, leaves the price fields empty (Emmis Television / SJL); a price that depends on an election, collar or cap settled after signing holds the base case or cap printed at signing, and a cash price is the base case where stock is paid only if the buyer's financing fails (KPMG Consulting AG); and a de-SPAC price is the equity value the agreement prints for the target holders' shares at the SPAC share price (usually $10.00) plus printed cash, never a pro forma or combined value; earnout shares count in no field, and cash that the target pays to buy back its own shares under separate agreements is not consideration (HeartFlow / Longview Acquisition Corp. II).

  An exchange-ratio valuation in a reverse merger or a merger of equals is not a price; a party's statement that the deal values the target at a stated amount counts. Where no party prints the equity value, an announced value net of cash acquired, or an enterprise value below the equity value, is the total. A go-private done as a company tender offer and a merger under one agreement has one price for both steps.

  Where a new holding company is the acquirer and both combining companies are the target, the total and the stock leg are empty unless a signing source prints a dollar value for the holders of each company (the total is then the sum); the value of one company's shares alone, or a combined or pro forma value, does not count. None of the 14 served rows of this form holds a total, and Cedar Fair / Six Flags keeps a cash leg that a party prints.

  Legs follow the same standard: a leg holds a dollar figure that a party prints for that leg, valued at signing, or arithmetic on printed figures, such as a per-share price times a printed share count. Printed legs may sum to up to 5% more than the total, mostly where the total is a rounded headline, and the total then stays: 12 served agreements have legs 2% to 5% above the total (for example VISX / Advanced Medical Optics, 4.4% above the rounded $1.27 billion), and none more than 5%. Where a party states the value per share that holders get for mixed consideration and prints the cash part per share, the stock leg is that value less the cash part, times the printed share count.

  A seller note, or a fixed cash payment due on a fixed date or schedule more than 90 days after closing, goes in the assets leg; deferred stock stays in the stock leg; cash plus such a payment has the consideration label mixed. A closing-date or purchase-accounting value does not count, and neither does a leg that no party prints and that is only a share or a difference of other figures. A value a party prints only in a later filing counts only when its value date is within 7 days of signing; an implied value a party prints in the proxy as of such a date counts. The exception is a fixed cash price per share: the aggregate at that price that the tender offer document prints shortly after signing counts (9 and 11 days after signing on the two deals concerned). A leg with no such figure is empty, except the 202 legs set from the announced value (next entry).

  Price total coverage among served agreements rose from 89.4% (8,752 of 9,787) to 92.0% (11,225 of 12,198). Among continuing agreements 363 totals were cleared, mostly where no party values a stock leg, and 675 were filled (89.5% -> 92.8%). The 2,709 newly served agreements have lower coverage (89.4%).

  Two later passes read the parties' signing announcement (a release, an 8-K or an investor deck) for served deals with an empty total. The first read 676 of the 1,673 served deals that then had an empty total and filled 353 (346 with a private target); 243 had no usable party figure, and 80 were held for review. The second read 485 more, each with a public target or mixed consideration, and filled 112 (105 with a private target); 304 had no usable party figure, and 69 were held for review. A second, independent reader confirmed each fill, and metadata_sources cites the source. A leg was filled only where the source prints that leg's own dollar value (166 legs in the first pass, 38 in the second). Of the 465 filled, 349 are continuing agreements: 60 count as filled and 223 as changed in this entry, 62 hold their 2026-09-09 total again, and 4 were later emptied (2 of them count as cleared). The other 116 are newly served.

  Two further passes, each with two readers, checked price legs against the standard above. The first read 504 served deals whose stock leg matched only a closing-date source and changed 395 fields on 229 of them. The second read 652 deals (legs above the total by more than 5%, cash or asset legs cited to a post-closing filing, and all-cash deals with an empty cash leg) and, with the fixes from two blind samples, changed 366 fields on 268 agreements, 343 of them price fields.

  After these passes two blind samples of 60 served agreements each were read field by field. In the second, 7 of 240 price fields and 4 of about 1,020 other fields were wrong, on 8 agreements, and those errors were corrected, apart from a few held for a ruling. Price legs are the least reliable fields.

  The maintainer then ruled on the cases that had been held (the rules above on stated per-share values, seller notes, "up to" headlines, elections and collars, de-SPAC prices and late filings). Two readers read the held rows again under these rulings, and 150 price fields changed on 114 agreements. Of the 149 deals held with an empty total in the two passes on empty totals, 43 had a total after this step and 106 were empty; after the passes below, 88 have a total and 61 are empty. 25 price fields on 23 agreements were still held for review after this step, 13 of them totals of those 149 deals. The full price pass below read 24 of the 25: the first three parts settled 1, and of the 23 fields on 21 agreements that are on the lists of the fourth part, that part changed 9; of the other 14, the stock-value reread changed 4 and 10 keep their stored value. The last 1 is on an agreement that is no longer served. None of the 25 stays held.

  The full price pass then read 12,059 served agreements in four parts. The first part read 3,075: the 3,000 filed from 2021-11-12 to 2026-10-09 whose price row no earlier two-reader pass had read, 60 filed in 2005 and 2018, and 15 whose legs exceeded the total. The second part read 5,109 more such agreements, filed from 2006-09-20 to 2021-11-10. The third part read the other 1,438 such agreements, filed from 2000-02-29 to 2006-09-15. It ran after the rule on rolled equity, so its readers also checked the rollover field. The fourth part read the 2,437 agreements, filed from 2000-05-23 to 2026-10-08, whose price row earlier, narrower two-reader passes had read. It ran after the rules on rolled equity and on shares the buyer already holds, so its readers checked all seven price fields.

  A first reader checked the total, the three legs and the consideration label against the agreement and the signing announcement. A second reader checked every proposed change. Where the two did not agree, a third reader or a final review decided.

  The first part changed 1,307 fields on 736 agreements: totals 301 changed, 53 filled and 91 cleared; cash legs 237 changed, 37 filled and 94 cleared; stock legs 70 changed, 46 filled and 127 cleared; asset legs 3 changed, 106 filled and 21 cleared; and 121 consideration labels. The second part changed 2,077 fields on 1,237 agreements: totals 541 changed (343 of them by 5% or more), 72 filled and 70 cleared; cash legs 519 changed (336 by 5% or more), 77 filled and 111 cleared; stock legs 178 changed (123 by 5% or more), 123 filled and 150 cleared; asset legs 7 changed (all by 5% or more), 71 filled and 36 cleared; and 122 consideration labels.

  These counts include 2 rows that store both companies as the target (see above) and a reread: the first part read its first agreements before the rule on implied values in the proxy was settled, so a third reader read again the 117 stock or mixed deals whose total or stock leg the first part had cleared and that were still empty. Of the 177 fields read, 155 stay empty, and 22 were filled on 18 agreements (18 stock legs and 4 totals); 1 cash leg was also filled.

  The third part changed 704 fields on 416 agreements: totals 169 changed (98 by 5% or more), 20 filled and 34 cleared; cash legs 178 changed (117 by 5% or more), 19 filled and 39 cleared; stock legs 81 changed (45 by 5% or more), 49 filled and 45 cleared; asset legs 18 filled and 8 cleared; rollover values 9 filled and 1 changed; and 34 consideration labels. 3 of these fields had been set by the rollover reread below, and a third reader decided each: the Concerto Software / Melita cash leg (now the per-share price times the shares paid in cash), the Metrologic Instruments total (now cash plus rolled equity on the signing share count) and the Quintiles Transnational rollover value. Totals that no signing source prints were cleared, for example Intermedia / WorldCom ($6.0 billion) and Dragon Systems / Lernout & Hauspie ($580 million). The total and cash leg of Mrs. Smith's Bakeries / Schwan ($240 million), which the third reader had held, were kept after a later read of the seller's own signing release, which prints the price.

  The first three parts together changed 4,063 fields on 2,369 agreements. The fourth part, with the fixes from its blind sample (below), changed 1,322 fields on 865 agreements: totals 102 changed (71 by 5% or more), 127 filled and 30 cleared; cash legs 158 changed (86 by 5% or more), 78 filled and 78 cleared; stock legs 62 changed (31 by 5% or more), 345 filled and 51 cleared; asset legs 8 changed (all by 5% or more), 82 filled and 16 cleared; rollover values 5 filled and 2 cleared; buyer-owned values 39 filled; and 139 consideration labels. The 2 cleared rollover values had been set by the rollover reread below: on A.L. Grading Contractors / Cardinal Civil Contracting the rolled amount is listed acquirer stock and is now in the stock leg ($116.9 million), and on Serena Software / Silver Lake the printed count covers only some of the holders who roll equity. Totals stay empty where no signing source that can be opened states a deal value or values the stock (Franklin Mountain Energy / Coterra, Double Eagle III / Pioneer).

  Counting each field and each agreement once, the four parts changed 5,385 fields on 3,234 agreements: totals 1,117 changed (774 by 5% or more), 268 filled and 221 cleared; cash legs 1,093 changed (737 by 5% or more), 210 filled and 321 cleared; stock legs 407 changed (263 by 5% or more), 545 filled and 355 cleared; asset legs 18 changed (16 by 5% or more), 277 filled and 81 cleared; rollover values 14 filled, 1 changed and 2 cleared; buyer-owned values 39 filled; and 416 consideration labels. 23 fields on 18 agreements were changed by both the first and the second part, 2 of them back to their earlier value; the third and fourth parts changed no agreement that an earlier part had changed. The readers most often found values from closing documents or purchase accounting, deferred payments and seller notes stored in the cash leg, legs that were only a share or a difference of other figures, "up to" headlines whose contingent part was missed, and totals that counted shares the buyer already owned.

  After the first part a blind sample of 60 of its 3,000 agreements found a price error on 2 (3 of 300 price and label fields). After the second part a blind sample of 60 of the 4,813 agreements it had read when the sample was drawn found a price error on 2 (4 of 300 price and label fields). All these errors were corrected. After the third part a blind sample of 60 of its 1,438 agreements differed from the stored row by more than 5% on 10 fields of 7 agreements; a third reader checked each against the sources and found the stored value right on all 10, so this sample found no price error (0 of 360 price and label fields, with the rollover field counted).

  After the fourth part two blind readers read a sample of 60 of its 2,437 agreements. Their reads differed from the stored row by more than 5% on 16 fields of 11 agreements; a third reader checked each against the sources and found the stored value wrong on 8 fields of 5 agreements (8 of 420 price and label fields, with the rollover and buyer-owned fields counted), which were corrected, for example the stock leg and total of the titanium dioxide business of The National Titanium Dioxide Co. (Cristal) / Tronox. On 4 of the 5 the stock leg was empty although a party prints a value of the stock in the merger proxy, the S-4 or the investor presentation, sources that the readers of the pass had not opened; this led to the stock-value reread below. In the second of the two samples taken before the pass, 5 of the 60 agreements had a price error. The samples taken after the pass measure only the agreements that the pass read.

  The largest deals were then checked separately: the 100 largest of the whole dataset and the 10 largest of each announcement year from 2015 on, by stored total, plus 30 large deals whose total was empty or had been lowered, so that a wrong empty total could not keep a deal off the list. After the fixes the list was drawn again, and two readers read the 5 further deals that entered it in the same way: 190 agreements in all, 189 of them still served (50 read in the full price pass, 49 with an earlier two-reader price read and 90 with neither). Two readers each read 13 fields against the agreement and SEC filings or a party's announcement, without seeing the stored values or each other's read. The fields are target, acquirer, both party types, deal type, announce and close date, deal status, consideration type, the total and the three legs.

  A final review read every proposed change and kept some stored values. The check changed 144 fields on 89 served agreements. For 17 of them the two reads agreed with each other against the stored value. For 121, on the first 185 agreements, a third reader decided between the two reads and the stored value. For 6, on the 5 later agreements, the final review decided. Of the 144, 114 are price and consideration fields on 75 agreements (totals 14 changed, 12 filled and 3 cleared; cash legs 15 changed, 4 filled and 6 cleared; stock legs 18 changed, 28 filled and 7 cleared; asset legs 1 changed, 2 filled and 1 cleared; 3 consideration types) and 30 are other fields (8 acquirers, 7 targets, 4 party types, 7 announce dates, 3 close dates and 1 deal status). 2 of the filled totals are stock mergers whose total the full price pass had cleared; they now hold an implied value that a party prints in the proxy as of a date within 7 days of signing. On Pfizer / Allergan the total stays the announced $160 billion and the cash leg is empty, because holders could elect cash only within a printed range.

  Before the rule on rolled equity, rolled equity was left out of the total, and the second part of the full price pass emptied totals whose announced headline covers it. A separate rollover reread then applied the rule. It read 404 served agreements that were not flagged as de-SPAC deals and that print a rollover term or had a note on rolled equity from a reader of the full price pass. The first reader found rolled equity in 207 of them; the others had no rollover (64), only employee awards that the buyer assumes (40), de-SPAC terms (39), buyer-owned shares (34), listed acquirer stock (12) or an unsold stake (8). A second reader checked every proposed change or hold (325 fields on 166 agreements: 213 confirmed, 94 rejected, 18 held). A third reader decided 116 fields on 61 agreements: the 112 that the two did not settle, 2 confirmed fields tied to them and 2 more that it found (14 set, 101 kept, 1 held). A final review decided 2 rows.

  The held field, the total of Jaguar Holding (the 2017 recapitalization of PPD by Hellman & Friedman and Carlyle), was settled later by a full price read: the stored total and cash leg rested on closing accounts, so the cash leg was cleared, the $2.0 billion deferred payment is the assets leg, and the total is the enterprise value of $9.05 billion that PPD's signing release states. That value also covers shares that the controlling sponsors keep, whose size no signing source prints. The 21 agreements with rolled equity whose field was still empty and whose sources print a percentage were then read again, and 3 got a value.

  The reread changed 233 fields on 130 agreements: 101 rollover values filled; totals 45 raised, 8 filled and 2 cleared; stock legs 17 cleared, 1 lowered and 2 filled; cash legs 20 lowered, 3 filled and 1 cleared; asset legs 1 filled and 1 cleared; and 31 consideration labels (30 mixed and 1 stock, now cash). These counts are not part of the counts of the full price pass above. On 14 of the 17 cleared stock legs the amount was rolled equity and moved to the rollover field; where the label was mixed only because of it, the label is now cash. 18 of the 20 lowered cash legs had counted rolled shares as paid in cash.

  After the third and fourth parts of the full price pass (above), which filled 14 rollover values, changed 1 and cleared 2, and the buyer-owned reread (below), which filled 2, 115 served agreements hold a rollover value, $30.19 billion in all, for example Dell / Silver Lake $3.73 billion (total raised to $24.4 billion), Kinder Morgan / GS Capital Partners $2.42 billion (total $22 billion, filled) and HCA / Bain Capital and KKR $800 million. The three totals that the second part of the full price pass had emptied are restored: Emdeon / Blackstone $3.0 billion, Worldwide Vision / Blackstone $2.825 billion and Dynacast / Partners Group $1.1 billion.

  Later readers found that 30 of the 207 agreements hold listed acquirer stock or buyer-owned shares instead of rolled equity; on one of them, Franchise Group, the buyer-owned reread then also found rolled equity of holders outside the controlling group and filled it. Of the other 177, 76 have an empty rollover field, mostly because no source prints its size at signing, so an empty field does not mean that the deal had no rollover. 1 agreement holds a rollover value and no total (StarStone U.S. Holdings), because no source prints a usable total. The reread covers only agreements that print a rollover term or that a reader of the first two parts of the full price pass flagged. The third and fourth parts read the rollover field on all their 3,875 agreements and filled 11 values outside the reread. On the 8,184 agreements of the first two parts and the 139 agreements outside the full pass, an agreement that describes a rollover in other words can have an empty rollover field.

  After the reread a blind sample of 30 of the 199 agreements, other than de-SPAC rows, where the first reader proposed no change and no second reader had looked was read by one more reader, who did not see the first read. It found a difference in a stored field on 1 agreement (1 of 180 price and label fields): Baldwin Insurance Group, where a party prints the rolled stake as a percentage. That led to the reread of the percentage rows above, which fixed it. The class of the rollover differed on 9 agreements, with no effect on a stored value.

  A buyer-owned reread then applied the rule on shares that the buyer, or the holder that controls it, already holds. A text scan of every served agreement found 715 candidates by signs such as a going-private filing under Rule 13e-3, a majority-of-the-minority vote or a stated ownership percentage of the buyer; readers' notes from the earlier passes and the rollover reread added more. The 151 candidates among the 2,437 agreements that then had only an earlier, narrower two-reader price read were left out; the fourth part of the full price pass read them later (see above). All 511 agreements with a strong sign or a reader's note were read. Of the 150 with only weaker signs, a first list of 35 was read and showed no stake, and the other 115 were read later (below).

  A first reader read each of the 546 agreements. A second reader checked every proposed change or hold (232 fields on 179 agreements: 178 confirmed, 12 rejected, 42 held). A third reader decided 51 fields on 34 agreements (15 set, 34 kept, 2 held), and a final review decided the fields still held, on 10 agreements. A blind sample of 30 of the 338 agreements where the first reader proposed no change and no second reader had looked was then read by one more reader, who did not see the first read. It agreed on whether the buyer held a stake on all 30, but on 2 it found printed figures that could size a stake the first reader had left without a size (Collateral Therapeutics / Schering, Ziggo / Liberty Global). Two routes were then settled: an implied per-share value that a party prints in the merger proxy, and the difference between a printed value of the whole company and a printed value of the part bought. All 59 agreements where a reader had found or suspected a stake and left the field empty were read again under them, with a second read of every change.

  The reread changed 198 fields on 164 agreements: 157 buyer-owned values filled; totals 9 lowered, 12 filled and 4 raised; cash legs 9 lowered and 5 filled; and 2 rollover values filled. These counts are not part of the counts of the passes above.

  The 9 lowered totals were headlines for the whole company or the price times all shares, for example Twitter / X Holdings, now $40.04 billion instead of the announced $44 billion, with $3.96 billion buyer-owned. Of the 12 filled totals, 7 hold the value of the part bought or the headline less the printed stake, and 5 hold the headline for the whole company (announced, or printed in the agreement) because the stake has no printed size. 3 of the raised totals had held a filing-fee figure for the shares bought, taken from a later filing and so not a signing value, and now hold the announced headline less the stake (where the headline includes debt, so does the total); the fourth, Franchise Group, now includes rolled equity. 8 of the 9 lowered cash legs had counted the buyer's shares as paid, and on the ninth the amount was rolled equity. Of the 190 agreements of the check of the largest deals, the reread filled a buyer-owned value on 6; only the Twitter total changed, because the other 5 already held the value of the part bought or a figure within 2% of it. The fourth part of the full price pass (above) then filled 39 more buyer-owned values and the stock-value reread (below) 4.

  A further read then covered the 115 agreements with only weaker signs. The first readers found a prior stake on 13 of them, mostly a parent that buys the public units of its own listed partnership. 9 values were filled (7 confirmed by the second reader, 1 set by a third reader and 1 by a final review), and no total changed. Of the other 4, 1 already held the value that the stock-value reread had filled, 2 are stakes that no source sizes, and on Andeavor Logistics / MPLX the parent's units are converted in the merger at their own ratio, so they are paid in the deal and are not buyer-owned. The same holds on Williams Partners / Access Midstream Partners (2014), which is not one of the 13: its first reader was not sure that a stake existed. The largest of the 9 are Williams Partners / Williams (2018) $29.47 billion, which counts the Class B units like common units, as on EQM Midstream / Equitrans, and Cheniere Energy Partners LP Holdings / Cheniere $6.59 billion. After these reads 209 served agreements held a value, $256.12 billion in all.

  The last read covered the 9,100 served agreements that were on no list of the fourth part or of the buyer-owned reads. A second text screen, with more signs (for example "already owns", "not already owned", a remaining percentage, or a buyer that is a member or partner of the target), marked 1,293 of them, and readers read all 1,293: the first readers found a prior stake on 51. The other 7,807 scored below the cut of that screen: 1,408 of them have at least one sign, in most cases a weak one such as a reference to unaffiliated holders, and the rest have none. Readers also read the 16 that have a strong sign and fell below the cut because the deal is a de-SPAC or an asset purchase; none has a stake.

  Three further screens looked for a stake that is printed only outside the agreement, and readers read every agreement that a screen flagged: Schedule 13D and 13G filings on the target by the acquirer or its group in the 10 years before signing (52 agreements, a stake on 7); notes on a stake that readers of the full price pass and of the stock-value reread had written (227 agreements, a stake on 22); and the deal documents outside the agreement, that is the merger proxy, tender offer document, Schedule 14D-9 or S-4 of a public target, and otherwise the signing 8-K and release (289 agreements flagged, 262 of them not flagged by the other screens; a stake on 24).

  60 stakes that earlier readers had left without a size were then read again under one more route: for a company with no printed unit count, such as a joint venture, an LLC or a partnership, where a party prints the percentage that the buyer side holds, the percentage it buys and the equity price of the part bought, fixed at signing, the stake is that price times the held percentage divided by the bought percentage (for example, NRG held 50% of West Coast Power and paid $205 million for the other 50%, so its stake is $205 million; that value was set in the read of the 1,293). 10 of the 60 got a value (9 by this route; 1, ESS PRISA III / Extra Space, as the printed value of the whole venture less the printed value of the part bought), for example Classified Ventures / Gannett $672.6 million and AmerGen / Exelon $276.5 million; the other 50 stay empty, mostly because the price also covers other assets, includes debt or is set only at closing (UOP / Honeywell, Global Atlantic / KKR). A second reader checked every proposed change, and a third reader decided where the two did not agree.

  The last read filled 81 buyer-owned values and lowered 20 totals that covered the buyer's stake (for example Provention Bio / Sanofi and LogMeIn / Francisco Partners); it also lowered 20 cash legs and 3 stock legs and cleared 1 cash leg, and a third reader raised 1 total to the sum of its printed legs. These counts are not part of the counts of the passes above. The largest new values are Fuji Xerox / FUJIFILM $6.6 billion (by the percentage route), TD Banknorth / Toronto-Dominion $4.20 billion and Shields Health Solutions / Walgreens $2.54 billion. On 6 tender offers of Concentra Biosciences, the shares that its controlling holder Tang Capital holds are paid in the offer like every other share, so those rows have no buyer-owned value.

  290 served agreements now hold a buyer-owned value, $281.03 billion in all, for example Avangrid / Iberdrola $11.28 billion (a parent that buys the minority of its subsidiary; total $2.55 billion). 2 of them have no total: Crestwood Midstream / Crestwood Equity (the preferred units convert into units that no party values) and EQM Midstream / Equitrans (the remaining preferred units receive preferred shares that no signing source values). Coca-Cola gives up its 34% stake in Coca-Cola Enterprises as part of the price it pays, so that row has no buyer-owned value. On McMoRan / Freeport the field holds only Freeport's own stake ($460.9 million): the McMoRan shares of Plains Exploration, which Freeport buys under a sister agreement, are bought, not held. On Azurix / Enron it holds the block of Atlantic Water Trust, which the agreement places on the buyer side. On 61 other agreements the readers of the buyer-owned reads found a prior stake that has no accepted size (on 53 no source sizes it; on 8 a second or third reader rejected the size that a reader proposed), and the readers of the fourth part found more such stakes (for example Pivotal Software / VMware); on these the field is empty, and where the total is a headline for the whole company it still includes the stake.

  The field is filled only where a reader found a prior stake and a source prints its size. The fourth part of the full price pass read the field on all its 2,437 agreements, the 151 candidates among them included. Readers thus read the field on 4,948 served agreements. On the other 7,250 (the 7,807 below the cut of the text screen, less the 541 that a later screen flagged and the 16 with a strong sign) no screen flagged the agreement, and no reader read the field; 1,301 of them have a weaker sign in the text, and 490 have no deal document that the document screen could read. The screens do not find every stake, and they overlap only in part: of the 29 stakes that the ownership filings and the readers' notes found, the document screen flagged 11 (2 of the 29 have no document). On those 7,250 rows an empty value means that no stake was found, not that the buyer held none, and a total that is a headline for the whole company may still include the buyer's stake.

  Because of the blind sample of the fourth part (above), a stock-value reread then read every served agreement with the label stock or mixed and an empty stock leg (de-SPAC rows included): 1,912 agreements (883 from the fourth part, 997 from the first three parts and 32 from the check of the largest deals). It read the 1,652 with a public acquirer first and the 260 with a private acquirer last. A first reader read each and looked for a value of the stock that a party states: in the signing release, 8-K or investor presentation; a per-share value that a party prints at signing, times a printed share count; the implied value per target share that the merger proxy, S-4, F-4 or 424B3 prints for the last trading day before the announcement (or another date within 7 days of signing), times the printed outstanding count; and, for a de-SPAC deal, the holders' shares at the SPAC share price plus printed cash. On the 260 the company that issues the shares is often private. Where it is, the stock leg holds a value only where a party prints one: a dollar amount of stock in the agreement or the release, or a deemed price per share times a printed count. The price rules did not change; the reread opened more sources.

  The first reader proposed a change or a hold on 581 agreements (17 of them among the 260). A second reader checked every proposed change or hold (871 fields on 581 agreements: 608 confirmed, 104 rejected, 159 held). A third reader decided 273 fields on 191 agreements (104 set, 165 kept, 4 held) and added 6 fields so that a row fits, and a final review decided 20 fields on 15 agreements.

  The reread changed 705 fields on 469 agreements: 458 stock legs filled; totals 201 filled and 4 changed; cash legs 31 filled, 2 changed and 2 cleared; 2 asset legs cleared; 4 buyer-owned values filled; and 1 consideration label (1 of the cleared cash legs and 1 of the cleared asset legs were a stored zero on one agreement, found by a data check). Of the 260 with a private acquirer, 13 changed (21 fields). On 195 agreements the stock value was the missing piece of the total, and both were filled. These counts are not part of the counts of the passes above. 21 of these fields had also been changed by the fourth part and 99 by the first three parts; 95 of the 99 (75 stock legs, 17 totals and 3 cash legs) had been cleared by those parts and were filled again here, from a value that a party states.

  On Flyers Energy / World Fuel Services the cash leg was cleared, because no party prints the cash alone (the release's $675 million closing payment includes the stock). On Matthews International (SGK business) / Peninsula the stock leg is the $50 million of preferred equity that the release counts in the $350 million of upfront consideration; the 40% common interest that the seller keeps is a retained stake and is in no leg. 8 agreements now hold legs 2% to 5% above the total, for example Teads / Outbrain ($1.024 billion of legs against a rounded $1 billion headline); they are among the 12 such rows named in the rules above. Still held for review with an empty field: Franklin Mountain Energy / Coterra (stock leg and total) and The Necessity Retail REIT / Global Net Lease (total; the signing deck's $4 billion may also cover the internalization of the managers under sister agreements).

  After the reread 1,453 served agreements with the label stock or mixed have an empty stock leg (1,912 before it), 248 of them with a private acquirer: apart from the 2 held rows, no party states a value of the stock in a source that the readers could open. The reread did not read again a stock leg that already held a value, and uses only values that a party prints, not a market price that a reader looked up.

  A closing blind sample then covered all four parts of the full price pass. Two blind readers, who were also told to look for a value of the stock in the investor presentation, the merger proxy and the S-4, read 60 of 12,014 of the agreements that the four parts read (the 12,059 less the 45 agreements of two lists that were left out of the sample frame), and their reads were compared with the stored rows after every change of the stock-value reread. They differed by more than 5% on 10 fields of 9 agreements. A third reader checked each against the sources and found the stored value wrong on 5 fields of 4 agreements (5 of 420 price and label fields) and right on the other 5. A final review kept 1 of the 5 (below). The other 4 fields, on 3 agreements, were corrected: JH Capital Group / Easterly Acquisition (a $1 million cash leg cleared; label mixed, now stock), ViroPharma / Shire (cash leg now $4.2 billion, the total consideration that the release states for an all-cash deal, instead of $3.30 billion) and Omthera Pharmaceuticals / Zeneca (AstraZeneca; total now $443 million, the total potential value with the contingent payments that the release states, instead of $323 million).

  The field that was kept is the stock leg of Panhandle Eastern Pipe Line / Southern Union ($38.4 million), which the stock-value reread had filled. The third reader of the sample read its per-share price as a market price. The final review kept the value, because a quarterly report that the seller's group filed within days of signing prints the signing-day share price in its statement of the value of the deal, and the legs with the assumed debt then sum to the $1.79 billion purchase price that the buyer's release states. None of the errors was an empty stock leg that a party values. These 4 fields are not part of the counts of the passes above. The five blind samples taken after the full price pass found a price error on 2, 2, 0, 5 and 3 of their 60 agreements.

  Stock price legs: 814 cleared, 1,540 changed; cash legs: 2,427 changed, 793 cleared; asset legs: 435 cleared. Of the cleared legs, 131 stock, 206 cash and 155 asset legs were stored zeros. Consideration type: 489 mixed deals are now cash and 492 now stock (a deal with one real form of payment is no longer mixed, cash plus a seller note or a fixed deferred payment is mixed, cash paid in lieu of fractional shares does not count as a second form, and cash paid to a parent before a spin-off and funded by debt that the merged company assumes counts as debt, which makes 5 deals stock); served deals marked mixed 3,193 -> 2,954 while the corpus grew by 2,411.

  Deal type: a two-step deal (a tender or exchange offer followed by a back-end merger) is now tender_offer, so 615 continuing agreements moved from merger to tender_offer. A scheme or plan of arrangement under which the buyer acquires the shares of the stored target is now stock_acquisition, while an arrangement carried out as an amalgamation of the target stays merger: after a read of each candidate, 92 served agreements moved from merger to stock_acquisition (4 of the largest deals and 88 from a sweep of the other served agreements), 30 of them continuing agreements (29 of these were merger in the previous release and 1 was tender_offer).

  Deal status: 154 empty and 125 pending deals are now complete, 34 pending and 15 empty are now 'cancelled' (a deal that went dark, delisted or passed its deadline without closing is 'cancelled', and so is a deal the parties replaced with a new agreement that closed); empty deal_status among served agreements 182 -> 3.

  Close date filled on 280, changed on 117 and cleared on 35 (it is the last closing of a staged deal, and empty where sources give only the month); announce date changed on 205 and filled on 11 (it is the announcement of the signed agreement, not of an earlier offer; for a served amended and restated agreement it is the announcement of the restated agreement, which changed 105 dates).

  **Tables:** `agreements`, `latest_sections_search`, `summary_data`, `agreement_ownership_deal_size_summary`, `agreement_ownership_mix_summary`, `agreement_buyer_type_matrix_summary`, `agreement_industry_pairing_summary`, `agreement_counsel_leaderboard_summary`

  **Migration:** Sums and medians of transaction_price_total change: 363 continuing agreements lost their total and 675 gained one. The summary tables were rebuilt from the corrected values.

  **Refs:** #179, 65a87fcb

- **Data:** transaction_price_total on 1,528 deals, 1,509 of them with a public target, was set to the value the parties announced at signing, including the debt-inclusive headline where one was stated; 1,484 still hold it; the cash and stock legs moved with it only on 240 single-form deals.

  On public-target deals, the value stated in the announcement press release or filing at signing now takes precedence over per-share arithmetic or a closing-date value when they differ by more than 5%: 1,409 totals changed and 119 were filled, measured against the value stored before this pass. The final metadata review, the later price passes, the check of the largest deals and the rollover, buyer-owned and stock-value rereads then left 43 of these totals changed and 1 cleared. Against the previous release, 1,368 changed, 91 were filled, 15 match and 1 was cleared among the 1,475 continuing agreements; the other 53 are newly served.

  Where the release states a value including assumed or repaid debt, or the deal's enterprise value, the total holds that figure, less the buyer's own stake where a source prints its size. The final metadata review also took a value from a party's own release page or investor deck where EDGAR holds none; a combined-company or pro forma value never counts. Mixed cash-and-stock deals where no party values the stock get the announced total, and the stock leg stays empty.

  On 240 single-form deals the cash or stock leg moved with the total: 17 were checked against share counts, and on the other 223 the value is at most 25% above the prior leg and can include some debt. 15 further legs were corrected from the filings. All other legs are untouched by this entry. Now 202 of the legs set from the announced value still hold it.

  These totals come from the release, not the agreement, and metadata_sources cites it. A deal with no announced value in the filer's own announcement filings (or, in the final metadata review, a party's own release page or deck) keeps its existing total, so across public targets the field holds a debt-inclusive value on some deals and an equity value on others. Other private-target deals are unchanged by this entry. The 1,475 continuing agreements are included in the price counts in the entry above. The later passes on deals with an empty total (465 filled) are described and counted in the entry above.

  **Tables:** `agreements`, `latest_sections_search`, `summary_data`, `agreement_ownership_deal_size_summary`, `agreement_ownership_mix_summary`, `agreement_buyer_type_matrix_summary`, `agreement_industry_pairing_summary`, `agreement_counsel_leaderboard_summary`

  **Migration:** transaction_price_total need not equal the sum of transaction_price_cash, transaction_price_stock, transaction_price_assets and transaction_price_rollover: it exceeds that sum by more than 1% on 2,760 served agreements (10 of them hold a rollover value and no leg) and falls below it by more than 1% on 31 (by 2% to 5% on 12 of them, and by more than 5% on none). Do not test total = cash + stock + assets + rollover, and do not treat the gap as an exact debt figure: an empty leg or an empty rollover field also leaves a gap. The legs are the closest measure of what holders receive in cash, stock and assets, with three limits: on the 202 deals above the leg holds the announced value; a leg is empty where no party prints a value for it at signing (the stock leg on 636 served mixed deals that have a total); and 363 served deals with a total have no legs (10 of them hold a rollover value). No field gives a like-for-like equity value across all deals. Sums and medians of deal value change; the summary tables were rebuilt from the new values.

- **Data:** Counsel rebuilt from each agreement's notices section: counsel changed on 1,636 continuing agreements and filled on 238; links 18,619 -> 24,818, firms with a link 1,398 -> 1,812 (the counsel table holds 1,910 rows; 98 have no link).

  Counsel is the law firm the agreement's notices clause copies for each side ("with a copy, which shall not constitute notice, to"). Strings that joined two firms were split, variants, renames and offices of one firm were folded into one counsel row (never across a merger of two firms), and counsel that appears only elsewhere was dropped. 17 continuing agreements lost all counsel (the notices name none). Served agreements with any counsel: 9,208 of 9,787 (94.1%) -> 11,672 of 12,198 (95.7%).

  **Tables:** `agreement_counsel`, `counsel`, `agreements`, `latest_sections_search`, `agreement_filter_option_summary`, `agreement_counsel_leaderboard_summary`

  **Migration:** counsel_id values are stable for the 1,211 firms in both releases (no renames). 187 ids from the previous dump no longer exist, and none has a forwarding row. 162 of them were retired when variants of one firm were folded together or strings that joined two firms were split. The other 25 are firms that exist again under a new id with the same canonical_name (for example Milbank, 306 -> 2088); match these by canonical_name. 699 ids are new, and 25 of them are those re-created firms.

  **Refs:** f341db34

- **MCP:** MCP tools are tuned for progressive tool discovery in Claude and Codex: self-contained descriptions, standard annotations, a task-to-tool map in the instructions, a compact get_server_capabilities default, and result data in the text content.

  Clients that load tool definitions on demand (tool search) show the model only tool names and the server instructions up front, then one tool at a time. Each tools/list description now ends with that tool's "Use when" guidance and an "Avoid" list, which before lived only in annotations and get_server_capabilities.

  annotations now carries only the standard MCP hints (title, readOnlyHint, destructiveHint, idempotentHint, openWorldHint); the custom selectionHint, negativeGuidance, pagination and requiredScopes keys are gone, with scopes and pagination moved to _meta as pandects/requiredScopes and pandects/pagination. Each tool gains a title, the non-standard top-level examples field is removed from tools/list, and filter arguments that had no description now have one. The initialize instructions map every tool to the job it does.

  get_server_capabilities with no arguments now returns a compact index (server, auth_help, changelog, a new one-line-per-tool tool_index, workflows, and sections_available); field_inventory, concept_notes and tool_limitations must be requested by name, and a new tool_names argument narrows the per-tool sections.

  Tool results now carry the data as JSON in a second text block after the one-line summary, so clients that show the model only content (not structuredContent) get the data too; results over 250,000 characters get a short note there instead. The pandects://capabilities resource returns the same compact index.

  On search_sections, search_agreements, list_agreements and search_tax_clauses, argument descriptions are shorter so each input schema fits the 5,000 bytes Codex allows before it strips all of them, and transaction_price_stock, transaction_price_cash and transaction_price_assets no longer repeat the bucket enum, nor do the new transaction_price_rollover and transaction_price_buyer_owned (their labels are the ones on transaction_price_total; other values are still rejected). search_agreements no longer advertises cursor or include_xml, which it accepted but ignored. get_server_capabilities reports unknown section names under unrecognized_sections.

  **Migration:** Clients that read annotations.requiredScopes or annotations.pagination should read _meta["pandects/requiredScopes"] and _meta["pandects/pagination"]. Pass sections=["field_inventory", "concept_notes", "tool_limitations"] to get_server_capabilities to get the sections the old default included.

### Notable (15)

- **Schema:** latest_sections_search.target and .acquirer widened from varchar(512) to varchar(1024); their two indexes now cover the first 600 characters.

  Some acquirer lists (sponsor consortia and their printed funds) are longer than 512 characters; the longest served acquirer is now 882 characters and 7 served agreements exceed 512 in one of the two columns (6 acquirers, 1 target). idx_lss_target_section and idx_lss_acquirer_section are now (target(600), section_uuid) and (acquirer(600), section_uuid) instead of full-column indexes. agreements.target and .acquirer (varchar(2048)) are unchanged.

  **Tables:** `latest_sections_search`

  **Migration:** A plain restore of the dump needs no action, because the dump creates the table with the new definition. If you load the data into a table you created yourself, change the columns and the indexes together first; a full index on varchar(1024) is too long for InnoDB in utf8mb4: `ALTER TABLE latest_sections_search DROP INDEX idx_lss_target_section, DROP INDEX idx_lss_acquirer_section, MODIFY target varchar(1024) NULL, MODIFY acquirer varchar(1024) NULL, ADD INDEX idx_lss_target_section (target(600), section_uuid), ADD INDEX idx_lss_acquirer_section (acquirer(600), section_uuid);` With the old varchar(512) columns, the rows of those 7 agreements fail to load, or are cut at 512 characters outside strict SQL mode. Equality and prefix lookups return the same rows as before, but sorting on these columns can no longer be read from the index.

- **Schema:** New column transaction_price_rollover in agreements and latest_sections_search, also served by the REST API and the MCP tools; transaction_price_total now includes rolled-over equity.

  transaction_price_rollover is DECIMAL(18,2), placed after transaction_price_assets. It holds the value, in USD at the deal price, of target equity that sellers, management or other holders exchange for equity of the buyer or its parent instead of selling it. It is part of transaction_price_total. It is not part of the cash, stock or assets legs, and it does not change transaction_consideration: a cash buyout with a management rollover stays cash. It is null when the deal has no rollover or when no source prints its size. The REST API returns it on agreement and section rows and accepts it as a price-bucket filter, like transaction_price_assets. The MCP tools return it, accept it as a filter argument, and list its buckets in list_filter_options under transaction_price_rollovers.

  **Tables:** `agreements`, `latest_sections_search`

  **Migration:** A plain restore of the dump needs no action. If you load the data into a table you created yourself, add the column after transaction_price_assets first.

- **Schema:** New column transaction_price_buyer_owned in agreements and latest_sections_search, also served by the REST API and the MCP tools; it is not part of transaction_price_total.

  transaction_price_buyer_owned is DECIMAL(18,2), placed after transaction_price_rollover. It holds the value, in USD at the deal price, of target shares that the acquirer, or the holder that controls the acquirer, already holds before the deal: for example a parent that buys the minority of its subsidiary, a controlling holder that takes its company private, or a bidder's prior stake. It is not part of transaction_price_total, which is the value of what the deal acquires, and it is not part of the cash, stock or assets legs. Where the stake is sized, the implied value of the whole company is transaction_price_total plus this column; the total may include debt where the price rules put debt in the total. It does not change transaction_consideration.

  It is null when no reader found a prior stake or when no source prints its size. In this release 290 served agreements hold a value. Readers read this field on 4,948 of the 12,198 served agreements: the 2,437 of the fourth part of the full price pass and the agreements that text screens, ownership filings, earlier readers' notes and deal documents marked for the buyer-owned reads (see the price entry). On the other 7,250 no screen flagged the agreement and no reader read the field; there an empty value means that no stake was found, not that the buyer held none. The price reviews leave it empty on de-SPAC rows, and the extraction prompt tells the model to leave it empty there; no check in the code enforces this.

  The REST API returns it on agreement and section rows and accepts it as a price-bucket filter, like transaction_price_rollover. The MCP tools return it, accept it as a filter argument, and list its buckets in list_filter_options under transaction_price_buyer_owned. In the MCP input schemas, the stock, cash, assets and rollover price filters no longer have their own descriptions; the description of transaction_price_total says that every price filter takes its labels. The buyer-owned filter keeps a short description because it is not part of the total.

  **Tables:** `agreements`, `latest_sections_search`

  **Migration:** A plain restore of the dump needs no action. If you load the data into a table you created yourself, add the column after transaction_price_rollover first.

- **Data:** Served agreements 9,787 -> 12,198 (+2,709 added, -298 removed) and searchable sections 954,483 -> 1,196,581; this release is mostly a data-quality release (see the entries below).

  "Served" means the agreement has a verified XML and rows in latest_sections_search. Of the 9,787 agreements served in 2026-09-09, 9,489 are still served; 298 were removed (226 filings outside the dataset's scope, 72 duplicates). 2,709 are newly served: 2,231 from a review of the previously unadmitted EDGAR queue, 135 newly filed (2026-08-17 to 2026-10-09), 297 whose XML previously failed validation, 45 that previously had no XML, and the amended and restated Disney / Fox agreement of June 2018, which replaces its served original of December 2017 (see the removal entry).

  Every served XML was rebuilt with the current builder (none of the 9,489 continuing agreements has a byte-identical XML), so text, sections and metadata changed widely; the entries below give the exact counts. Words in served section text: 385.1M -> 474.8M. The taxonomy (standard_id) labels are not yet rebuilt.

  Not served, besides the 1,432 rows with agreements.status = 'invalid': 8 superseded originals whose amended and restated version is served (see the removal entry), 5 duplicates of a served agreement, 2 side agreements, and 571 filings that the page splitter leaves at 10 pages or fewer, so no XML is built for them (a known limit).

  **Tables:** `agreements`, `xml`, `sections`, `latest_sections_search`

- **Data:** 2,231 agreements added from a review of the previously unadmitted EDGAR filing queue (filings 2021-01-04 to 2026-08-13), with 221,767 searchable sections.

  The automatic title check had held EDGAR filings out of the dataset. Each was reviewed against a written rubric (an executed, arm's-length, definitive agreement in which a buyer acquires a company or operating business), with a second, independent read of every admitted filing.

  A later pass re-read the filings that were rejected only because the preamble leaves the date blank. It found 48 valid: 39 are now served (37 from this queue and 2 from the monthly load below), 7 cannot be split into pages, 1 is a superseded original and 1 is held for review; these 9 keep status 'invalid'.

  A second reader then read the 1,059 other rejected filings that had only one read (1,038 from this queue and 21 from the monthly load below): 729 stay rejected, 263 were held for a ruling and 67 were found valid. A third, independent reader confirmed 38 of the 67, rejected 7 and held 22, and 3 more of the 38 were held. Of the other 35, 31 are now served (29 from this queue and 2 from the monthly load), 3 cannot be split into pages and 1 is a duplicate of a served agreement.

  The maintainer then ruled on the 288 held filings by class (draft legends on signed copies, control stakes below 100%, property and plant sales, related-party deals and the like): 185 were admitted and 103 stay rejected. Of the 185, 161 are now served (155 from this queue and 6 from the monthly load), 14 cannot be split into pages, 5 are duplicates of a served agreement, 2 are side agreements and 3 are outside the dataset's scope. Each of the 161 has reviewed page labels, a structure check against the filed document, metadata from two readers and counsel from its notices section where it names a law firm (129 of the 161). The rejected and unsplit filings keep status 'invalid'. Of the filings rejected in the first review, those with no second read are duplicates of other filings or filings on which two readers already agreed.

  2,231 of the queue filings now have verified XML and sections. 1,118 carry agreements.status = 'invalid': the filings rejected (duplicates of filings already in the queue or dataset, single-asset and property sales, oil and gas packages, affiliate deals, minority stakes and joint ventures, unexecuted forms, financing documents, shells and the like), held, left unsplit or found outside the dataset's scope as above; 4 more duplicates were deleted. 106 others passed review but are not served: 97 have no XML, 5 are duplicates of a served agreement, 2 are side agreements, and 2 are superseded originals whose amended and restated version is served (see the removal entry). Their pages were labeled and checked by model reviewers and their XML went through the same validation as the rest of the corpus.

  Metadata is filled: target, acquirer, consideration, deal type and announce date for all 2,231, price total for 1,995 (89%; the rest state no price, or pay in stock that no party values), target counsel for 1,918. Their sections carry no taxonomy label (standard_id) until the taxonomy is rebuilt, so filtering sections by clause type does not yet return them.

  **Tables:** `agreements`, `xml`, `sections`, `latest_sections_search`, `agreement_counsel`

  **Refs:** 4f2873ed

- **Data:** Monthly load: 135 agreements filed 2026-08-17 to 2026-10-09 added, with 14,664 searchable sections.

  From the new EDGAR filings ingested on 2026-10-19 and 2026-10-20, 135 are served (12 of them after a re-read of filings first rejected: 10 through the re-reads in the entry above and 2 restored after an earlier removal for a blank date), 21 were rejected on review (status 'invalid') and 3 cannot be split into pages, so they have no XML. The newest served filing is 2026-10-09 (2026-08-14 in the previous release).

  **Tables:** `agreements`, `xml`, `sections`, `latest_sections_search`

- **Data:** 342 agreements that were already in the dataset but not searchable are now served: 297 whose XML failed validation and 45 that had pages but no XML.

  Failing XMLs were reviewed against the filing. Where the failure came from a tagging error, a mislabeled page or an isolated numbering typo in the filing, the heading tags, page labels or heading numbers were corrected to match the source and the XML rebuilt.

  Where the filing itself has an unusual but valid structure (an inserted 4.7A section, a printed numbering restart, an agreement that starts at Article 0), the XML was accepted as printed; such hand-accepted XMLs carry xml.status_source = 'manual' (220 served, up from 35). An agreement whose whole text prints no section numbers is served with its printed headings as section titles.

  Latest XMLs that fail validation fell from 352 to none: 297 of the 352 were cured and are served, 54 were rejected on review, and 1 was cured, served and later removed as outside the dataset's scope (see the removal entry). 23 latest XMLs still carry status 'invalid' because their agreement is not served: 8 side agreements (the 6 removed from serving, see the removal entry, and 2 newly admitted filings), 9 superseded originals whose restated version is served and 6 duplicates of a served agreement.

  **Tables:** `xml`, `sections`, `latest_sections_search`

  **Refs:** 03a480f2, #178, #227

- **Data:** Taxonomy labels and tax clauses not rebuilt yet: 1,859 tax clauses in 52 agreements and 885 labels removed; standard_id labels cover 37.4% of searchable sections (47.6% before).

  Tax clauses and labels whose section no longer exists after a rebuild, or whose agreement was removed, were deleted (clauses 29,635 -> 27,776; tax_clause_assignments 11,432 -> 10,547, of which 740 labels sat on those clauses and 145 had no clause row in the previous dump; no new ones). All 27,776 remaining clauses keep the xml_version they were extracted from, which is now superseded, so join them through section_uuid, not to xml. Sections that got new ids carry no standard_id until the taxonomy is rebuilt, and neither do most newly served agreements (74 of the 2,709 have labels, none of them from the EDGAR queue review): latest_sections_search_standard_ids 472,839 -> 465,870 rows, latest_sections_search rows with a standard_id 454,267 -> 447,661.

  **Tables:** `clauses`, `tax_clause_assignments`, `latest_sections_search_standard_ids`, `latest_sections_search`

  **Refs:** 21e983d4

- **Data:** Summary tables rebuilt from the corrected data.

  agreement_index_summary 9,787 -> 12,198 rows; agreement_filter_option_summary 18,707 -> 23,238; agreement_counsel_leaderboard_summary 7,110 -> 9,065; agreement_industry_pairing_summary 936 -> 1,021; agreement_target_industry_summary 1,620 -> 1,660; summary_data 1,826 -> 1,859; agreement_deal_type_summary 130 -> 135; agreement_buyer_type_matrix_summary 7 -> 6; agreement_status_summary 102 -> 61 (fewer pipeline stages are populated). agreement_overview_summary: latest filing 2026-08-14 -> 2026-10-09, metadata coverage 99.9% -> 100.0%, taxonomy coverage 47.7% -> 37.4% (the 47.7% is the published overview row; a recount of the same dump gives the 47.6% in the taxonomy entry). NAICS and taxonomy reference tables are unchanged.

  **Tables:** `agreement_index_summary`, `agreement_filter_option_summary`, `agreement_counsel_leaderboard_summary`, `agreement_industry_pairing_summary`, `agreement_target_industry_summary`, `summary_data`, `agreement_deal_type_summary`, `agreement_buyer_type_matrix_summary`, `agreement_status_summary`, `agreement_overview_summary`, `agreement_metadata_field_coverage_summary`, `agreement_ownership_deal_size_summary`, `agreement_ownership_mix_summary`

- **Data:** The xml table in the dump now holds only each agreement's latest XML version (latest = 1); previous dumps also included some superseded versions.

  The dump carries one xml row per agreement: its latest version, whether verified or not. Superseded versions stay out of the dump. Sections, latest_sections_search and the API are all built from the latest version, so they are unaffected. reader_index rows and clauses.xml_version values that name a superseded version no longer have a matching xml row.

  **Tables:** `xml`

  **Migration:** Queries that joined on older xml versions should use the latest one (xml.latest = 1, joined on agreement_uuid). Filter on status = 'verified' for the current public text.

- **API:** Error responses now carry a machine code in `error` instead of the HTTP reason phrase.

  Every /v1 error body is {"error": &lt;code>, "message": &lt;text>}. Generic errors used to put the HTTP reason phrase in `error` ("Bad Request", "Not Found", "Unprocessable Entity", ...); they now use stable snake_case codes: bad_request (400), unauthorized (401), forbidden (403), not_found (404), method_not_allowed (405), conflict (409), validation_error (422), rate_limited (429), internal_error (500), service_unavailable (503). Other statuses use the snake_case reason phrase. Codes that were already specific (validation_error, rate_limited, captcha_required, legal_required, ...) are unchanged. A 422 from query-parameter parsing now names the field in `message` ("page_size: Not a valid integer.") instead of a generic sentence. Status codes and the /mcp JSON-RPC errors are unchanged.

  **Migration:** Clients that compared `error` to a reason phrase should compare it to the new code, or branch on the HTTP status.

- **API:** /v1/search/agreements now applies text_query, and rejects metadata with a 422.

  text_query and text_match_mode (phrase, all_terms, any_terms) were accepted on /v1/search/agreements but silently ignored, so a text search returned every agreement matching the other filters.

  An agreement now matches when at least one of its latest sections matches the text (and, together with standard_id or section_uuid, when one section matches all of them). match_count counts those sections, matched_sections previews the first three in document order with a snippet centered on the match, and each preview carries a new matched_terms list of the matched spans. When an exact count is not affordable, total_count is a lower bound (total_count_is_approximate true, count_metadata.method filtered_lower_bound); read it with has_next. A text query too expensive to serve returns a 422 on text_query.

  The metadata parameter, previously accepted and ignored, now returns a 422: every result already carries the full agreement metadata. Responses also gain count_metadata, and dump_version on searches without section criteria.

- **API:** Section search and GET /v1/sections/{section_uuid} exclude gated, unverified agreements.

  /v1/sections and GET /v1/sections/{section_uuid} now apply the same public-eligibility rule as the agreement endpoints, which already hid agreements that are gated and not yet verified. A section of such an agreement no longer appears in search results and returns 404 when fetched directly. The MCP get_section, get_sections_batch, and get_agreement tools apply the same rule.

- **API:** An unknown price bucket is a 422 instead of being ignored.

  transaction_price_total, transaction_price_stock, transaction_price_cash, transaction_price_assets, and the new transaction_price_rollover and transaction_price_buyer_owned accept only the canonical bucket labels (0 - 100M, 100M - 250M, 250M - 500M, 500M - 750M, 750M - 1B, 1B - 2B, 2B - 5B, 5B - 10B, 10B - 20B, 20B+). Any other value (for example "1B - 5B") used to be dropped silently, so the request returned results unfiltered by price. /v1/sections, /v1/search/agreements, /v1/agreements, and /v1/tax-clauses now answer 422 validation_error, and the message names the field, the rejected value, and the valid labels. The MCP search_sections, search_agreements, list_agreements, and search_tax_clauses tools return the same detail as a -32602 invalid-arguments error. The OpenAPI spec lists the labels as an enum.

  **Migration:** Send one of the listed labels; list_filter_options (MCP) returns them under transaction_price_totals.

- **MCP:** search_sections phrase queries for common language now return results instead of an error.

  A phrase common enough to match a large share of the corpus -- "material adverse effect", "reasonable best efforts", "governing law" -- previously exceeded the database time bound and came back as a validation error telling the caller to add filters, which could not help. Phrase mode now picks between two query plans per search, so these queries return normally. Two consumer-visible consequences: the error text for a phrase that still cannot be served now asks for a longer or more distinctive phrase rather than filters, and for the most common phrases total_count is reported as a lower bound with method `filtered_lower_bound` and planning_reliability `low`, because an exact count of those matches is not affordable. Read total_count together with has_next on those searches; count_mode=exact degrades the same way rather than failing. Result rows and their order are unchanged.

### Minor (18)

- **Schema:** New table reader_index: the outline, defined terms and cross-references of each verified XML version of an agreement.

  One row per indexed XML version (composite key agreement_uuid, xml_version), so older versions are included. Join on xml with latest = 1 to get the row for the served text. payload_gz holds gzip-compressed JSON with the outline, defined terms with their declarations and uses, and cross-references with their status and target, all as stand-off anchors (container uuid, text ordinal and UTF-16 span) into that XML. Count columns and body_section_level_rate summarize each row without parsing the payload.

- **API:** New GET /v1/agreements/{agreement_uuid}/reader-index returns the reader index for the XML version the agreement endpoint serves.

  The response holds no agreement text, only anchors into the XML that /v1/agreements/{agreement_uuid} returns. It is gzip-encoded when the client accepts it and carries a weak ETag for If-None-Match. For anonymous callers it follows the same focus_section_uuid and neighbor_sections window as the XML: term uses and cross-references in redacted text are left out, and declarations there are reduced to {"redacted": true, "label": "Section 1.1"}. Returns 404 when no index has been built for the current XML version.

- **API:** Keyword searches are capped server-wide and answer 503 with Retry-After when busy; an auth database outage answers 503, not the access-lockdown 403.

  Text searches (text_query on /v1/sections and /v1/search/agreements, and the MCP search_sections tool) share a server-wide limit on concurrent full-text queries. A search that cannot start within a few seconds gets 503 with a Retry-After header and the message "Keyword search is busy right now. Please try again in a few seconds."; the MCP tool returns a -32004 error marked retryable with the same message. /v1 JSON error responses now keep the headers the error sets (Retry-After, Allow). When the auth database fails while checking a request's session or API key, the temporary access lockdown answers 503 "Auth backend is unavailable right now." instead of 403; requests without credentials still get 403.

- **API:** REST responses carry industry and taxonomy labels next to the raw codes.

  Agreement rows on /v1/agreements, /v1/agreements/{uuid}, and /v1/search/agreements gain target_industry_label and acquirer_industry_label: the NAICS description of the code (a code with no catalog entry of its own rolls up to its 2-digit sector; null when it cannot be resolved). The /v1/sections result metadata block gains the same labels for the industry fields that were requested.

  Section results, /v1/sections/{uuid}, /v1/agreements/{uuid}/sections, and /v1/search/agreements matched_sections gain standard_id_labels, a {standard_id: label} map for the clause-taxonomy ids in standard_id. Tax-clause results on /v1/tax-clauses gain tax_standard_id_labels for tax_standard_ids, and the agreement and section tax-clause lists gain standard_id_labels for standard_ids. /v1/filter-options gains industry_labels ({code: label}) whenever target_industries or acquirer_industries is returned. Existing fields are unchanged; callers no longer need /v1/naics or /v1/taxonomy just to print a label.

- **API:** New /v1/taxonomy/counts and /v1/taxonomy/tax-clauses/counts endpoints.

  GET /v1/taxonomy/counts returns {"counts": {standard_id: n}}: how many sections /v1/sections?standard_id=&lt;id> matches for each clause-taxonomy node, a parent counting the distinct sections tagged with it or any descendant. GET /v1/taxonomy/tax-clauses/counts returns the same shape for the tax-clause taxonomy, counting the clauses /v1/tax-clauses?tax_standard_id=&lt;id> matches with default options (rep-and-warranty clauses excluded). Nodes with no matches are omitted.

- **API:** The clause_types field of /v1/filter-options is deprecated in favor of /v1/taxonomy.

  clause_types has always returned the same tree as GET /v1/taxonomy; both now come from one builder and one cache. clause_types keeps working for existing callers, but new code should read /v1/taxonomy, which is cacheable on its own. The Pandects web client no longer requests clause_types.

- **API:** /v1/agreements-summary now reports processed_agreements alongside agreements.

  The new processed_agreements field counts the agreements that have been processed and can be browsed and searched (the rows behind /v1/agreements-index). The existing agreements field is unchanged and still counts every agreement ingested, including those pending processing or verification.

- **API:** An out-of-range page_size now returns the largest allowed page instead of 25 rows.

  On /v1/sections, /v1/tax-clauses, /v1/agreements, /v1/search/agreements, and the MCP search_sections, search_tax_clauses, search_agreements, list_agreements, and list_agreement_sections tools, a page_size above the caller's ceiling (100 for signed-in and API-key callers, 10 for anonymous callers) is now clamped to that ceiling rather than reset to the default of 25. A page_size below 1 still falls back to the default. Requests within range are unchanged.

- **API:** /v1/agreements accepts year_min, year_max, filed_after, and filed_before.

  The year and filing-date range filters already accepted by /v1/sections and /v1/search/agreements now work on /v1/agreements too, with the same semantics (filed_after inclusive, filed_before exclusive, YYYY-MM-DD). Every agreement endpoint and MCP tool now shares one metadata filter implementation, so the same arguments select the same agreements everywhere.

- **API:** Canonical id fields on single reads, sort_direction on the agreements index, dump_version on tax clauses.

  GET /v1/agreements/{agreement_uuid} and the MCP get_agreement tool now return agreement_uuid. GET /v1/sections/{section_uuid} returns standard_id (the name used everywhere else); section_standard_id stays as a deprecated alias with the same value. /v1/agreements-index accepts sort_direction like every other paginated endpoint; sort_dir keeps working as a deprecated alias, and sort_direction wins when both are sent. /v1/tax-clauses returns dump_version and accepts include_dump=false to omit it, as /v1/sections does.

- **API:** Search snippets no longer contain page numbers and page ids.

  A section that crosses a page break carries &lt;page> and &lt;pageUUID> markers in its XML, and their contents leaked into /v1/search/agreements matched_sections[].snippet as text ("... more than 20 69 66af9b9a-20dc-11f1-ac97-be44a5e954c8 Business Days ..."). Snippets are now built from the agreement text only, so a text_query phrase that spans a page break also matches and is reported in matched_terms. The XML returned by the section and agreement endpoints is unchanged.

- **MCP:** MCP OAuth hardening: client_name is validated, consent requires a registered redirect URI, and Deny goes through /authorize.

  POST /v1/auth/oauth/register now rejects a client_name that is not a string, is longer than 255 characters, or contains control, formatting, invisible, or line-separator characters, or long runs of combining marks, with 400 invalid_client_metadata. A name over 255 characters, or one with an unpaired surrogate, previously failed with a server error. Surrounding whitespace is trimmed, and a name that is only whitespace is stored as no name.

  POST /v1/auth/oauth/consent now requires redirect_uri and returns 400 unless it is registered for the client. The new GET /v1/auth/oauth/consent/client returns a client's registered name and redirect URIs for the consent screen, which no longer reads the client's name from its own address. The consent screen names a known application only when every registered redirect URI is on that application's host, lists any other hosts that can receive access, and warns about unrecognized applications and names that claim a known client.

  GET /v1/auth/oauth/authorize accepts deny=1: once the client and redirect URI match the registration, it redirects to that redirect URI with error=access_denied and the state. A loopback redirect URI that differs from the registered one only by port must otherwise be well formed (no backslash, userinfo, or fragment), as at registration. The consent screen's Deny button uses it instead of sending the browser to the redirect URI in the page address.

- **MCP:** MCP OAuth /authorize reports an unsupported scope to the client as an invalid_scope redirect.

  GET /v1/auth/oauth/authorize used to answer a request for a scope the server does not support with a JSON 400 shown in the browser, before it had checked the client or redirect URI. It now validates the client and redirect URI first and, as RFC 6749 section 4.1.2.1 requires, redirects back to the client with error=invalid_scope, the original state, and an error_description that names the scope when it is a well-formed scope token of at most 64 characters. A request with an unknown client or unregistered redirect URI still gets an error page and is never redirected. The consent endpoint keeps its 400 for unsupported scopes.

- **MCP:** MCP OAuth token and client-registration errors now use the codes the OAuth RFCs define.

  POST /v1/auth/oauth/token errors return {"error", "error_description", "message"} with the RFC 6749 codes invalid_request, invalid_client, invalid_grant, unauthorized_client and unsupported_grant_type. POST /v1/auth/oauth/register errors use the RFC 7591 codes invalid_redirect_uri and invalid_client_metadata. Errors from both endpoints carry Cache-Control: no-store and Pragma: no-cache. Both used to return the generic bad_request code. A code or refresh token whose Pandects account is not verified is now 400 invalid_grant instead of 403. `message` still carries the same text. The /.well-known OAuth discovery endpoints now return the standard error envelope codes (not_found, service_unavailable) instead of HTTP reason phrases.

  **Migration:** MCP clients that follow the OAuth RFCs need no change. Code that matched `error == "bad_request"` on these two endpoints should match the RFC code or the status.

- **MCP:** Snippets and monetary_values ignore page numbers and page ids.

  get_section_snippet, get_section_snippets_batch, get_sections_batch, and search_sections / search_agreements with snippets now drop the &lt;page> and &lt;pageUUID> markers before excerpting, so snippets read as clean text and a focus term that spans a page break is found. monetary_values is extracted from the same cleaned text.

- **MCP:** MCP industry labels roll an unlisted NAICS code up to its sector, as REST does.

  target_industry_label / acquirer_industry_label (list_agreements, get_agreement, get_agreements_batch, search_sections metadata) and the list_filter_options industry_labels map used to match the code exactly, so a code with no catalog entry of its own (for example "459", "513", "922") was null in MCP while REST labeled it with its 2-digit sector ("Retail Trade" for "459"). Both surfaces now share one resolver. A non-numeric value or a code whose sector is also missing stays null.

- **MCP:** Every MCP tool now declares its OAuth security scheme and scopes in _meta.securitySchemes; tool behavior is unchanged.

  tools/list returns, for each tool, _meta.securitySchemes with type oauth2 and the scopes that the tool checks. The three tools that accept any authenticated caller (get_server_capabilities, get_server_metrics, submit_feedback) declare an empty scope list. list_agreements and get_agreement also declare agreements:read_fulltext, which they need for full agreement text. Clients that ignore _meta see no change. The server also answers GET /.well-known/openai-apps-challenge with a domain verification token when one is configured, and with 404 otherwise.

- **Docs:** The published OpenAPI spec now matches what the API returns.

  The spec at /openapi.yaml is regenerated from the API on every change (CI fails when it is stale), so it now documents the endpoints and parameters added since the last manual export, including /v1/taxonomy/counts and /v1/taxonomy/tax-clauses/counts. The `Error` schema now describes the real error body, {"error": &lt;code>, "message": &lt;text>}, instead of flask-smorest's {code, status, message, errors}. Response fields that are always present are marked required, and target_pe / acquirer_pe are documented as the 0/1 integers (or null) the API returns. Responses themselves are unchanged.

## 2026-09-09 — released 2026-09-09

- Dump: `dumps/public_2026-09-09_16-08-00.sql.gz`
- SHA-256: `183757f178fb2abc2a50ff76cd42288f21d799a255340567a479bbdf6c3793a9`
- Stats: 30 tables, 2,511,170 total rows (per-table counts in the machine-readable changelog)

5 changes: 3 notable, 2 minor.

### Notable (3)

- **Data:** Fixed SPAC acquirer misattribution: 135 agreements had the Pubco recorded as acquirer

  Offline acquirer extraction now disambiguates the SPAC counterparty from the surviving Pubco entity. acquirer name fields on 135 agreements rows were corrected in place; one agreement (Overture) still awaits a re-scrape.

  **Tables:** `agreements`

  **Refs:** 0da4871

- **Data:** Monthly load: 146 agreements added (filings through 2026-08-14) with 6,937 new searchable sections

  Covers filings from late July through 14 August 2026. agreements 13,980 -> 14,126; latest_sections_search 947,546 -> 954,483. The section text search index tracks latest_sections_search row for row.

  **Tables:** `agreements`, `sections`, `latest_sections_search`

- **MCP:** search_sections gains lexical full-text search over current section text via text_query and text_match_mode (phrase, all_terms, any_terms)

  Text search composes with standard_id and every structured filter. It is served from a private section_text_search table that is part of the production restore snapshot but not the public dump. Queries are capped at 256 characters and 24 terms, and each text-search statement runs under a 20-second database bound; a query that exceeds it returns a validation error asking for a narrower query.

  **Refs:** 2d4c315, 7200bdb

### Minor (2)

- **API:** Added changelog distribution: dumps/changelog.json is published next to each dump, GET /v1/changelog serves it (filterable by since/dump_sha256), and /v1/dumps entries gain changelog_url

  **Refs:** 1eb2010

- **MCP:** get_server_capabilities gains a changelog section (latest release, breaking flag, URLs) and the initialize instructions point agents at it

  The section reports the newest published release and whether it carries breaking changes. Its latest_version, latest_released, and breaking_changes_in_latest fields are null when the published changelog is unreachable; the url and api_route fields are always populated.

  **Refs:** 1eb2010

## 2026-07-19 — released 2026-07-20

- Dump: `dumps/public_2026-07-19_22-30-04.sql.gz`
- SHA-256: `fd703d72dfadd59a0fdc720399f5ecc27c23a8c6f99b76279c80983bf7fd99a8`
- Stats: 30 tables, 2,490,840 total rows (per-table counts in the machine-readable changelog)

1 change: 1 minor.

### Minor (1)

- **Docs:** Retroactive baseline entry for the previously published dump; change history begins with the next release.

  Fields backfilled from dumps/latest.json and the committed schema docs. Row counts were measured from the source database on 2026-08-05 and may differ slightly from the dump as published on 2026-07-20.
