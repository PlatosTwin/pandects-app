---
id: intro
title: The Pandects M&A database
sidebar_label: Database overview
description: Find SEC merger agreements, deal terms, and counsel in Pandects. Choose between MCP, the REST API, and a free MariaDB download for your research.
---

[Pandects](https://pandects.org/) is a free database of merger and acquisition agreements filed as exhibits on SEC EDGAR since 2000. It connects the full text of each agreement to deal terms, parties, counsel, and individual sections.

## Which deals are included?

An acquisition can enter the database when an agreement appears in an SEC filing. Private transactions with no public filing can be missing. The filing year can differ from the year a deal was announced or closed.

Check [coverage by filing year](https://pandects.org/agreement-index) before choosing a sample. [Sources and methods](https://pandects.org/sources-methods) explains how Pandects finds agreements and labels clauses. A missing label alone does not establish that a provision is absent. Check the text and the original exhibit.

## Choose how to use the data

- **For a research question**, [connect an MCP client](./mcp/setup.md). The [covenant example](./mcp/examples/research-examples.mdx) shows how to narrow a sample and check the results against SEC exhibits.
- **For an application or script**, [query the REST API](./guides/getting-started.md). Use an agreement UUID to join the deal record to its sections.
- **For a reproducible study**, [download the database](https://pandects.org/bulk-data) and load the compressed SQL dump into MariaDB. The [schema guide](./guides/bulk-data-schema.md) describes the tables and keys.

## Try a filing-year query

This request returns the first agreement on the first page of results for 2025. You can run it without an API key.

```bash
curl "https://api.pandects.org/v1/search/agreements?year=2025&page_size=1"
```

Use the [agreement search reference](./pandects/search-agreements.api.mdx) to refine your filters. Check `total_count_is_approximate` before treating the reported count as exact.

## Cite a release

Save the dated filename and SHA-256 checksum from the [release manifest](https://bulk.pandects.org/dumps/latest.json) when you download a copy. The latest release changes over time. Include the release and your filters alongside the [Pandects citation](https://pandects.org/about#cite-pandects).

The [Open Database License](https://pandects.org/license/data) applies to Pandects-owned database materials. See the [licensing overview](https://pandects.org/license) for the distinction between the database, underlying documents, and software.
