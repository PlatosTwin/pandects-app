---
id: using
title: Research M&A agreements with Pandects MCP
sidebar_label: Using MCP
description: Search SEC-filed M&A agreements, compare contract language, and cite the original filings from Claude, ChatGPT, or Codex.
sidebar_position: 1
---

# Research M&A agreements with Pandects MCP

Ask your AI client to find a deal, compare clauses, or check a filing. The Pandects Model Context Protocol (MCP) server gives it access to agreement text, deal terms, and counsel data.

[Connect Claude, ChatGPT, Claude Code, or Codex](./setup.md) to start.

## Your first query

> Use Pandects to find three different agreements filed in 2024 with the exact phrase “reasonable best efforts.” For each, give me the target, acquirer, section heading, a short excerpt, and a link to the SEC exhibit.

Check that the three links point to different agreements. A single filing can contain the phrase in several sections. Open the exhibit to see what the party agreed to do and which exceptions apply.

For a worked comparison, see how [Model N and Everbridge worded their ordinary course covenants](./examples/research-examples.mdx).

## Example prompts

### Find a specific filing

> Find the Everbridge merger agreement filed in March 2024. Link to the SEC exhibit and show me the section that governs operations before closing.

### Compare clauses

> Find five public-target agreements filed in 2024 that mention a “superior proposal.” Quote the notice period in each, include the section number, a link to the section on Pandects, and the SEC link, and flag any you cannot verify.

### Check a count

> Search for `sandbag*` in filings from 2020 onward. Include sections without taxonomy labels. Report matching sections and distinct agreements separately. Tell me which pages you checked and whether either count is an estimate.

### Trace a tax provision

> For the agreement we just opened, find the transfer tax provisions. Link each extract to its source section and flag any gaps in extraction.

## Check the evidence

- Ask for filing dates, section headings, and SEC links so you can reproduce the result.
- To read a clause in context, ask for a link to the section on Pandects. It [opens the agreement at that section](./technical-details.md#link-to-pandects-or-the-sec).
- For wording, request a phrase search. For a concept, ask for the relevant taxonomy labels and a separate text search. Only some agreements have labels.
- For a count, record the filters and the date. [Corpus counts](./technical-details.md#corpus-counts) explains what each total measures.

Use the [tool reference](./technical-details.md) to build a repeatable query, the [REST API](../guides/getting-started.md) to run a script, or a [bulk download](https://pandects.org/bulk-data) to analyze a complete release.
