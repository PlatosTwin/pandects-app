# Design notes and plans

This folder holds design documents, plans and their helper scripts. Nothing here is published: the docs site builds only from `docs/docs/`, and no service or pipeline reads this folder at run time.

| Path | What it is | Status |
| --- | --- | --- |
| `smart-reader.md`, `smart-reader/` | The smart reader: live table of contents, defined terms and cross-references, built on the reader index. | Shipped. |
| `full-taxonomy.md`, `full-taxonomy/` | The provision taxonomy packs in `etl/taxonomy/`, with the scripts that measure coverage and prevalence and write the two generated appendices. | Packs on main (release `2026.1`). |

Each helper script stays next to its plan, because tests and docs name it by path. For example, `etl/tests/test_taxonomy_pack_docs.py` runs `full-taxonomy/render_appendix.py` and fails when `tree.md` or `crosswalk.md` is stale.

The span taxonomy plan is still in `docs/plans/` while its draft pull request is open.
