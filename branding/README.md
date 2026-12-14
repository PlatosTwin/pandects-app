# Branding

## Purpose

`branding/` holds brand files for the app and the docs site. Only `links.json`
is read by both.

## Files

- `links.json`: the public URLs of the main site and the docs site. The
  frontend reads it in `frontend/client/lib/docs-url.ts` (through the
  `@branding` alias), and the docs site reads it in `docs/docusaurus.config.ts`.
- `tokens.css`: brand color variables. Only the docs site uses it
  (`docs/src/css/custom.css` imports it). That stylesheet also writes some of
  the same colors directly, for example `#1258e2`. The frontend does not use
  this file.
- `logo/`: the master logo files. No code reads them. The files in use are
  copies: `docs/static/img/pandects-logo*.png`, `frontend/assets/logo*.png`,
  and `marketplace/anthropic-icon.png`. Nothing keeps the copies in sync, so
  copy a changed logo to each place by hand.

## Contributor notes

- A change to `links.json` changes links in both the app and the docs site.
- A change to `tokens.css` changes only the docs site.
- Update docs or screenshots when you change user-visible links or brand
  assets.

## Related docs

- [frontend/README.md](../frontend/README.md)
- [docs/README.md](../docs/README.md)
