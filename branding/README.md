# Branding

## Purpose

`branding/` holds brand files for the app and the docs site. Both read
`links.json` and `surfaces.css`.

## Files

- `links.json`: the public URLs of the main site and the docs site. The
  frontend reads it in `frontend/client/lib/docs-url.ts` (through the
  `@branding` alias), and the docs site reads it in `docs/docusaurus.config.ts`.
- `surfaces.css` sets the corner radii, panel finishes, and shadows. The
  frontend inlines it through `vite.config.ts` and the docs import it in
  `docs/src/css/custom.css`.
- `tokens.css`: the Daylight palette for the docs site, imported by
  `docs/src/css/custom.css`. The frontend defines its colors separately.
- `logo/`: the master logo files. No code reads them. The files in use are
  copies: `docs/static/img/pandects-logo*.png`, `frontend/assets/logo*.png`,
  `frontend/public/apple-touch-icon.png`, `frontend/public/icon-*.png`, and
  `marketplace/anthropic-icon.png`. Nothing keeps the copies in sync, so
  copy a changed logo to each place by hand.

## Contributor notes

- A change to `links.json` changes links in both the app and the docs site.
- A change to `tokens.css` changes only the docs site.
- Update docs or screenshots when you change user-visible links or brand
  assets.

## Related docs

- [frontend/README.md](../frontend/README.md)
- [docs/README.md](../docs/README.md)
