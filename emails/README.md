# Emails

## Purpose

`emails/` contains the React Email templates for the Pandects email verification, password reset, existing account, security notice and welcome emails.

The backend renders these templates at send time. `backend/auth/email_runtime.py` runs `node_modules/.bin/tsx scripts/render-template.ts <template-id>` in this folder, writes the props as JSON on stdin, and reads one JSON object `{html, text}` from stdout. The `text` part is the plain-text version of the same template, from `render(element, { plainText: true })`. The backend sends both parts to Resend. ZITADEL asks the backend to send the verify-email and reset-password emails through a notification webhook. If one of those renders fails, the backend answers the webhook with a 503 and no email is sent. When someone signs up with the address of a verified account, the backend sends the `account-exists` email itself, in the background. It sends `security-notice` in the same way after a password reset, when an account makes an API key, and when a sign-in is added to an open account. The welcome email is sent once, in the background, when the address of a new account is verified.

The backend image copies this folder and runs `npm ci` in it at build time, so a change here reaches production when the backend image is next built and deployed. Check the `paths` in `.github/workflows/deploy-backend.yml` to see whether a change in this folder starts a deploy.

## Render contract

| Template id | File | Props |
| --- | --- | --- |
| `verify-email` | `emails/verify-email.tsx` | `VERIFY_URL`, `YEAR` |
| `reset-password` | `emails/reset-password.tsx` | `RESET_URL`, `YEAR` |
| `account-exists` | `emails/account-exists.tsx` | `LOGIN_URL`, `RESET_URL`, `YEAR` |
| `security-notice` | `emails/security-notice.tsx` | `TITLE`, `MESSAGE`, `RESET_URL`, `YEAR` |
| `welcome` | `emails/welcome.tsx` | `NAME`, `YEAR` |

- Each template file has a default export. The id is the file name without `.tsx`.
- All props are strings. A prop that holds a link has a name that ends in `_URL`. The backend renders a template once with a marker in place of each link and of `NAME`, and then puts the values in. Show each of them in the HTML and in the text, and use it only as it is: as a whole `href` or as text. If one is missing, the backend sends no email. The backend adds `YEAR` itself.
- Changing a template id or a prop name needs the same change in `backend/auth/email_runtime.py` and in `scripts/check-render.ts`. `backend/tests/test_email_template_props.py` compares the three.
- The contact address in `components/action-email.tsx` is the same as `SUPPORT_CONTACT_EMAIL` in `backend/core/config.py`. Change both together.
- `components/` holds the layout that the templates share. It is outside `emails/` so the preview server does not list it as a template.
- Each template's `PreviewProps` are only for the preview server.
- The welcome email loads its logo from the docs site, which serves `docs/static/img/pandects-logo-256.png`. Keep that file at that path.

## What outside contributors can do here

- inspect the existing email templates
- improve markup, copy, or documentation in reviewed changes
- work on preview-only local changes

Rendering and previewing the existing templates can be done locally. Sending real email is maintainer-only.

## Required tools

- Node.js 24.x
- npm 10+

## Local commands

Install dependencies:

```bash
cd emails
npm ci
```

Run the checks that CI runs (the `emails` job in `.github/workflows/emails-quality.yml`):

```bash
npm run typecheck
npm run check:render
```

`check:render` renders every template through `scripts/render-template.ts` in the same way as the backend, and fails if a template does not render, or if its HTML or text part does not show its props. `npm run check` runs both checks.

Render one template by hand:

```bash
echo '{"VERIFY_URL":"https://example.test/verify","YEAR":"2026"}' \
  | npx tsx scripts/render-template.ts verify-email
```

Run the local preview server:

```bash
caffeinate -i npm run dev
```

`npm run build` (`email build`) can stop at an interactive prompt that asks to install `@react-email/ui`. It is not a check.

## Environment variables

None. The backend's Resend settings are in the root `ENVIRONMENT.md`. The product sends the HTML that it renders itself and uses no templates hosted at Resend.

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
