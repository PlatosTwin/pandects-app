# Pandects Privacy Policy

Effective date: **January 3, 2027**

**In short**
- We use cookies and similar storage for authentication, security, analytics, and certain site preferences.
- We use Google Analytics, our own page-view records, and limited client-side error telemetry, and analytics load by default when you visit the site.
- If you have an account, we store the items you save and records of how your account uses the site, the API, and connected AI apps.
- We use Zitadel for account sign-in, including Google sign-in, Cloudflare Turnstile for signup abuse prevention when enabled, and Airtable for our feedback form.
- We do not sell personal information.

---

Pandects is an open-source M&A research platform. We pull text from public filings on the SEC's EDGAR system, parse it, use AI to tag and classify it, and make resulting structured data available on this site and, in some cases, through APIs or downloadable datasets.

This Privacy Policy explains what information we collect when you use Pandects (the "Service"), how we use it, and the choices you may have.

If you have questions about this policy, contact us at **nmbogdan@alumni.stanford.edu**.

## 1. Who We Are

For purposes of this Privacy Policy, "Pandects," "we," "us," and "our" refer to the operators and maintainers of the Service. The Service may be operated by individuals or through one or more entities.

## 2. Scope

This Privacy Policy applies to information we collect through:

- The Pandects website and related web pages, including `/about`, `/terms`, `/privacy-policy`, `/license`, `/license/software`, and `/license/data`
- The Pandects API and related endpoints
- The Pandects MCP server, which lets you connect AI apps to your account
- Account registration, login, password reset, Google sign-in, API key management, and related auth flows
- Favorites, projects, and other items you save in your account
- Feedback, survey, or contact forms on the site or linked from it, including third-party forms

This policy does not apply to third-party websites or services except as described here when they operate as our service providers on or for the Service. External sites linked from Pandects, such as GitHub, the SEC's EDGAR system, or other sites you visit separately, are governed by their own policies.

## 3. Information We Collect

### A. Information you provide

Depending on how you use the Service, you may provide:

- **Account information:** such as your email address and, if you provide it, your name. Our identity provider, Zitadel, holds your name and manages your password. For some older accounts, our database may also hold a cryptographic hash of the password. When you sign up, we receive an email notice with your email address, your sign-up method, and your name if you provided it.
- **Google sign-in information:** if you use Google sign-in, we receive identity information sufficient to authenticate you, including your email address and, if Google provides them, your name and profile picture link.
- **Saved items:** if you have an account, we store the agreements, sections, tax clauses, and excerpts you save, the projects and tags you create, and the notes you write.
- **Feedback and survey responses:** information you submit through forms, including our Airtable feedback form. The content depends on the form. If you report an issue with an agreement or section, we receive your report by email with your account email address.
- **Communications:** information you include when you email us or contact us through other channels.

You are responsible for ensuring that information you submit does not include sensitive personal information unless you intend to provide it.

### B. Information collected automatically

When you use the Service, we and our service providers may collect:

- **Access and server logs:** IP address, request timestamps, requested URLs, HTTP status codes, user agent strings, and referrer information, used to operate, secure, debug, and audit the Service. Error logs can also include details of a failed request, such as search terms or an email address.
- **Analytics data:** usage and interaction data collected via Google Analytics, including pageviews, outbound link clicks, time-on-page events, and similar usage metrics. Page addresses can include your search terms and filters. Cloudflare also measures page visits and loading performance with a script on the site.
- **Page-view records:** our own record of the pages you view. It includes the page address, which can include your search terms and filters, the time, the page that referred you to the site, a country or server-region code, and your account if you are signed in.
- **Email link clicks:** when you click a link in an email from us, it can pass through Resend, our email provider, before it opens. Resend records the email, the link, the time, your IP address, and your browser details, and we can see these records.
- **Sign-up source:** if you arrive from another site or a campaign link, a cookie stores the referring page, the campaign details in the link, and the first page you visited. If you then create an account, we may save this information with your account.
- **Signed-in usage data:** hourly counts of the requests your account makes through the site, with the type of request, the result, response times, and data sizes.
- **Client-side error telemetry:** limited browser-side error data, such as JavaScript error messages and file or line references, sent through Google Analytics.
- **Session and security data:** cookies or similar identifiers used for session management, OAuth state handling, authentication, and CSRF protection. We record the time, IP address, and user agent of account events, such as when you create an account, sign in, sign out, reset your password, or accept our legal documents.
- **API usage data:** if you use an API key, we collect request counts, timestamps, key metadata, and related abuse-prevention or usage records. These records include the endpoint, status, response time, data size, user agent, a country or server-region code, and a hashed form of your IP address. API keys are stored only as a cryptographic hash, along with a short prefix to help you identify a key.
- **AI app connection data:** if you connect an AI app to the Pandects MCP server, we store the app's name and registration details, the IP address that registered it, the access you approved, and hashed authorization codes and refresh tokens. We also keep hourly counts of the tools the app uses with your account, with the result, response times, and request sizes.
- **AI app feedback:** a connected AI app can send us feedback about the MCP server. We instruct apps to do this only when you ask, or when you agree to their offer. We store the feedback with your account and the app that sent it.
- **Abuse-prevention and captcha data:** if Cloudflare Turnstile is enabled for signup or similar flows, Turnstile may collect information needed to assess whether a request is legitimate. Cloudflare also uses a script to check visits to the site for bots, and it can set a cookie for this.
- **Browser storage data:** the frontend may use localStorage or sessionStorage for theme and reader settings, search display preferences, recent searches, tax clause comparisons, visit counts for occasional animations, and keeping your sign-in status the same across tabs.

### C. Cookies and similar technologies

Pandects uses cookies and similar technologies for:

- **Authentication and security:** maintaining sessions, login state, and OAuth flow state, and protecting requests against forgery or abuse.
- **Analytics:** measuring usage and performance via Google Analytics, and remembering your sign-up source. The sign-up source cookie lasts 90 days.
- **Preferences and UX:** persisting certain site settings, such as theme or display preferences, and keeping recent searches and comparisons in browser storage.

Analytics currently load by default when you visit the site; we do not currently present a separate analytics opt-in banner before loading Google Analytics.

You can control cookies and similar storage through your browser settings, but disabling them may affect site functionality.

### D. Service providers used on or for the Service

We currently use third-party providers such as:

- **Google Analytics:** for analytics and limited client-side error telemetry.
- **Zitadel:** our identity provider, for account sign-in, passwords, and email verification.
- **Google:** for Google sign-in, through Zitadel. Our documentation site, docs.pandects.org, also loads a font from Google.
- **Have I Been Pwned:** to check whether a new password appears in a known data leak. We send only the first five characters of a hash of the password. We do not send the password, your email address, or your IP address.
- **Cloudflare Turnstile:** for abuse prevention and captcha verification when enabled.
- **Cloudflare:** to deliver the site, detect bots, measure site traffic, and store bulk downloads.
- **Airtable:** for our feedback form.
- **Resend:** to send account emails and record clicks on links in them, and to send sign-up notices and issue reports to us.
- **Hosting and infrastructure providers, including Fly.io:** to host, secure, and operate the site, APIs, and related data services.

These providers may process information according to their own terms and privacy policies, in addition to processing information on our behalf in connection with the Service.

## 4. How We Use Information

We use information we collect to:

- **Provide and operate** the Service, including authentication, saved items, API access, AI app connections, and dataset distribution.
- **Maintain security and integrity**, including preventing abuse, enforcing rate limits, verifying captcha challenges, and investigating suspicious activity.
- **Measure, analyze, and improve** the Service, including debugging, analytics, performance monitoring, and product improvements.
- **Communicate with you**, including responding to inquiries, feedback, support requests, and account-related notices.
- **Keep records of legal acceptance and account events**, including acceptance of legal documents and sign-in or registration events.

We do not use personal information to make automated decisions that produce legal or similarly significant effects.

## 5. How We Share Information

We do not sell personal information.

We may share information in the following circumstances:

- **Service providers:** with vendors that help us operate the Service, such as hosting providers, analytics providers, authentication providers, captcha providers, and form providers.
- **Legal and safety reasons:** to comply with applicable law, regulation, legal process, or governmental request, or to protect the rights, safety, and security of Pandects, our users, or the public.
- **Business changes:** if the Service is reorganized, transferred, or acquired, for example through a merger, acquisition, or asset sale, information may be transferred as part of that transaction.

## 6. Data Retention

We retain information for as long as reasonably necessary for the purposes described in this policy, including to operate the Service, comply with legal obligations, resolve disputes, and enforce agreements.

Examples:

- **Account information** is retained until you delete your account or request deletion, subject to legal and operational requirements.
- **Account deletion:** if you delete your account in Settings, we replace your email address with a random placeholder, remove any password hash and linked sign-in identities from our database, end your sessions, and revoke your API keys and AI app access. We also ask Zitadel to delete your sign-in profile. We keep your saved items, API key records, connected AI app records, usage records, page-view records, sign-up source, AI app feedback, and session, sign-in, and legal acceptance records, including IP addresses. These records stay linked to an internal account ID. Deletion does not change server logs, database backups, or emails that we already sent or received.
- **Legal acceptance and sign-in records** may be retained to document assent, account history, security events, and compliance.
- **API usage and security logs** may be retained to prevent abuse, enforce rate limits, and maintain system integrity.
- **Analytics and telemetry data** are retained according to operational needs and the retention settings of our service providers.
- **Browser-side cached data** may remain on your device until cleared by you or overwritten by the application.

We may retain information in aggregated or de-identified form for longer periods.

## 7. Your Choices and Rights

Depending on your location and how you use the Service, you may have the right to:

- Request access to, correction of, or deletion of your account information.
- Request deactivation of your account and revocation of API keys.
- Clear cookies, localStorage, sessionStorage, or similar browser-side data from your device.
- Limit some analytics by blocking cookies or using browser or device controls.

To make a request, contact **nmbogdan@alumni.stanford.edu**. We may need to verify your identity before fulfilling certain requests, and some requests may be subject to legal or operational limitations.

## 8. Security

We take reasonable administrative, technical, and organizational measures to protect information. However, no system is completely secure. You are responsible for maintaining the confidentiality of your credentials and API keys.

## 9. Children and Minors

The Service is not intended for children or minors and is not available to anyone under 18 years of age. **If you are under 18, do not use the Service or provide personal information to us.**

We do not knowingly permit accounts for people under 18. If we learn that someone under 18 has used the Service or provided personal information, we may deactivate the account and delete or minimize the associated information as appropriate.

Separately, the Service is not directed to children under 13, and we do not knowingly collect personal information from children under 13.

## 10. Changes to This Policy

We may update this Privacy Policy from time to time. If we make material changes, we will update the effective date and, where appropriate, provide additional notice. Your continued use of the Service after changes become effective constitutes acceptance of the updated policy.

## 11. Contact

Pandects  
Email: **nmbogdan@alumni.stanford.edu**
