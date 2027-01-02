---
id: setup
title: Connect Pandects MCP to Claude, ChatGPT, or Codex
sidebar_label: Setup
description: Connect Claude, ChatGPT, Claude Code, or Codex to Pandects. Sign in with OAuth and check that your client can query the agreement database.
sidebar_position: 2
---

# Connect Pandects MCP to Claude, ChatGPT, or Codex

Choose your client and follow just that section. Then [test the connection](#test-the-connection).

[Claude](#claude) · [ChatGPT](#chatgpt) · [Claude Code](#claude-code) · [Codex](#codex)

:::note[Browser sign-in]

Use a [Pandects account](https://pandects.org/login) with a verified email address. Complete the OAuth prompt in a browser, even if you plan to run the client unattended. [REST API keys](../guides/getting-started.md#api-keys-and-access) only work with the REST API.

:::

## Claude

1. In **Connectors**, choose **Add** and select **Custom → Web**.
2. Name the connector `Pandects`, paste `https://api.pandects.org/mcp` into the server URL field, and continue.
3. Review the detected settings. Choose **Sign in now** and select **Register automatically** under **OAuth client**.
4. Add the connector and complete the Pandects sign-in. If your organization already added Pandects, select **Connect** on the existing connector.

[Claude connector settings and workspace permissions](https://support.claude.com/en/articles/11176164-use-connectors-to-extend-claude-s-capabilities)

## ChatGPT

1. On the web, open [Plugins](https://chatgpt.com/plugins), select **+**, and choose **Add custom MCP server**.
2. Name it `Pandects`. Under **Connection**, enter `https://api.pandects.org/mcp` as the server URL and choose **OAuth**.
3. Review the permissions, create the plugin, and sign in to Pandects when prompted. Enable Pandects in the chat where you want to use it.

[ChatGPT setup and workspace restrictions](https://developers.openai.com/api/docs/guides/custom-mcp-server)

## Claude Code

Run this command in the project where you want to use Pandects.

```bash
claude mcp add --transport http pandects https://api.pandects.org/mcp
```

Open Claude Code in that project, enter `/mcp`, select `pandects`, and authenticate in your browser.

## Codex

Add Pandects from the terminal.

```bash
codex mcp add pandects --url https://api.pandects.org/mcp
```

If you still need to sign in, run the following command and complete the browser prompt.

```bash
codex mcp login pandects
```

## Other clients

Other MCP clients can connect if their sign-in returns to an `https` address or to a loopback address such as `http://127.0.0.1`; an app address such as `myapp://` does not work.

## Test the connection

Ask your client to make a live request.

> Call `get_agreements_summary` on Pandects. How many searchable agreements and indexed sections are there?

Check that the tool returned `agreements` and `sections`. The totals change as Pandects adds filings. Try a [search for contract language](./using.md#your-first-query) next.

## Troubleshooting

- **No option to add a server?** Check whether your workspace allows custom connectors or plugins.
- **Connected but no tools?** Make sure Pandects is enabled in the current conversation. In Codex, run `codex mcp list` to check the server name. In Claude Code, check `/mcp` in the project where you added it.
- **Sign-in expired?** Reconnect Pandects in your client and complete the browser prompt again. For other failures, check the [tool error codes](./technical-details.md#tool-error-codes).
