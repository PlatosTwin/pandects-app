import { CodeBlock } from "@/components/ui/code-block";
import { ExternalLink } from "@/components/ui/external-link";
import { Card } from "@/components/ui/card";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { DOCS_MCP_URL, PUBLIC_MCP_URL } from "@/components/navigation-links";

const CODEX_MCP_COMMAND = `codex mcp add pandects --url ${PUBLIC_MCP_URL}`;
const CODEX_MCP_LOGIN_COMMAND = "codex mcp login pandects";
const CLAUDE_MCP_COMMAND = `claude mcp add --transport http pandects ${PUBLIC_MCP_URL}`;

type McpClientCardProps = {
  id: string;
  title: string;
  description: string;
  command: string;
};

function McpClientCard({ id, title, description, command }: McpClientCardProps) {
  const titleId = `${id}-mcp-title`;
  const descriptionId = `${id}-mcp-description`;

  return (
    <section
      aria-labelledby={titleId}
      aria-describedby={descriptionId}
      className="min-w-0 rounded-lg border border-border bg-background p-4"
    >
      <h3 id={titleId} className="text-sm font-semibold">
        {title}
      </h3>
      <p id={descriptionId} className="mt-1 text-sm prose-copy">
        {description}
      </p>
      <CodeBlock
        className="mt-3"
        code={command}
        copyLabel={`Copy ${title} MCP command`}
      />
    </section>
  );
}

export function McpCard() {
  return (
    <Card className="p-6">
      <div className="flex flex-col gap-3">
        <div>
          <h2 className="text-xl font-semibold">MCP</h2>
          <p className="mt-1 text-sm prose-copy">
            Connect Pandects in Codex or Claude Code to discover agreements,
            inspect sections, review tax clauses, and use taxonomy or filter
            catalogs directly in your client.
          </p>
        </div>

        <Alert className="border-border bg-muted/20 text-muted-foreground">
          <AlertTitle as="h3" className="text-sm/5 font-semibold text-foreground/80">
            MCP uses account login, not API keys
          </AlertTitle>
          <AlertDescription className="prose-copy">
            Add the Pandects MCP server in your client, then start the client OAuth
            flow and sign in with the same Pandects account you use on this site.
          </AlertDescription>
        </Alert>

        <div className="grid gap-4">
          <McpClientCard
            id="codex"
            title="Codex"
            description={`Run \`${CODEX_MCP_COMMAND}\` first, then run \`${CODEX_MCP_LOGIN_COMMAND}\` to start the browser auth flow.`}
            command={`${CODEX_MCP_COMMAND}\n${CODEX_MCP_LOGIN_COMMAND}`}
          />
          <McpClientCard
            id="claude"
            title="Claude Code"
            description="Add the remote HTTP server, then run `/mcp`, authenticate the `pandects` server there, and finish the Pandects sign-in flow in the browser."
            command={CLAUDE_MCP_COMMAND}
          />
        </div>

        <div className="rounded-lg border border-dashed border-border px-4 py-3 text-sm text-muted-foreground">
          Full walkthrough:{" "}
          <ExternalLink
            href={DOCS_MCP_URL}
            className="text-primary underline underline-offset-4"
          >
            MCP guide
          </ExternalLink>
          .
        </div>
      </div>
    </Card>
  );
}
