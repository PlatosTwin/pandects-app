import { Archive, Bot, Coffee, Database, MessageSquareWarning, Server, Star } from "lucide-react";
import { ActionLink } from "@/components/ActionLink";
import { GITHUB_URL } from "@/components/navigation-links";
import { PageHeader } from "@/components/PageHeader";
import { PageShell } from "@/components/PageShell";
import { SectionHeader } from "@/components/SectionHeader";
import { SplitIntro } from "@/components/SplitIntro";
import { trackEvent } from "@/lib/analytics";

const coffeeUrl = "https://www.buymeacoffee.com/nmbogdan";

const moneyItems = [
  {
    icon: Server,
    title: "Hosting",
    description: "Website, API, MCP server, docs, and domain.",
  },
  {
    icon: Database,
    title: "Databases",
    description: "MariaDB for agreements and Postgres for accounts.",
  },
  {
    icon: Archive,
    title: "Storage & backups",
    description: "Daily database snapshots, plus every data release on Cloudflare R2.",
  },
  {
    icon: Bot,
    title: "AI agents & models",
    description: "Page classification, taxonomy labels, deal details, and text repair.",
  },
];

export default function Support() {
  return (
    <>
      <section id="support-development" className="scroll-mt-24" aria-labelledby="support-development-heading">
        <SplitIntro>
          <div>
            <PageHeader
              title="Support"
              titleId="support-development-heading"
              className="mb-5 sm:mb-5"
              description="Pandects is free to use. Contributions help pay for hosting, data processing, and ongoing development."
            />
            <p className="text-sm text-muted-foreground">
              Pandects is not a registered nonprofit, so contributions are not tax-deductible.
            </p>
          </div>
          <nav id="other-ways" className="scroll-mt-24" aria-labelledby="other-ways-heading">
            <h2 id="other-ways-heading" className="sr-only">Ways to help</h2>
            <ActionLink
              icon={Coffee}
              title="Buy Me a Coffee"
              description="Help cover operating costs"
              href={coffeeUrl}
              onClick={() => trackEvent("buy_me_a_coffee_click", { href: coffeeUrl })}
            />
            <ActionLink
              icon={Star}
              title="Star on GitHub"
              description="Help others discover Pandects"
              href={GITHUB_URL}
            />
            <ActionLink
              icon={MessageSquareWarning}
              title="Open an issue"
              description="Report a bug or request a feature on GitHub"
              href={`${GITHUB_URL}/issues`}
            />
          </nav>
        </SplitIntro>
      </section>
      <PageShell layout="data">
        <section id="operating-costs" className="scroll-mt-24" aria-labelledby="operating-costs-heading">
          <SectionHeader title="Operating costs" id="operating-costs-heading" />
          <dl className="split-pair mt-4 gap-y-0">
            {moneyItems.map(({ icon: Icon, title, description }) => (
              <div key={title} className="border-t py-4">
                <dt className="flex items-center gap-4 font-[550] tracking-tight">
                  <Icon className="size-5" strokeWidth={1.7} aria-hidden="true" />
                  {title}
                </dt>
                <dd className="mt-1 pl-9 text-sm text-muted-foreground">{description}</dd>
              </div>
            ))}
          </dl>
        </section>
      </PageShell>
    </>
  );
}
