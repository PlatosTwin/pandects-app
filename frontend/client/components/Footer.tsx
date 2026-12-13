import { Link } from "react-router-dom";
import { memo, type SVGProps } from "react";
import {
  FOOTER_COLUMNS,
  GITHUB_URL,
  LEGAL_LINKS,
  linkKey,
} from "@/components/navigation-links";
import { NavItemLink, useShowLock } from "@/components/NavLinkParts";

// lucide-react 1.x removed brand icons. This is the GitHub mark from
// lucide-react 0.462 (ISC license), drawn the same way as other lucide icons.
function GithubMark(props: SVGProps<SVGSVGElement>) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      {...props}
    >
      <path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4" />
      <path d="M9 18c-4.51 2-5-2-7-2" />
    </svg>
  );
}

const focusRing =
  "rounded-sm focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background";

function FooterComponent() {
  // Same signal as the header menus: a lock on pages that need sign-in.
  const showLock = useShowLock();
  const currentYear = new Date().getFullYear();

  return (
    <footer className="mt-auto border-t print:hidden border-border bg-background">
      <div className="app-frame">
        <nav
          aria-label="Footer"
          className="grid grid-cols-2 gap-x-6 gap-y-6 py-6 sm:grid-cols-4"
        >
          {FOOTER_COLUMNS.map((column) => (
            <div key={column.heading}>
              <h2 className="text-xs font-semibold uppercase tracking-wide text-foreground">
                {column.heading}
              </h2>
              <ul role="list" className="mt-3 space-y-2">
                {column.links.map((link) => (
                  <li key={linkKey(link)}>
                    <NavItemLink
                      link={link}
                      locked={showLock(link)}
                      className={`inline-flex items-center gap-1.5 text-sm text-muted-foreground transition-colors hover:text-foreground ${focusRing}`}
                    />
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </nav>

        <div className="flex flex-col gap-3 border-t border-border py-4 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            {/* The prerender bakes in the build year; after New Year the browser
                renders the next one. Patch the text instead of failing hydration. */}
            <span suppressHydrationWarning>
              © {currentYear} Nikita Bogdanov
            </span>
            <ul
              role="list"
              aria-label="Legal"
              className="flex flex-wrap items-center gap-x-4 gap-y-1"
            >
              {LEGAL_LINKS.map((link) => (
                <li key={link.to}>
                  <Link
                    to={link.to}
                    className={`transition-colors hover:text-foreground ${focusRing}`}
                  >
                    {link.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noopener noreferrer"
            className={`inline-flex self-start text-muted-foreground transition-colors hover:text-foreground sm:self-auto ${focusRing}`}
            title="View source code on GitHub"
            aria-label="View source code on GitHub"
          >
            <GithubMark className="h-4 w-4" aria-hidden="true" />
          </a>
        </div>
      </div>
    </footer>
  );
}

export default memo(FooterComponent);
