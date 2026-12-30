import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { KeyRound, Quote, Settings, Star } from "lucide-react";
import { PageHeader, type PageHeaderProps } from "@/components/PageHeader";
import { PageShell } from "@/components/PageShell";
import { Eyebrow } from "@/components/ui/eyebrow";
import { cn } from "@/lib/utils";

const sections = [
  { to: "/favorites", label: "Favorites", icon: Star },
  { to: "/account/excerpts", label: "Saved excerpts", short: "Excerpts", icon: Quote },
  { to: "/account", label: "API & usage", short: "API", icon: KeyRound },
  { to: "/account/settings", label: "Settings", icon: Settings },
];

interface AccountShellProps extends PageHeaderProps {
  children: ReactNode;
  projects?: ReactNode;
}

export function AccountShell({ children, projects, ...header }: AccountShellProps) {
  return (
    <PageShell layout="data">
      <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-[15rem_minmax(0,1fr)] lg:gap-12 xl:grid-cols-[17rem_minmax(0,1fr)] xl:gap-10 print:block">
        <div className="min-w-0 self-start lg:surface-mist lg:p-4 lg:sticky lg:top-20 lg:max-h-[calc(100dvh-6rem)] lg:overflow-y-auto print:hidden">
          <Eyebrow className="mb-2 lg:mt-3 lg:mb-6">Account</Eyebrow>
          <nav aria-label="Account" className="flex flex-wrap justify-between gap-x-4 border-b border-border sm:justify-start sm:gap-x-6 lg:flex-col lg:gap-1 lg:border-b-0">
            {sections.map(({ to, label, short, icon: Icon }) => (
              <NavLink
                key={to}
                end
                to={to}
                aria-label={label}
                className={({ isActive }) => cn(
                  "flex min-h-10 items-center gap-2.5 border-b-2 py-2 text-sm transition-colors hover:text-primary lg:border-b-0 lg:border-l-2 lg:pl-3",
                  isActive
                    ? "border-vermilion font-medium text-foreground"
                    : "border-transparent text-muted-foreground",
                )}
              >
                <Icon aria-hidden="true" className="hidden size-4 sm:block" />
                {short ? <><span className="sm:hidden">{short}</span><span className="hidden sm:inline">{label}</span></> : label}
              </NavLink>
            ))}
          </nav>
          {projects && <div className="mt-4 border-t border-border lg:mt-6">{projects}</div>}
        </div>
        <div className="min-w-0">
          <PageHeader {...header} />
          {children}
        </div>
      </div>
    </PageShell>
  );
}
