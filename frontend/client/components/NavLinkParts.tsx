import { forwardRef, useContext, type ComponentPropsWithoutRef } from "react";
import { Link } from "react-router-dom";
import { ExternalLink } from "lucide-react";
import { AuthContext } from "@/contexts/AuthContext";
import { cn } from "@/lib/utils";
import type { NavLinkItem } from "@/components/navigation-links";

// Static renders without a provider use the loading state.
export function useNavAuth() {
  const ctx = useContext(AuthContext);
  return {
    status: ctx?.status ?? "loading",
    user: ctx?.user ?? null,
    logout: ctx?.logout,
  };
}

export function NavLinkContent({ link }: { link: NavLinkItem }) {
  return (
    <>
      <span>{link.label}</span>
      {link.kind === "external" && (
        <>
          <ExternalLink
            className="h-3 w-3 shrink-0 text-muted-foreground"
            aria-hidden="true"
          />
          <span className="sr-only">(opens in a new tab)</span>
        </>
      )}
    </>
  );
}

type NavItemLinkProps = Omit<ComponentPropsWithoutRef<"a">, "href"> & {
  link: NavLinkItem;
  active?: boolean;
};

// Renders an internal route as <Link> and an external URL as a new-tab <a>.
// Forwards refs and props so it works under Radix `asChild` slots.
export const NavItemLink = forwardRef<HTMLAnchorElement, NavItemLinkProps>(
  function NavItemLink(
    { link, active = false, children, ...rest },
    ref,
  ) {
    const content = children ?? <NavLinkContent link={link} />;
    if (link.kind === "external") {
      return (
        <a
          ref={ref}
          href={link.href}
          target="_blank"
          rel="noopener noreferrer"
          data-panda-target={link.pandaTarget}
          {...rest}
        >
          {content}
        </a>
      );
    }
    return (
      <Link
        ref={ref}
        to={link.to}
        data-panda-target={link.pandaTarget}
        aria-current={active ? "page" : undefined}
        {...rest}
      >
        {content}
      </Link>
    );
  },
);

export function avatarInitial(email: string): string {
  const first = email.trim().charAt(0);
  return first ? first.toUpperCase() : "?";
}

export function AvatarInitial({
  email,
  className,
}: {
  email: string;
  className?: string;
}) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        "inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary/10 text-sm font-semibold text-primary ring-1 ring-inset ring-primary/20",
        className,
      )}
    >
      {avatarInitial(email)}
    </span>
  );
}
