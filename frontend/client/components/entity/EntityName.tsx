import { Fragment, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { EntityKind, EntityNamesResponse } from "@shared/entities";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useEntityNames } from "@/hooks/use-entities";
import { cn } from "@/lib/utils";
// Inlined: a chunk's own stylesheet adds its file name to the entry script, which is
// at its size limit, and utility classes would grow the entry stylesheet.
import linkStyle from "./entity-name.css?inline";

/**
 * The slug of the profile for a printed name, if it has one. In a few agreements a
 * company name means another company of that name, which `agreement` picks out.
 */
export function entitySlug(
  names: EntityNamesResponse | undefined,
  kind: EntityKind,
  name: string,
  agreement?: string,
): string | null {
  if (kind === "company" && agreement && names?.company_exceptions?.[agreement]?.includes(name)) {
    return null;
  }
  const slugs = kind === "firm" ? names?.firms : names?.companies;
  return slugs && Object.hasOwn(slugs, name) ? slugs[name] : null;
}

/** A company field can list several parties: "Acme Inc.; Anvil LLC". */
const partiesOf = (kind: EntityKind, name: string) =>
  kind === "company" ? name.split(/;\s*/).filter(Boolean) : [name];

/** Whether any part of a printed name links to a profile. */
export function hasEntityLink(
  names: EntityNamesResponse | undefined,
  kind: EntityKind,
  name: string,
  agreement?: string,
): boolean {
  return partiesOf(kind, name).some((part) => entitySlug(names, kind, part, agreement) !== null);
}

/** A link to a company's or law firm's profile, for a slug already known. */
export function EntityLink({
  kind,
  slug,
  className,
  children,
}: {
  kind: EntityKind;
  slug: string;
  className?: string;
  children: ReactNode;
}) {
  const link = useRef<HTMLAnchorElement>(null);
  const [cutOff, setCutOff] = useState(false);
  return (
    <>
      <style href="entity-link" precedence="default">{linkStyle}</style>
      <Tooltip
        onOpenChange={(open) => {
          // Where the name is clipped, the tooltip is the place to read it in full.
          const box = open ? link.current?.closest(".truncate") : null;
          setCutOff(Boolean(box && box.scrollWidth > box.clientWidth));
        }}
      >
        <TooltipTrigger asChild>
          <Link
            ref={link}
            to={`/intel/${kind}/${slug}`}
            className={cn("entity-link", className)}
          >
            {children}
          </Link>
        </TooltipTrigger>
        <TooltipContent>
          {cutOff ? <span className="block font-medium">{children}</span> : null}
          Click to see {kind} intel
        </TooltipContent>
      </Tooltip>
    </>
  );
}

/** A printed name, linked when it has a profile and plain text otherwise. */
export function EntityName({
  kind,
  name,
  agreement,
  except,
  className,
}: {
  kind: EntityKind;
  name: string;
  /** The agreement that printed the name. */
  agreement?: string;
  /** The profile on screen, whose own name stays plain. */
  except?: string;
  className?: string;
}) {
  const { data } = useEntityNames();
  const parts = partiesOf(kind, name);
  const slugs = parts.map((part) => {
    const slug = entitySlug(data, kind, part, agreement);
    return slug === except ? null : slug;
  });
  if (!slugs.some(Boolean)) return <>{name}</>;
  return (
    <>
      {parts.map((part, index) => {
        const slug = slugs[index];
        return (
          <Fragment key={`${part}-${index}`}>
            {index > 0 && "; "}
            {slug ? (
              <EntityLink kind={kind} slug={slug} className={className}>{part}</EntityLink>
            ) : part}
          </Fragment>
        );
      })}
    </>
  );
}

/** Law firm names, as a list or as the stored "Firm; Firm" string. */
export function CounselNames({ names }: { names: string | readonly string[] }) {
  const list = typeof names === "string" ? names.split("; ") : names;
  return (
    <>
      {list.map((name, index) => (
        <Fragment key={`${name}-${index}`}>
          {index > 0 && "; "}
          <EntityName kind="firm" name={name} />
        </Fragment>
      ))}
    </>
  );
}
