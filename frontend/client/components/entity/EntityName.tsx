import { Fragment, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type { EntityKind, EntityNamesResponse } from "@shared/entities";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useEntityNames } from "@/hooks/use-entities";
import { cn } from "@/lib/utils";
import "./entity-name.css";

/** The slug of the profile for a printed name, if it has one. */
export function entitySlug(
  names: EntityNamesResponse | undefined,
  kind: EntityKind,
  name: string,
): string | null {
  const slugs = kind === "firm" ? names?.firms : names?.companies;
  return slugs && Object.hasOwn(slugs, name) ? slugs[name] : null;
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
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Link
          to={`/intel/${kind}/${slug}`}
          className={cn("entity-link", className)}
        >
          {children}
        </Link>
      </TooltipTrigger>
      <TooltipContent>See {kind} intel</TooltipContent>
    </Tooltip>
  );
}

/** A printed name, linked when it has a profile and plain text otherwise. */
export function EntityName({
  kind,
  name,
  except,
  className,
}: {
  kind: EntityKind;
  name: string;
  /** The profile on screen, whose own name stays plain. */
  except?: string;
  className?: string;
}) {
  const { data } = useEntityNames();
  const slug = entitySlug(data, kind, name);
  if (!slug || slug === except) return <>{name}</>;
  return (
    <EntityLink kind={kind} slug={slug} className={className}>
      {name}
    </EntityLink>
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
