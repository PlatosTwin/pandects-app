import { ArrowUpRight, type LucideIcon } from "lucide-react";
import { ExternalLink } from "@/components/ui/external-link";
import "./data-access.css";

interface ActionLinkProps {
  icon: LucideIcon;
  title: string;
  description: string;
  href: string;
  onClick?: () => void;
}

/** One external destination in a split introduction's action list. */
export function ActionLink({ icon: Icon, title, description, href, onClick }: ActionLinkProps) {
  return (
    <ExternalLink href={href} className="data-access" hideIcon onClick={onClick}>
      <Icon aria-hidden="true" />
      <span>
        <strong>{title}</strong>
        <small>{description}</small>
      </span>
      <ArrowUpRight aria-hidden="true" />
    </ExternalLink>
  );
}
