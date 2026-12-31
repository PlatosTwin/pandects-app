import { useState } from "react";
import { Link2, Mail, Quote, Share, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ExternalLink } from "@/components/ui/external-link";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { toast } from "@/hooks/use-toast";
import { escapeHtml } from "@/lib/agreement-page";
import { cn } from "@/lib/utils";

const labels = {
  agreement: "Share agreement",
  section: "Cite section",
  search: "Share search",
};

interface ShareButtonProps {
  kind: keyof typeof labels;
  path: string;
  title: string;
  detail: string;
  className?: string;
  disabled?: boolean;
}

function referenceLink(detail: string) {
  const number = detail.match(/^§ [^ ]+/)?.[0];
  return number ? `Read ${number} on Pandects` : "Read on Pandects";
}

async function copyReference(title: string, detail: string, url: string) {
  const text = [title, detail, url].join("\n");
  if (typeof ClipboardItem !== "undefined" && navigator.clipboard?.write) {
    const html = `<strong>${escapeHtml(title)}</strong><br>${escapeHtml(detail)}<br>` +
      `<a href="${escapeHtml(url)}">${escapeHtml(referenceLink(detail))}</a>`;
    try {
      await navigator.clipboard.write([new ClipboardItem({
        "text/plain": new Blob([text], { type: "text/plain" }),
        "text/html": new Blob([html], { type: "text/html" }),
      })]);
      return;
    } catch {
      // Some clipboard implementations only accept plain text.
    }
  }
  await navigator.clipboard.writeText(text);
}

const actionClass = "h-11 w-full justify-start gap-3 px-3 sm:h-10";

function shareData({ title, detail, path }: ShareButtonProps) {
  return {
    title: `${title.replace(/[\r\n]+/g, " ")} | Pandects`,
    text: [title, detail].join("\n"),
    url: new URL(path, window.location.origin).href,
  };
}

function ShareOptions(props: ShareButtonProps & { close: () => void }) {
  const { kind, title, detail, close } = props;
  const native = shareData(props);
  const { url, title: subject } = native;
  const section = kind === "section";
  const search = kind === "search";
  const body = [title, detail, "", url].join("\r\n");

  async function copy() {
    try {
      if (section) await copyReference(title, detail, url);
      else await navigator.clipboard.writeText(url);
      close();
      toast({ title: section ? "Reference copied" : "Link copied" });
    } catch {
      toast({ title: "Copy failed", variant: "destructive" });
    }
  }

  async function share() {
    try {
      await navigator.share(native);
      close();
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      toast({ title: "Couldn’t open sharing. Try copying instead.", variant: "destructive" });
    }
  }

  return (
    <PopoverContent align="end" collisionPadding={8} aria-label={labels[kind]}
      className="max-h-[var(--radix-popover-content-available-height)] w-[min(20rem,calc(100vw-2rem))] overflow-y-auto p-2">
      <div className="flex items-center justify-between pl-2">
        <strong className="font-semibold">{labels[kind]}</strong>
        <Button variant="ghost" size="icon" aria-label="Close" onClick={close}><X aria-hidden="true" /></Button>
      </div>
      <div className="my-1 rounded-lg bg-muted p-3 text-sm wrap-anywhere">
        <div className="font-semibold">{title}</div>
        <div>{detail}</div>
        {section && <a className="mt-1 block text-primary underline underline-offset-2" href={url}>{referenceLink(detail)}</a>}
        {search && <p className="mt-2 text-xs text-muted-foreground">Anyone with the link can see these filters. Results may change as deals are added.</p>}
      </div>
      <Button type="button" variant="ghost" className={cn(actionClass, "text-primary")} onClick={copy}>
        <Link2 aria-hidden="true" />{section ? "Copy reference" : search ? "Copy search link" : "Copy link"}
      </Button>
      {typeof navigator.share === "function" && (
        <Button type="button" variant="ghost" className={actionClass} onClick={share}>
          <Share aria-hidden="true" />Share via…
        </Button>
      )}
      <Button asChild variant="ghost" className={actionClass}>
        <a href={`mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`}>
          <Mail aria-hidden="true" />Email
        </a>
      </Button>
      <Button asChild variant="ghost" className={actionClass}>
        <ExternalLink hideIcon href={`https://www.linkedin.com/sharing/share-offsite/?url=${encodeURIComponent(url)}`}>
          <span className="inline-grid size-4 place-items-center rounded-xs bg-primary text-xs font-bold text-primary-foreground" aria-hidden="true">in</span>
          LinkedIn
        </ExternalLink>
      </Button>
    </PopoverContent>
  );
}

export function ShareButton(props: ShareButtonProps) {
  const [open, setOpen] = useState(false);
  const { kind, className } = props;
  const section = kind === "section";
  const Icon = section ? Quote : Share;
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button type="button" variant={kind === "search" ? "outline" : "ghost"} size="sm"
          aria-label={labels[kind]} title={labels[kind]} disabled={props.disabled}
          onClick={(event) => {
            // Keep Copy reference available even on phones with a native share sheet.
            if (open || section || !navigator.share || !window.matchMedia?.("(max-width: 767px)").matches) return;
            event.preventDefault();
            void navigator.share(shareData(props)).catch((error: unknown) => {
              if (!(error instanceof Error && error.name === "AbortError")) setOpen(true);
            });
          }}
          className={cn("shrink-0 gap-1.5 text-muted-foreground hover:text-foreground data-[state=open]:bg-accent", className)}>
          <Icon aria-hidden="true" />
          {section ? "Cite" : <span className="hidden lg:inline">{kind === "search" ? "Share search" : "Share"}</span>}
        </Button>
      </PopoverTrigger>
      {open && !props.disabled && <ShareOptions {...props} close={() => setOpen(false)} />}
    </Popover>
  );
}
