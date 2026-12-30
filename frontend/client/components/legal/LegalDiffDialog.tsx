import { Fragment } from "react";
import { useQuery } from "@tanstack/react-query";

import { ErrorState } from "@/components/StateMessage";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { LoadingSpinner } from "@/components/ui/loading-spinner";
import { fetchLegalText, formatLegalDate, type LegalChange } from "@/lib/legal-history";
import { diffMarkdown, type DiffPart } from "@/lib/text-diff";

import "./LegalDiffDialog.css";

function Parts({ parts }: { parts: DiffPart[] }) {
  return parts.map((part, index) => {
    const text = part.bold ? <strong className="font-semibold">{part.text}</strong> : part.text;
    if (part.kind === "same") return <Fragment key={index}>{text}</Fragment>;
    const Tag = part.kind === "added" ? "ins" : "del";
    // Neighbors of the same kind differ only in weight: name the change once.
    const before = parts[index - 1];
    const first = before?.kind !== part.kind;
    const touching = part.kind === "added" && before?.kind === "removed" && !/^\s/.test(part.text);
    return (
      <Fragment key={index}>
        {touching ? " " : null}
        <Tag>
          {first ? <span className="sr-only">{part.kind === "added" ? " Added: " : " Removed: "}</span> : null}
          {text}
        </Tag>
      </Fragment>
    );
  });
}

export default function LegalDiffDialog({
  change,
  onClose,
  returnFocus,
}: {
  change: LegalChange & { previous: NonNullable<LegalChange["previous"]> };
  onClose: () => void;
  returnFocus: () => void;
}) {
  const { previous, current, title } = change;
  const { data, isError, refetch } = useQuery({
    queryKey: ["legal-diff", previous.version, current.version, current.file],
    queryFn: async () => {
      const [before, after] = await Promise.all([
        fetchLegalText(previous),
        fetchLegalText(current),
      ]);
      return diffMarkdown(before, after);
    },
    networkMode: "always",
    staleTime: Infinity,
  });

  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent
        className="legal-diff flex max-w-3xl flex-col gap-0 overflow-hidden p-0"
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          returnFocus();
        }}
      >
        <DialogHeader className="border-b border-border px-5 py-4 pr-12 text-left sm:px-7">
          <DialogTitle className="text-xl leading-tight">{title}: every edit</DialogTitle>
          <DialogDescription>
            {formatLegalDate(previous.version)} compared with {formatLegalDate(current.version)}.{" "}
            <span className="whitespace-nowrap">
              <del>Removed</del> <ins>Added</ins>
            </span>
          </DialogDescription>
        </DialogHeader>
        <div
          className="min-h-0 overflow-y-auto overscroll-contain px-5 py-5 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring sm:px-7"
          tabIndex={0}
          role="region"
          aria-label={`Edits to the ${title}`}
        >
          {isError ? (
            <ErrorState
              variant="inline"
              title="Could not load the edits"
              onRetry={() => void refetch()}
            />
          ) : data ? (
            <div className="grid gap-7">
              {data.map((section, index) => (
                <section key={index} className="grid gap-3">
                  {section.title.length > 0 ? (
                    <h3 className="text-base font-semibold"><Parts parts={section.title} /></h3>
                  ) : null}
                  {section.blocks.map((block, blockIndex) => (
                    <p
                      key={blockIndex}
                      className="text-sm leading-relaxed"
                      data-list-item={block.list || undefined}
                    >
                      <Parts parts={block.parts} />
                    </p>
                  ))}
                </section>
              ))}
            </div>
          ) : (
            <div className="flex min-h-48 items-center justify-center">
              <LoadingSpinner size="md" aria-label="Loading the edits" />
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
