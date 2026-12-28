import { Check, CircleAlert, Copy, Download } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useCopyToClipboard } from "@/components/ui/copy-button";
import { downloadBlob } from "@/lib/csv-export";

export interface TaxonomyExportButtonsProps {
  /** Built lazily so the tree text is only rendered when a button is used. */
  getText: () => string;
  fileName: string;
  disabled?: boolean;
}

/**
 * Copy-to-clipboard and download-as-.txt controls for the taxonomy tree.
 * Both emit the same tree-shaped plain text regardless of the view mode
 * currently selected on the page.
 */
export function TaxonomyExportButtons({
  getText,
  fileName,
  disabled = false,
}: TaxonomyExportButtonsProps) {
  const { state: copyState, copy } = useCopyToClipboard();

  const handleCopy = () => copy(getText());

  const handleDownload = () => {
    const blob = new Blob([getText()], { type: "text/plain;charset=utf-8;" });
    downloadBlob(blob, fileName);
  };

  const copyLabel =
    copyState === "copied"
      ? "Copied"
      : copyState === "failed"
        ? "Copy failed"
        : "Copy";

  return (
    <div className="flex items-center">
      <Button
        type="button"
        variant="ghost"
        onClick={() => void handleCopy()}
        disabled={disabled}
        className="size-11 px-0 text-muted-foreground md:size-9"
        title={copyState === "idle" ? "Copy taxonomy tree as text" : copyLabel}
        aria-label={
          copyState === "idle" ? "Copy taxonomy tree as text" : copyLabel
        }
      >
        {copyState === "copied" ? (
          <Check className="h-4 w-4" aria-hidden="true" />
        ) : copyState === "failed" ? (
          <CircleAlert className="size-4 text-destructive" aria-hidden="true" />
        ) : (
          <Copy className="h-4 w-4" aria-hidden="true" />
        )}
        <span className="sr-only">{copyLabel}</span>
      </Button>
      <Button
        type="button"
        variant="ghost"
        onClick={handleDownload}
        disabled={disabled}
        className="size-11 px-0 text-muted-foreground md:size-9"
        title="Download taxonomy tree as a text file"
        aria-label="Download taxonomy tree as a text file"
      >
        <Download className="h-4 w-4" aria-hidden="true" />
      </Button>
      <span className="sr-only" role="status" aria-live="polite">
        {copyState === "copied"
          ? "Taxonomy tree copied to clipboard"
          : copyState === "failed"
            ? "Copying the taxonomy tree failed"
            : ""}
      </span>
    </div>
  );
}
