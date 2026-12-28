import { forwardRef, useImperativeHandle, useLayoutEffect, useRef } from "react";
import { ChevronDown, ChevronUp, Plus, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";
import { findColorNames, findColors, type FindColor } from "./find-highlight";
import type { FindInDocumentState } from "./use-find-in-document";

interface FindBarProps {
  onClose: () => void;
  find: FindInDocumentState;
  className?: string;
}

function findStatusText(find: FindInDocumentState): string {
  if (!find.activeTerm.query.trim()) return "";
  if (find.duplicate) return "Duplicate";
  if (find.isPending) return "";
  if (find.count === 0) return "No results";
  return `${find.currentIndex + 1} of ${find.count}`;
}

const iconButton = "size-8 shrink-0 text-muted-foreground hover:text-foreground max-sm:max-w-[34px]";

function ColorPicker({ find }: { find: FindInDocumentState }) {
  const { color } = find.activeTerm;
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={cn(iconButton, "gap-0.5")}
          aria-label={"Highlight color, " + color}
          title="Change highlight color"
        >
          <span className={cn("size-3.5 rounded-full", findColors[color].dot)} />
          <ChevronDown className="size-3!" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" aria-label="Highlight color">
        <DropdownMenuRadioGroup value={color} onValueChange={(value) => find.setColor(value as FindColor)}>
          {findColorNames.map((name) => (
            <DropdownMenuRadioItem key={name} value={name} className="gap-2">
              <span className={cn("size-3 rounded-full", findColors[name].dot)} />
              {name}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** One input edits the selected term. Keep the sticky header to two rows. */
export const FindBar = forwardRef<HTMLInputElement, FindBarProps>(function FindBar(
  { onClose, find, className },
  inputRef,
) {
  const { activeTerm, terms } = find;
  const input = useRef<HTMLInputElement>(null);
  const selected = useRef<HTMLDivElement>(null);
  useImperativeHandle(inputRef, () => input.current!, []);

  useLayoutEffect(() => {
    selected.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [activeTerm.id, activeTerm.query]);

  const add = () => {
    if (!find.canAdd) return;
    find.addTerm();
    input.current?.focus();
  };

  return (
    <div
      role="search"
      aria-label="Find in agreement"
      className={cn(
        "min-w-0 rounded-lg border border-input bg-background p-0.5 focus-within:ring-2 focus-within:ring-ring",
        className,
      )}
    >
      <div className="flex h-8.5 items-center">
        <ColorPicker find={find} />
        <input
          ref={input}
          type="search"
          value={activeTerm.query}
          onChange={(event) => find.setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.nativeEvent.isComposing) return;
            if (event.key === "Escape") {
              event.preventDefault();
              onClose();
              return;
            }
            if (event.key !== "Enter") return;
            event.preventDefault();
            if (event.metaKey || event.ctrlKey) add();
            else if (event.shiftKey) find.previous();
            else find.next();
          }}
          placeholder={terms.length > 1 ? "Find another term" : "Find in agreement"}
          aria-label="Find in agreement"
          aria-describedby="reader-find-status"
          autoComplete="off"
          spellCheck={false}
          className="h-full min-w-0 flex-1 bg-transparent px-1 text-base text-foreground outline-hidden placeholder:text-muted-foreground sm:text-sm [&::-webkit-search-cancel-button]:hidden"
        />
        <span
          id="reader-find-status"
          className="shrink-0 whitespace-nowrap px-1 text-xs tabular-nums text-muted-foreground"
          aria-live="polite"
        >
          {findStatusText(find)}
          {activeTerm.query.trim() && find.isPending && !find.duplicate ? <span className="sr-only">Searching</span> : null}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={iconButton}
          onClick={add}
          disabled={!find.canAdd}
          aria-label="Add term"
          aria-keyshortcuts="Meta+Enter Control+Enter"
          title="Add term"
        >
          <Plus aria-hidden="true" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={iconButton}
          onClick={find.previous}
          disabled={!find.count}
          aria-label="Previous match"
          title="Previous match (Shift+Enter)"
        >
          <ChevronUp aria-hidden="true" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={iconButton}
          onClick={find.next}
          disabled={!find.count}
          aria-label="Next match"
          title="Next match (Enter)"
        >
          <ChevronDown aria-hidden="true" />
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={iconButton}
          onClick={onClose}
          aria-label="Close find"
          title="Close (Esc)"
        >
          <X aria-hidden="true" />
        </Button>
      </div>
      {terms.length > 1 && (
        <div role="group" aria-label="Search terms" className="flex gap-1 overflow-x-auto p-1">
          {terms.map(({ id, color, query }) => {
            const active = id === activeTerm.id;
            const label = query.trim() || "New term";
            return (
              <div
                key={id}
                ref={active ? selected : undefined}
                className={cn(
                  "flex shrink-0 items-center rounded-md border text-xs",
                  active ? "border-foreground/50 bg-muted font-medium" : "border-border",
                )}
              >
                <button
                  type="button"
                  aria-pressed={active}
                  title={label}
                  className="flex h-7 items-center gap-1.5 rounded-sm pl-2 focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => {
                    find.selectTerm(id);
                    input.current?.focus();
                  }}
                >
                  <span className={cn("size-2.5 rounded-full", findColors[color].dot)} />
                  <span className="max-w-32 truncate">{label}</span>
                </button>
                <button
                  type="button"
                  aria-label={"Remove " + label}
                  className="grid size-7 place-items-center rounded-sm text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => {
                    find.removeTerm(id);
                    input.current?.focus();
                  }}
                >
                  <X className="size-3.5" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
});
