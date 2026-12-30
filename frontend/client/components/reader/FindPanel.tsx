import { useLayoutEffect, useRef, type RefObject } from "react";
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
import { findColorNames, findColors, type FindColor, type FindTerm } from "./find-highlight";
import type { FindInDocumentState } from "./use-find-in-document";

interface FindPanelProps {
  id?: string;
  panelRef?: RefObject<HTMLDivElement | null>;
  inputRef?: RefObject<HTMLInputElement | null>;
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

const stepButton = "reader-find-step text-muted-foreground hover:text-foreground";

function ColorPicker({ find }: { find: FindInDocumentState }) {
  const { color } = find.activeTerm;
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className="reader-find-color text-muted-foreground hover:text-foreground"
          aria-label={"Highlight color, " + color}
          title="Change highlight color"
        >
          <span className={cn("size-3 rounded-full", findColors[color].dot)} />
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

function RemoveTerm({ term, onRemove }: { term: FindTerm; onRemove: (id: number) => void }) {
  const label = "Remove " + (term.query.trim() || "New term");
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className="reader-find-remove rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
      onClick={() => onRemove(term.id)}
    >
      <X className="size-3.5" aria-hidden="true" />
    </button>
  );
}

/** Find in the reader: one row per term. The selected row is the search field. */
export function FindPanel({ id, panelRef, inputRef, onClose, find, className }: FindPanelProps) {
  const { activeTerm, terms } = find;
  const multiple = terms.length > 1;
  const ownInput = useRef<HTMLInputElement>(null);
  const input = inputRef ?? ownInput;
  const focusEditor = useRef(false);

  // Keep the same input when switching terms. Focus after React has moved it into position.
  useLayoutEffect(() => {
    if (!focusEditor.current) return;
    focusEditor.current = false;
    input.current?.focus({ preventScroll: true });
    input.current?.select();
    input.current?.scrollIntoView?.({ block: "nearest" });
  }, [terms, activeTerm.id, input]);

  const add = () => {
    if (!find.canAdd) return;
    focusEditor.current = true;
    find.addTerm();
  };
  const select = (termId: number) => {
    focusEditor.current = true;
    find.selectTerm(termId);
  };
  const remove = (termId: number) => {
    focusEditor.current = true;
    find.removeTerm(termId);
  };

  const clear = () => {
    focusEditor.current = true;
    find.reset();
  };

  const editor = (
    <div key="editor" className="reader-find-row">
      <div className="reader-find-field rounded-lg border border-input bg-background">
        <ColorPicker find={find} />
        <input
          ref={input}
          type="search"
          value={activeTerm.query}
          onChange={(event) => find.setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.nativeEvent.isComposing || event.keyCode === 229) return;
            if (event.key === "Backspace" && !activeTerm.query && multiple) {
              event.preventDefault();
              if (!event.repeat) remove(activeTerm.id);
              return;
            }
            if (event.key !== "Enter") return;
            event.preventDefault();
            if (event.metaKey || event.ctrlKey) add();
            else if (event.shiftKey) find.previous();
            else find.next();
          }}
          title={activeTerm.query || undefined}
          placeholder={multiple ? "Find another term" : "Find in agreement"}
          aria-label="Find in agreement"
          aria-describedby="reader-find-status"
          autoComplete="off"
          spellCheck={false}
          className="h-full min-w-0 flex-1 bg-transparent text-base text-foreground outline-hidden placeholder:text-muted-foreground sm:text-sm [&::-webkit-search-cancel-button]:hidden"
        />
        <span
          id="reader-find-status"
          className="shrink-0 whitespace-nowrap px-1.5 text-xs tabular-nums text-muted-foreground"
          aria-live="polite"
        >
          {findStatusText(find)}
          {activeTerm.query.trim() && find.isPending && !find.duplicate ? <span className="sr-only">Searching</span> : null}
        </span>
      </div>
      {multiple && <RemoveTerm term={activeTerm} onRemove={remove} />}
    </div>
  );

  return (
    <div
      ref={panelRef}
      id={id}
      role="search"
      aria-label="Find in agreement"
      className={cn("reader-find rounded-xl border border-border bg-popover p-2 text-popover-foreground shadow-overlay", className)}
      onKeyDownCapture={event => {
        if (event.key === "Escape" && !event.defaultPrevented && !event.nativeEvent.isComposing &&
            event.keyCode !== 229 && event.currentTarget.contains(event.target as Node)) {
          event.preventDefault();
          onClose();
        }
      }}
    >
      <div
        className="reader-find-rows"
        role={multiple ? "group" : undefined}
        aria-label={multiple ? "Search terms" : undefined}
      >
        {terms.map(term => term.id === activeTerm.id ? editor : (
          <div key={term.id} className="reader-find-row">
            <button
              type="button"
              title={term.query}
              onClick={() => select(term.id)}
              className="reader-find-field rounded-lg text-left text-base hover:bg-muted focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring sm:text-sm"
            >
              <span aria-hidden="true" className={cn("size-3 shrink-0 rounded-full", findColors[term.color].dot)} />
              <span className="truncate">{term.query.trim()}</span>
            </button>
            <RemoveTerm term={term} onRemove={remove} />
          </div>
        ))}
      </div>
      <div className="reader-find-actions">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="gap-2 px-2 text-primary hover:text-primary"
          onClick={add}
          disabled={!find.canAdd}
          aria-keyshortcuts="Meta+Enter Control+Enter"
          title="Add term (⌘Enter or Ctrl+Enter)"
        >
          <Plus className="size-4" aria-hidden="true" />
          Add term
        </Button>
        <div className="reader-find-steps">
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className={stepButton}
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
            className={stepButton}
            onClick={find.next}
            disabled={!find.count}
            aria-label="Next match"
            title="Next match (Enter)"
          >
            <ChevronDown aria-hidden="true" />
          </Button>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="px-2 text-muted-foreground hover:text-foreground"
          onClick={clear}
          disabled={!multiple && !activeTerm.query}
          aria-label="Clear all terms"
          title="Clear all terms"
        >
          Clear
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="px-2 text-muted-foreground hover:text-foreground"
          onClick={onClose}
          aria-label="Close find"
          title="Close (Esc)"
        >
          Close
        </Button>
      </div>
    </div>
  );
}
