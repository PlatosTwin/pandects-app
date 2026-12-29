import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Plus, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import { findColorNames, findColors, type FindColor, type FindTerm } from "./find-highlight";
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

const iconButton = "reader-find-button size-8 shrink-0 text-muted-foreground hover:text-foreground";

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

function RemoveTerm({ term, onRemove }: { term: FindTerm; onRemove: (id: number) => void }) {
  const label = "Remove " + (term.query.trim() || "New term");
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className="reader-find-remove grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      onClick={() => onRemove(term.id)}
    >
      <X className="size-3.5" aria-hidden="true" />
    </button>
  );
}

function OtherTerm({ term, onSelect, onRemove }: {
  term: FindTerm;
  onSelect: (id: number) => void;
  onRemove: (id: number) => void;
}) {
  return (
    <div className="reader-find-other flex min-w-0 items-center rounded-lg hover:bg-muted">
      <button
        type="button"
        title={term.query}
        onClick={() => onSelect(term.id)}
        className="flex min-w-0 flex-1 items-center gap-1.5 rounded-lg pl-1.5 text-left text-sm focus-visible:ring-2 focus-visible:ring-ring"
      >
        <span aria-hidden="true" className={cn("size-2.5 shrink-0 rounded-full", findColors[term.color].dot)} />
        <span>{term.query.trim()}</span>
      </button>
      <RemoveTerm term={term} onRemove={onRemove} />
    </div>
  );
}

export const FindBar = forwardRef<HTMLInputElement, FindBarProps>(function FindBar(
  { onClose, find, className },
  inputRef,
) {
  const { activeTerm, terms } = find;
  const multiple = terms.length > 1;
  const others = terms.filter(term => term.id !== activeTerm.id);
  const input = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const focusEditor = useRef(false);
  useImperativeHandle(inputRef, () => input.current!, []);

  // Keep the same input when switching terms. Focus after React has moved it into position.
  useLayoutEffect(() => {
    if (!focusEditor.current) return;
    focusEditor.current = false;
    input.current?.focus({ preventScroll: true });
    input.current?.select();
  }, [terms, activeTerm.id]);

  const add = () => {
    if (!find.canAdd) return;
    focusEditor.current = true;
    find.addTerm();
  };
  const select = (id: number) => {
    setOpen(false);
    focusEditor.current = true;
    find.selectTerm(id);
  };
  const remove = (id: number) => {
    setOpen(false);
    focusEditor.current = true;
    find.removeTerm(id);
  };

  const editor = (
    <div key="editor" className="reader-find-editor flex min-w-0 flex-1 items-center rounded-lg border border-input bg-background">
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
        className="h-full min-w-0 flex-1 bg-transparent px-1 text-base text-foreground outline-hidden placeholder:text-muted-foreground sm:text-sm [&::-webkit-search-cancel-button]:hidden"
      />
      {multiple && <RemoveTerm term={activeTerm} onRemove={remove} />}
    </div>
  );

  return (
    <div
      role="search"
      aria-label="Find in agreement"
      className={cn("reader-find min-w-0", className)}
      onKeyDownCapture={event => {
        if (event.key === "Escape" && !event.defaultPrevented && !event.nativeEvent.isComposing &&
            event.keyCode !== 229 && !open && event.currentTarget.contains(event.target as Node)) {
          event.preventDefault();
          onClose();
        }
      }}
    >
      <div className="reader-find-bar" data-terms={terms.length} data-list-open={open || undefined}>
        <div className="reader-find-fields" role={multiple ? "group" : undefined} aria-label={multiple ? "Search terms" : undefined}>
          {terms.map(term => term.id === activeTerm.id ? editor : (
            <OtherTerm key={term.id} term={term} onSelect={select} onRemove={remove} />
          ))}
        </div>
        {multiple && (
          <Popover open={open} onOpenChange={setOpen}>
            <PopoverTrigger asChild>
              <Button type="button" variant="ghost" size="sm" className="reader-find-more gap-1 px-2 text-primary"
                aria-label={`Other search terms (${others.length})`}>
                {others.slice(0, 3).map(term => (
                  <span key={term.id} className={cn("size-2 shrink-0 rounded-full", findColors[term.color].dot)} />
                ))}
                <span>{others.length} more</span>
                <ChevronDown className="size-3.5!" aria-hidden="true" />
              </Button>
            </PopoverTrigger>
            <PopoverContent align="start" aria-label="Other search terms"
              className="reader-find-list w-80 max-w-[calc(100vw-2rem)] overflow-y-auto p-1"
              onCloseAutoFocus={event => {
                if (document.activeElement === input.current) event.preventDefault();
              }}>
              {others.map(term => (
                <OtherTerm key={term.id} term={term} onSelect={select} onRemove={remove} />
              ))}
            </PopoverContent>
          </Popover>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          className={iconButton}
          onClick={add}
          disabled={!find.canAdd}
          aria-label="Add term"
          aria-keyshortcuts="Meta+Enter Control+Enter"
          title="Add term (⌘Enter or Ctrl+Enter)"
        >
          <Plus aria-hidden="true" />
        </Button>
        <span
          id="reader-find-status"
          className="reader-find-status shrink-0 whitespace-nowrap px-1 text-xs tabular-nums text-muted-foreground"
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
    </div>
  );
});
