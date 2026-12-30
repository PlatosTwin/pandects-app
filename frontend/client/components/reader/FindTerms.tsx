import { useRef, type RefObject } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import { findColors, type FindTerm } from "./find-highlight";

const MAX_VISIBLE = 3;

interface FindTermsProps {
  terms: FindTerm[];
  onEdit: (id: number) => void;
  onRemove: (id: number) => void;
  /** Takes focus when the last term goes. */
  findButtonRef: RefObject<HTMLButtonElement | null>;
}

/** The terms that stay highlighted while the find panel is closed. */
export function FindTerms({ terms, onEdit, onRemove, findButtonRef }: FindTermsProps) {
  const list = useRef<HTMLUListElement>(null);
  if (!terms.length) return null;
  const visible = terms.slice(0, MAX_VISIBLE);
  const hidden = terms.slice(MAX_VISIBLE);

  const remove = (id: number, index: number) => {
    onRemove(id);
    window.requestAnimationFrame(() => {
      const buttons = list.current?.querySelectorAll<HTMLButtonElement>(".reader-find-chip-remove");
      (buttons?.[index] ?? (buttons?.length ? buttons[buttons.length - 1] : findButtonRef.current))?.focus();
    });
  };

  return (
    <ul ref={list} aria-label="Highlighted terms" className="reader-find-chips">
      {visible.map((term, index) => (
        <li key={term.id} className="reader-find-chip">
          <button type="button" aria-label={"Edit " + term.query.trim()} title={"Edit " + term.query.trim()} onClick={() => onEdit(term.id)}>
            <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", findColors[term.color].dot)} />
            <span className="truncate">{term.query.trim()}</span>
          </button>
          <button
            type="button"
            className="reader-find-chip-remove"
            aria-label={"Remove " + term.query.trim()}
            title={"Remove " + term.query.trim()}
            onClick={() => remove(term.id, index)}
          >
            <X className="size-3" aria-hidden="true" />
          </button>
        </li>
      ))}
      {hidden.length > 0 && (
        <li className="reader-find-chip flex-none">
          <button
            type="button"
            aria-label={`Show ${hidden.length} more`}
            title={hidden.map((term) => term.query.trim()).join(", ")}
            onClick={() => onEdit(hidden[0].id)}
          >
            +{hidden.length}
          </button>
        </li>
      )}
    </ul>
  );
}
