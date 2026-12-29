import { ArrowDown, ArrowUp, Rows2, Rows4 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { sortFieldsForMode, type SearchMode, type SortField } from "@shared/search";

export type ResultsDensity = "comfy" | "compact";

const SORT_FIELD_LABELS: Record<SortField, string> = {
  year: "Year",
  target: "Target",
  acquirer: "Acquirer",
  value: "Value",
};

export interface ResultsToolbarProps {
  mode: SearchMode;
  sortBy: SortField;
  sortDirection: "asc" | "desc";
  onSortResults: (field: SortField) => void;
  onToggleSortDirection: () => void;
  density?: ResultsDensity;
  /** Omit to hide the density toggle. */
  onDensityChange?: (density: ResultsDensity) => void;
  disabled?: boolean;
  className?: string;
}

/** Sort field + direction and the density toggle, for the results header. */
export function ResultsToolbar({
  mode,
  sortBy,
  sortDirection,
  onSortResults,
  onToggleSortDirection,
  density = "comfy",
  onDensityChange,
  disabled = false,
  className,
}: ResultsToolbarProps) {
  return (
    <div className={cn("flex items-center gap-1", className)}>
      <Select
        value={sortBy}
        onValueChange={(value) => onSortResults(value as SortField)}
        disabled={disabled}
      >
        <SelectTrigger
          className="h-11 w-auto gap-1 border-0 bg-transparent px-1 text-[13px] md:h-8 md:w-34 md:border md:px-3 md:text-sm"
          aria-label={`Sort ${mode === "transactions" ? "deals" : mode === "tax" ? "tax clauses" : "sections"} by`}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {sortFieldsForMode(mode).map((field) => (
            <SelectItem key={field} value={field}>
              <span className="hidden md:inline">Sort: </span>
              {SORT_FIELD_LABELS[field]}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={onToggleSortDirection}
        disabled={disabled}
        className="h-11 w-9 p-0 md:h-8 md:w-8"
        title={`Sort ${sortDirection === "asc" ? "descending" : "ascending"}`}
        aria-label={`Sort ${sortDirection === "asc" ? "descending" : "ascending"}`}
      >
        {sortDirection === "asc" ? (
          <ArrowUp className="h-4 w-4" aria-hidden="true" />
        ) : (
          <ArrowDown className="h-4 w-4" aria-hidden="true" />
        )}
      </Button>
      {onDensityChange ? (
        <ToggleGroup
          type="single"
          aria-label="Results density"
          value={density}
          onValueChange={(value) => {
            if (value === "comfy" || value === "compact") onDensityChange(value);
          }}
          variant="outline"
          size="xs"
          className="hidden md:flex"
        >
          <ToggleGroupItem value="comfy" aria-label="Comfy density" title="Comfy density">
            <Rows2 className="h-3.5 w-3.5" aria-hidden="true" />
          </ToggleGroupItem>
          <ToggleGroupItem value="compact" aria-label="Compact density" title="Compact density">
            <Rows4 className="h-3.5 w-3.5" aria-hidden="true" />
          </ToggleGroupItem>
        </ToggleGroup>
      ) : null}
    </div>
  );
}
