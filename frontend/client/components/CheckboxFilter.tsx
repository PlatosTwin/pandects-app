import { useEffect, useId, useMemo, useState } from "react";
import { ChevronDown, Check } from "lucide-react";
import { truncateText, pluralizeLabel, formatFilterOption, pluralize } from "@/lib/text-utils";
import { cn } from "@/lib/utils";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { errorMessage } from "@/lib/api/client";

const ASYNC_OPTION_CACHE = new Map<string, string[]>();

interface CheckboxFilterProps {
  label: string;
  options: string[];
  selectedValues: string[];
  onToggle: (value: string) => void;
  className?: string;
  hideSearch?: boolean;
  disabled?: boolean;
  formatValues?: boolean; // Whether to format option values (for hardcoded enums)
  asyncSearch?: {
    loadOptions: (query: string) => Promise<string[]>;
  };
}

export function CheckboxFilter({
  label,
  options,
  selectedValues,
  onToggle,
  className,
  hideSearch = false,
  disabled = false,
  formatValues = false,
  asyncSearch,
}: CheckboxFilterProps) {
  const labelId = useId();
  const listId = useId();
  const [open, setOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [asyncOptions, setAsyncOptions] = useState<string[]>([]);
  const [asyncLoading, setAsyncLoading] = useState(false);
  const [asyncError, setAsyncError] = useState<string | null>(null);
  const asyncCacheKey = `${label.toLowerCase()}:${searchTerm.trim().toLowerCase()}`;

  useEffect(() => {
    if (!asyncSearch || !open) return;

    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const cached = ASYNC_OPTION_CACHE.get(asyncCacheKey);
        if (cached) {
          setAsyncOptions(cached);
          setAsyncError(null);
          setAsyncLoading(false);
          return;
        }
        setAsyncLoading(true);
        setAsyncError(null);
        const nextOptions = await asyncSearch.loadOptions(searchTerm.trim());
        if (!cancelled) {
          ASYNC_OPTION_CACHE.set(asyncCacheKey, nextOptions);
          setAsyncOptions(nextOptions);
        }
      } catch (error) {
        if (!cancelled) {
          setAsyncError(
            errorMessage(error, `Unable to load ${label.toLowerCase()} options.`),
          );
          setAsyncOptions([]);
        }
      } finally {
        if (!cancelled) {
          setAsyncLoading(false);
        }
      }
    }, 150);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [asyncCacheKey, asyncSearch, label, open, searchTerm]);

  const effectiveOptions = asyncSearch ? asyncOptions : options;

  const selectedOptions = useMemo(
    () =>
      asyncSearch
        ? selectedValues
        : effectiveOptions.filter((option) => selectedValues.includes(option)),
    [asyncSearch, effectiveOptions, selectedValues],
  );
  const unselectedOptions = useMemo(
    () => effectiveOptions.filter((option) => !selectedValues.includes(option)),
    [effectiveOptions, selectedValues],
  );

  const selectedLabel = useMemo(() => {
    if (selectedValues.length === 0) return `All ${pluralizeLabel(label)}`;
    if (selectedValues.length === 1) {
      const value = selectedValues[0];
      const displayValue = formatValues ? formatFilterOption(value) : value;
      const { truncated } = truncateText(displayValue);
      return truncated;
    }
    return `${selectedValues.length} selected`;
  }, [label, selectedValues, formatValues]);

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <label
        id={labelId}
        className="text-sm font-medium text-foreground"
      >
        {label}
      </label>

      <Popover
        open={disabled ? false : open}
        onOpenChange={(newOpen) => {
          if (disabled) return;
          setOpen(newOpen);
          // Drop the search term on close so reopening shows the full list
          // instead of a stale pre-filtered one.
          if (!newOpen) setSearchTerm("");
        }}
      >
        <PopoverTrigger asChild>
          <button
            type="button"
            role="combobox"
            aria-expanded={open}
            aria-controls={listId}
            aria-labelledby={labelId}
            aria-haspopup="listbox"
            aria-disabled={disabled}
            disabled={disabled}
            className={cn(
              "flex h-10 w-full items-center justify-between gap-3 rounded-md border border-input bg-background px-3 py-2 text-left text-sm text-foreground transition-colors",
              "hover:bg-accent/40 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
              "disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-background",
            )}
          >
            <span className="truncate">{selectedLabel}</span>
            <ChevronDown
              className={cn(
                "h-4 w-4 text-muted-foreground transition-transform",
                open && "rotate-180",
              )}
              aria-hidden="true"
            />
          </button>
        </PopoverTrigger>
        <PopoverContent
          align="start"
          // Radix popovers render role="dialog"; name it after the filter.
          aria-labelledby={labelId}
          className="w-(--radix-popover-trigger-width) p-0"
>
          <Command shouldFilter={!hideSearch && !asyncSearch}>
            {!hideSearch && (
              <CommandInput
                placeholder={`Search ${pluralize(formatFilterOption(label.toLowerCase()))}...`}
                value={searchTerm}
                onValueChange={setSearchTerm}
              />
            )}
            <CommandList id={listId}>
              <CommandEmpty>
                {asyncLoading
                  ? `Loading ${pluralize(formatFilterOption(label.toLowerCase()))}...`
                  : asyncError
                    ? asyncError
                    : searchTerm.trim()
                  ? `No ${pluralize(formatFilterOption(label.toLowerCase()))} found matching "${searchTerm}"`
                  : "No options available"}
              </CommandEmpty>
              {selectedOptions.length > 0 && (
                <CommandGroup heading={`Selected (${selectedOptions.length})`}>
                  {selectedOptions.map((option) => (
                    <CommandItem
                      key={`selected-${option}`}
                      value={option}
                      onSelect={() => onToggle(option)}
                    >
                      <Check className="mr-2 h-4 w-4 text-primary" aria-hidden="true" />
                      <span className="flex-1">
                        {formatValues ? formatFilterOption(option) : option}
                      </span>
                    </CommandItem>
                  ))}
                </CommandGroup>
              )}
              <CommandGroup heading="Available">
                {unselectedOptions.map((option) => (
                  <CommandItem
                    key={`unselected-${option}`}
                    value={option}
                    onSelect={() => onToggle(option)}
                  >
                    <span className="mr-2 h-4 w-4" aria-hidden="true" />
                    <span className="flex-1">
                      {formatValues ? formatFilterOption(option) : option}
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            </CommandList>
          </Command>
        </PopoverContent>
      </Popover>
    </div>
  );
}

interface CheckboxListProps {
  label: string;
  options: readonly string[];
  selectedValues: string[];
  onToggle: (value: string) => void;
  /** Display text per option; defaults to sentence-cased enum values. */
  formatOption?: (option: string) => string;
  className?: string;
}

/** Short enum facets (status, type, PE…) as visible checkboxes instead of a dropdown. */
export function CheckboxList({
  label,
  options,
  selectedValues,
  onToggle,
  formatOption = formatFilterOption,
  className,
}: CheckboxListProps) {
  return (
    <fieldset className={cn("min-w-0", className)}>
      <legend className="mb-1.5 text-sm font-medium text-foreground">{label}</legend>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {options.map((option) => (
          <label
            key={option}
            className="flex min-h-8 cursor-pointer items-center gap-2 text-sm text-foreground"
          >
            <input
              type="checkbox"
              checked={selectedValues.includes(option)}
              onChange={() => onToggle(option)}
              className="h-4 w-4 rounded border-input accent-primary"
            />
            {formatOption(option)}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
