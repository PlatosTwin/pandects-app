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
import { defaultFilter } from "cmdk";
import { errorMessage } from "@/lib/api/client";
import { typedText } from "@/lib/normalized-matches";

const NO_OPTIONS: string[] = [];

/** People type "Latham and Watkins LLP" or "O'Melveny" for a firm that the list prints another way. */
const plainName = (name: string) => typedText(name).replace(/\band\b/gi, "&");
/** The list leaves out most of these. */
const FIRM_ENDING =
  /[\s,]+(?:\((?:us|uk)\)|(?:p\.?|l\.?)?l\.?l\.?[pc]|p\.?[ac]|plc|ltd|(?:a )?professional(?: (?:law )?[ac][a-z]*)?)\.?$/i;
/** A name can have two, as in "DLA Piper LLP (US)". */
const withoutEndings = (name: string) =>
  name.trimEnd().replace(FIRM_ENDING, "").replace(FIRM_ENDING, "");
const filterOptions: typeof defaultFilter = (option, query) =>
  defaultFilter(plainName(option), withoutEndings(plainName(query)));

/**
 * Tells assistive technology which option Enter would select. cmdk reads the
 * highlighted option before the page shows it, so its own
 * `aria-activedescendant` is empty or one option behind until an arrow key.
 */
function exposeHighlightedOption(root: HTMLDivElement | null) {
  if (!root) return;
  const sync = () => {
    const input = root.querySelector("[cmdk-input]");
    const id = root.querySelector('[cmdk-item][aria-selected="true"]')?.id ?? null;
    if (!input || input.getAttribute("aria-activedescendant") === id) return;
    if (id === null) input.removeAttribute("aria-activedescendant");
    else input.setAttribute("aria-activedescendant", id);
  };
  const observer = new MutationObserver(sync);
  observer.observe(root, {
    subtree: true, childList: true, attributeFilter: ["aria-selected", "aria-activedescendant"],
  });
  sync();
  return () => observer.disconnect();
}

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
  const triggerId = useId();
  const valueId = useId();
  const [open, setOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const query = searchTerm.trim();
  const loadOptions = asyncSearch?.loadOptions;
  const [suggestions, setSuggestions] = useState<{
    query: string;
    options: string[];
    error?: string;
  } | null>(null);

  useEffect(() => {
    if (!loadOptions || !open) return;

    let cancelled = false;
    const timer = window.setTimeout(async () => {
      try {
        const nextOptions = await loadOptions(query);
        if (!cancelled) setSuggestions({ query, options: nextOptions });
      } catch (error) {
        if (!cancelled) {
          setSuggestions({
            query,
            options: [],
            error: errorMessage(error, `Unable to load ${label.toLowerCase()} options.`),
          });
        }
      }
    }, 150);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query, loadOptions, label, open]);

  // Enter selects the first visible item. Never leave an older query's
  // suggestions or unrelated selections active while new names load.
  const current = suggestions?.query === query ? suggestions : null;
  const asyncLoading = Boolean(loadOptions && !current);
  const asyncError = current?.error;
  const effectiveOptions = loadOptions ? current?.options ?? NO_OPTIONS : options;

  const selectedOptions = useMemo(
    () =>
      loadOptions && !query
        ? selectedValues
        : effectiveOptions.filter((option) => selectedValues.includes(option)),
    [loadOptions, query, effectiveOptions, selectedValues],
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
        htmlFor={triggerId}
        className="text-[13px] font-medium text-muted-foreground"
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
            id={triggerId}
            aria-describedby={valueId}
            aria-disabled={disabled}
            disabled={disabled}
            className={cn(
              "flex h-10 w-full items-center justify-between gap-3 rounded-md border border-input bg-background px-3 py-2 text-left text-sm text-foreground transition-colors",
              "hover:bg-accent/40 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
              "disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-background",
            )}
          >
            <span id={valueId} className="truncate">{selectedLabel}</span>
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
          <Command
            ref={exposeHighlightedOption}
            label={`Search ${label}`}
            className="max-h-(--radix-popover-content-available-height)"
            shouldFilter={!hideSearch && !asyncSearch}
            filter={filterOptions}
          >
            {!hideSearch && (
              <CommandInput
                placeholder={`Search ${pluralize(formatFilterOption(label.toLowerCase()))}...`}
                value={searchTerm}
                onValueChange={setSearchTerm}
              />
            )}
            <CommandList>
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
      <legend className="mb-1.5 text-[13px] font-medium text-muted-foreground">{label}</legend>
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
