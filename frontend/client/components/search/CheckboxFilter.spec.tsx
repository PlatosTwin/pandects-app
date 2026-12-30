// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { CheckboxFilter } from "./CheckboxFilter";

const FIRMS = [
  "Cooley LLP", "Latham & Watkins LLP", "Wachtell, Lipton, Rosen & Katz", "White & Case LLP", "Wilson Sonsini Goodrich & Rosati",
];

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: vi.fn() });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
});

const announced = () => {
  const id = screen.getByRole("combobox").getAttribute("aria-activedescendant");
  return id && document.getElementById(id)?.textContent;
};

async function openFilter(props: Partial<Parameters<typeof CheckboxFilter>[0]> = {}) {
  const onToggle = vi.fn();
  render(<CheckboxFilter label="Target counsel" options={FIRMS} selectedValues={[]} onToggle={onToggle} {...props} />);
  fireEvent.click(screen.getByRole("button", { name: "Target counsel" }));
  return { input: await screen.findByRole("combobox"), onToggle };
}

it("announces the option that Enter selects, from the first letter on", async () => {
  const { input, onToggle } = await openFilter();
  await waitFor(() => expect(announced()).toBe("Cooley LLP"));
  for (const [query, firm] of [["w", FIRMS[2]], ["wa", FIRMS[2]], ["wat", FIRMS[1]], ["watk", FIRMS[1]]]) {
    fireEvent.change(input, { target: { value: query } });
    await waitFor(() => expect(announced()).toBe(firm));
  }
  fireEvent.keyDown(input, { key: "Enter" });
  expect(onToggle).toHaveBeenCalledExactlyOnceWith(FIRMS[1]);
  fireEvent.change(input, { target: { value: "zzz" } });
  await waitFor(() => expect(announced()).toBeNull());
});

it("announces the first name that loads from the server", async () => {
  const { input } = await openFilter({ options: [], asyncSearch: { loadOptions: async (query) => [`${query} Corp`, "Other"] } });
  fireEvent.change(input, { target: { value: "Acme" } });
  await waitFor(() => expect(announced()).toBe("Acme Corp"));
});
