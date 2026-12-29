// @vitest-environment jsdom
import { useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, expect, it, vi } from "vitest";
import { bulkUpdateFavoriteTags, type FavoriteTag } from "@/lib/favorites-api";
import { FavoriteRow } from "./FavoriteRow";

const review: FavoriteTag = { id: "r", name: "Review", color: "amber" };
const compare: FavoriteTag = { id: "c", name: "Compare", color: "blue" };
const toast = vi.fn();
const noteDrafts = { items: new Map(), listeners: new Set() };
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast }) }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({}) }));
vi.mock("@/contexts/FavoritesContext", () => ({
  useFavorites: () => ({ tags: [review, compare], ensureTagsLoaded: vi.fn(), noteDrafts }),
}));
vi.mock("@/lib/favorites-api", async (original) => ({
  ...(await original<typeof import("@/lib/favorites-api")>()),
  bulkUpdateFavoriteTags: vi.fn(),
}));

beforeAll(() => {
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});
afterEach(() => {
  cleanup();
  noteDrafts.items.clear();
  vi.resetAllMocks();
});

const api = vi.mocked(bulkUpdateFavoriteTags);
type Result = Awaited<ReturnType<typeof api>>;

function response(tags: FavoriteTag[], action = "add"): Result {
  return { action, favorite_ids: ["f"], tag_ids: tags.map(t => t.id), updated: 1, tags_by_favorite: { f: tags } };
}

function deferEdit() {
  let resolve!: (data: Result) => void;
  let reject!: (error: Error) => void;
  api.mockReturnValueOnce(new Promise<Result>((done, fail) => { resolve = done; reject = fail; }));
  return { resolve, reject };
}

function show(initial: FavoriteTag[] = []) {
  function Row() {
    const [tags, setTags] = useState(initial);
    return (
      <FavoriteRow
        userId="reader"
        fav={{
          id: "f", item_type: "agreement", item_uuid: "a", project_id: "p", project_ids: ["p"],
          agreement_uuid: null, tags, note: null, context: null, created_at: null, updated_at: null,
        }}
        agreement={null} sectionDetails={null} selected={false}
        onSelectChange={vi.fn()} onRemoved={vi.fn()} onTagDeleted={vi.fn()}
        onTagsChanged={(_, saved) => setTags(saved)}
      />
    );
  }
  render(<QueryClientProvider client={new QueryClient()}><Row /></QueryClientProvider>);
}

const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }));
const expectSaved = () => waitFor(() => {
  expect(screen.getByRole("button", { name: "Remove favorite" })).toHaveProperty("disabled", false);
});

it("keeps an unsaved note when filtering hides the favorite and clears it on cancel", () => {
  show();
  click("Edit note");
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Review dates" } });
  cleanup();
  show();
  expect(screen.getByRole("textbox")).toHaveProperty("value", "Review dates");
  click("Cancel");
  cleanup();
  show();
  expect(screen.queryByRole("textbox")).toBeNull();
});

it("queues rapid tag additions and a subsequent removal in click order", async () => {
  const first = deferEdit();
  const second = deferEdit();
  api.mockResolvedValueOnce(response([compare], "remove"));
  show();
  click("Add tags");
  click("Review");
  click("Compare");
  expect(screen.getByRole("button", { name: "Review", pressed: true })).toBeTruthy();
  click("Done");
  click("Remove tag Review");
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
  expect(api).toHaveBeenCalledWith(["f"], ["r"], "add");
  await act(async () => first.resolve(response([review])));
  await waitFor(() => expect(api).toHaveBeenCalledTimes(2));
  expect(api).toHaveBeenLastCalledWith(["f"], ["c"], "add");
  expect(screen.queryByLabelText("Remove tag Review")).toBeNull();
  await act(async () => second.resolve(response([review, compare])));
  await expectSaved();
  expect(api).toHaveBeenLastCalledWith(["f"], ["r"], "remove");
  expect(screen.getByLabelText("Remove tag Compare")).toBeTruthy();
  expect(screen.queryByLabelText("Remove tag Review")).toBeNull();
});

it("rolls back only the failed removal and still applies the next one", async () => {
  const first = deferEdit();
  api.mockResolvedValueOnce(response([review], "remove"));
  show([review, compare]);
  click("Remove tag Review");
  click("Remove tag Compare");
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
  await act(async () => first.reject(new Error("offline")));
  await expectSaved();
  expect(api.mock.calls).toEqual([[["f"], ["r"], "remove"], [["f"], ["c"], "remove"]]);
  expect(toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" }));
  expect(screen.getByLabelText("Remove tag Review")).toBeTruthy();
  expect(screen.queryByLabelText("Remove tag Compare")).toBeNull();
});
