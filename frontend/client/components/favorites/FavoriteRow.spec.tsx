// @vitest-environment jsdom
import { useState } from "react";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api/client";
import { bulkUpdateFavoriteTags, patchFavorite, type FavoriteTag } from "@/lib/favorites-api";
import { keys } from "@/lib/query-keys";
import { FavoriteRow } from "./FavoriteRow";

const review: FavoriteTag = { id: "r", name: "Review", color: "amber" };
const compare: FavoriteTag = { id: "c", name: "Compare", color: "blue" };
const toast = vi.fn();
const noteDrafts = { items: new Map(), listeners: new Set() };
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast }) }));
vi.mock("@/hooks/use-taxonomy", () => ({ useTaxonomy: () => ({}) }));
vi.mock("@/contexts/FavoritesContext", () => ({
  useFavorites: () => ({
    tags: [review, compare], tagCatalog: { status: "success" }, ensureTagsLoaded: vi.fn(), noteDrafts,
  }),
}));
vi.mock("@/lib/favorites-api", async (original) => ({
  ...(await original<typeof import("@/lib/favorites-api")>()),
  bulkUpdateFavoriteTags: vi.fn(),
  patchFavorite: vi.fn(),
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
  onlineManager.setOnline(true);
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

function show(initial: FavoriteTag[] = [], note: string | null = null) {
  function Row() {
    const [tags, setTags] = useState(initial);
    return (
      <FavoriteRow
        userId="reader"
        fav={{
          id: "f", item_type: "agreement", item_uuid: "a", project_id: "p", project_ids: ["p"],
          agreement_uuid: null, tags, note, context: null, created_at: null, updated_at: null,
        }}
        agreement={null} sectionDetails={null} selected={false}
        onSelectChange={vi.fn()} onTagDeleted={vi.fn()}
        onTagsChanged={(_, saved) => setTags(saved)}
      />
    );
  }
  const client = new QueryClient();
  render(<QueryClientProvider client={client}><Row /></QueryClientProvider>);
  return client;
}

const click = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));
const expectSaved = () => waitFor(() => {
  expect(screen.getByRole("button", { name: /^Remove favorite/ })).toHaveProperty("disabled", false);
});

it("keeps an unsaved note when filtering hides the favorite and clears it on cancel", () => {
  show();
  click(/^Add a note/);
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Review dates" } });
  cleanup();
  show();
  expect(screen.getByRole("textbox")).toHaveProperty("value", "Review dates");
  click("Cancel");
  cleanup();
  show();
  expect(screen.queryByRole("textbox")).toBeNull();
});

it("says why the server refused a note, and keeps the text", async () => {
  const message = "Note must be at most 10,000 characters.";
  vi.mocked(patchFavorite).mockRejectedValue(new ApiError({ message, status: 400, serverMessage: message }));
  show();
  click(/^Add a note/);
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Too long" } });
  click("Save");
  expect((await screen.findByRole("alert")).textContent).toBe(`Couldn’t save the note. ${message}`);
  expect(screen.getByRole("textbox")).toHaveProperty("value", "Too long");
});

it("lets a screen reader read the note, and tells a row with a note from one without", () => {
  show([], "Compare the escrow terms");
  const edit = screen.getByRole("button", { name: /^Edit note/ });
  const text = screen.getByText("Compare the escrow terms");
  // An aria-label replaces the content of its button, so the note is outside.
  expect(edit.contains(text)).toBe(false);
  expect(text.textContent).toBe("Note. Compare the escrow terms");
  cleanup();
  show();
  expect(screen.queryByRole("button", { name: /^Edit note/ })).toBeNull();
  expect(screen.getByRole("button", { name: /^Add a note/ })).toBeTruthy();
});

it("queues rapid tag additions and a subsequent removal in click order", async () => {
  const first = deferEdit();
  const second = deferEdit();
  api.mockResolvedValueOnce(response([compare], "remove"));
  show();
  click(/^Add tags/);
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

it("rolls back an offline tag change without waiting for a reconnect", async () => {
  api.mockRejectedValueOnce(new Error("offline"));
  show([review]);
  onlineManager.setOnline(false);
  click("Remove tag Review");
  await expectSaved();
  expect(toast).toHaveBeenCalledWith(expect.objectContaining({ variant: "destructive" }));
  expect(screen.getByLabelText("Remove tag Review")).toBeTruthy();
});

it("cancels stale tag refreshes without interrupting first loads or another account", async () => {
  const client = show([review]);
  const list = keys.favorites.list("reader");
  const initial = keys.favorites.byType("reader", "agreement");
  const other = keys.favorites.list("other");
  const rows = [{ id: "f", tags: [review] }];
  client.setQueryData(list, rows);
  client.setQueryData(other, rows);
  let finish!: () => void;
  const pending = new Promise<void>(resolve => { finish = resolve; });
  const canceled = vi.fn();
  const reads = [list, initial, other].map(queryKey => client.prefetchQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      signal.addEventListener("abort", () => canceled(queryKey));
      await pending;
      return rows;
    },
  }));
  api.mockResolvedValueOnce(response([], "remove"));
  click("Remove tag Review");
  await expectSaved();
  finish();
  await Promise.all(reads);
  expect(canceled).toHaveBeenCalledExactlyOnceWith(list);
  expect(client.getQueryData(list)).toEqual([{ id: "f", tags: [] }]);
  expect(client.getQueryData(initial)).toEqual(rows);
  expect(screen.queryByLabelText("Remove tag Review")).toBeNull();
});

it("moves focus from a removed tag to the next tag, then to Add tags", async () => {
  api.mockResolvedValueOnce(response([compare], "remove")).mockResolvedValueOnce(response([], "remove"));
  show([review, compare]);
  screen.getByLabelText("Remove tag Review").focus();
  click("Remove tag Review");
  await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText("Remove tag Compare")));
  click("Remove tag Compare");
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name: /^Add tags/ })));
});
