// @vitest-environment jsdom
import { useState, type ReactElement } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { restoreFocus } from "@/lib/restore-focus";

import { AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogTitle } from "./alert-dialog";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "./dialog";
import { Sheet, SheetContent, SheetTitle } from "./sheet";

afterEach(cleanup);

type Props = { open: boolean; onOpenChange: (open: boolean) => void; onCloseAutoFocus?: (event: Event) => void };
const KINDS: Record<string, (props: Props) => ReactElement> = {
  dialog: ({ onCloseAutoFocus, ...root }) => (
    <Dialog {...root}>
      <DialogContent aria-describedby={undefined} onCloseAutoFocus={onCloseAutoFocus}>
        <DialogTitle>Title</DialogTitle>
        {/* React focuses this field before Radix looks at what had focus. */}
        <input aria-label="Name" autoFocus />
      </DialogContent>
    </Dialog>
  ),
  "alert dialog": ({ onCloseAutoFocus, ...root }) => (
    <AlertDialog {...root}>
      <AlertDialogContent onCloseAutoFocus={onCloseAutoFocus}>
        <AlertDialogTitle>Title</AlertDialogTitle>
        <AlertDialogDescription>Text</AlertDialogDescription>
        <AlertDialogCancel>Cancel</AlertDialogCancel>
      </AlertDialogContent>
    </AlertDialog>
  ),
  sheet: ({ onCloseAutoFocus, ...root }) => (
    <Sheet {...root}>
      <SheetContent aria-describedby={undefined} onCloseAutoFocus={onCloseAutoFocus}>
        <SheetTitle>Title</SheetTitle>
      </SheetContent>
    </Sheet>
  ),
};

function show(kind: string, onCloseAutoFocus?: (event: Event) => void) {
  const Kind = KINDS[kind];
  function Page() {
    const [open, setOpen] = useState(false);
    return (
      <>
        <button onClick={() => setOpen(true)}>Open</button>
        <button>Other</button>
        <Kind open={open} onOpenChange={setOpen} onCloseAutoFocus={onCloseAutoFocus} />
      </>
    );
  }
  render(<Page />);
  const opener = screen.getByText("Open");
  opener.focus();
  fireEvent.click(opener);
  const content = screen.getByText("Title").closest("[role=dialog], [role=alertdialog]")!;
  expect(content.contains(document.activeElement)).toBe(true);
  return { opener, close: () => fireEvent.keyDown(document.activeElement!, { key: "Escape" }) };
}

it.each(Object.keys(KINDS))("returns focus from a %s that has no trigger", async (kind) => {
  const { opener, close } = show(kind);
  close();
  await waitFor(() => expect(document.activeElement).toBe(opener));
});

it.each(Object.keys(KINDS))("lets the caller of a %s place focus", async (kind) => {
  const { close } = show(kind, (event) => {
    event.preventDefault();
    screen.getByText("Other").focus();
  });
  close();
  await waitFor(() => expect(document.activeElement).toBe(screen.getByText("Other")));
});

it("leaves focus to the caller's fallback when the opener cannot hold it", async () => {
  const { opener, close } = show("alert dialog", () => restoreFocus(() => screen.getByText("Other")));
  (opener as HTMLButtonElement).disabled = true;
  close();
  await waitFor(() => expect(document.activeElement).toBe(screen.getByText("Other")));
});

it("prefers the dialog's own trigger, because Safari does not focus a clicked button", async () => {
  render(
    <>
      <button>Earlier</button>
      <Dialog>
        <DialogTrigger>Trigger</DialogTrigger>
        <DialogContent aria-describedby={undefined}><DialogTitle>Title</DialogTitle></DialogContent>
      </Dialog>
    </>,
  );
  screen.getByText("Earlier").focus();
  fireEvent.click(screen.getByText("Trigger"));
  fireEvent.keyDown(document.activeElement!, { key: "Escape" });
  await waitFor(() => expect(document.activeElement).toBe(screen.getByText("Trigger")));
});

it.each(Object.keys(KINDS))("does not focus the opener when the caller of a %s prevents the default", async (kind) => {
  const onCloseAutoFocus = vi.fn((event: Event) => event.preventDefault());
  const { opener, close } = show(kind, onCloseAutoFocus);
  const focus = vi.spyOn(opener, "focus");
  close();
  await waitFor(() => expect(onCloseAutoFocus).toHaveBeenCalled());
  await new Promise((resolve) => setTimeout(resolve, 5));
  expect(focus).not.toHaveBeenCalled();
  expect(document.activeElement).toBe(document.body);
});
