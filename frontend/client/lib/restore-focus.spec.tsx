// @vitest-environment jsdom
import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";

import { restoreFocus, returnFocusTo, returnFocusToNeighbor } from "./restore-focus";

afterEach(cleanup);

function Tags({ names }: { names: string[] }) {
  const [shown, setShown] = useState(names);
  return (
    <div>
      <button>Edit</button>
      {shown.map((name) => (
        <span key={name}>
          <button ref={returnFocusToNeighbor} onClick={() => setShown(shown.filter((other) => other !== name))}>{name}</button>
        </span>
      ))}
    </div>
  );
}

const use = (name: string) => {
  const button = screen.getByRole("button", { name });
  button.focus();
  fireEvent.click(button);
};
const expectFocus = (name: string) =>
  waitFor(() => expect(document.activeElement).toBe(screen.getByRole("button", { name })));

it("moves from a removed button to the next one, then to the last one left", async () => {
  render(<Tags names={["A", "B", "C"]} />);
  use("B");
  await expectFocus("C");
  use("C");
  await expectFocus("A");
  use("A");
  await expectFocus("Edit");
});

const toTarget = returnFocusTo(() => screen.getByText("Target"));
function Bar({ shown }: { shown: boolean }) {
  return <>{shown && <div ref={toTarget}><button>Inside</button></div>}<button>Target</button><button>Elsewhere</button></>;
}

it("moves focus only when the removed part held it", async () => {
  const { rerender } = render(<Bar shown />);
  screen.getByText("Elsewhere").focus();
  rerender(<Bar shown={false} />);
  await new Promise((resolve) => setTimeout(resolve, 5));
  expect(document.activeElement).toBe(screen.getByText("Elsewhere"));

  rerender(<Bar shown />);
  screen.getByText("Inside").focus();
  rerender(<Bar shown={false} />);
  await waitFor(() => expect(document.activeElement).toBe(screen.getByText("Target")));
});

it("does not pull focus out of a dialog that holds it on its own box", async () => {
  render(
    <>
      <button>Outside</button>
      <Sheet open>
        <SheetContent aria-describedby={undefined} onOpenAutoFocus={(event) => event.preventDefault()}>
          <SheetTitle>Title</SheetTitle>
        </SheetContent>
      </Sheet>
    </>,
  );
  const dialog = screen.getByRole("dialog");
  dialog.focus();
  const outside = screen.getByText("Outside");
  const focus = vi.spyOn(outside, "focus");
  restoreFocus(() => outside);
  await new Promise((resolve) => setTimeout(resolve, 5));
  expect(focus).not.toHaveBeenCalled();
  expect(document.activeElement).toBe(dialog);
});

it("leaves focus on a control of the dialog that holds the target", async () => {
  render(<div role="dialog" aria-label="Filters" tabIndex={-1}><button>Target</button><button>Elsewhere</button></div>);
  screen.getByText("Elsewhere").focus();
  restoreFocus(() => screen.getByText("Target"));
  await new Promise((resolve) => setTimeout(resolve, 5));
  expect(document.activeElement).toBe(screen.getByText("Elsewhere"));
});
