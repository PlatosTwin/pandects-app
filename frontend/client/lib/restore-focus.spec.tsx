// @vitest-environment jsdom
import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";

import { returnFocusTo, returnFocusToNeighbor } from "./restore-focus";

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
