// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FlagAsInaccurateButton } from "./FlagAsInaccurateButton";

const state = vi.hoisted(() => ({
  status: "anonymous",
  mobile: false,
  submit: vi.fn(),
  toast: vi.fn(),
}));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: state.status }) }));
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => state.mobile }));
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast: state.toast }) }));
vi.mock("@/lib/auth-api", () => ({ flagAsInaccurate: state.submit }));

const path = "/search?year=2024#section";

function openReport(status: string, mobile: boolean) {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  state.status = status;
  state.mobile = mobile;
  render(
    <MemoryRouter initialEntries={[path]}>
      <FlagAsInaccurateButton source="search_result" agreement_uuid="deal" section_uuid="part" />
    </MemoryRouter>,
  );
  const trigger = screen.getByRole("button", { name: "Report an issue" });
  fireEvent.click(trigger);
  return trigger;
}

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe.each([true, false])("report an issue (mobile=%s)", (mobile) => {
  it("requires sign-in before composing and returns focus on Escape", async () => {
    const trigger = openReport("anonymous", mobile);
    const dialog = screen.getByRole("dialog", { name: "Report an issue" });
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.queryByRole("checkbox")).toBeNull();
    const link = screen.getByRole("link", { name: "Sign in to continue" });
    expect(link.getAttribute("href")).toBe(`/account?next=${encodeURIComponent(path)}`);
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(trigger));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(state.submit).not.toHaveBeenCalled();
  });

  it("submits the selected issues and section context only after sign-in", async () => {
    openReport("authenticated", mobile);
    const submit = screen.getByRole("button", { name: "Submit" });
    expect(submit.hasAttribute("disabled")).toBe(true);
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Request follow-up" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "  Check the year.  " } });
    fireEvent.click(submit);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(state.submit).toHaveBeenCalledExactlyOnceWith({
      source: "search_result",
      agreement_uuid: "deal",
      section_uuid: "part",
      issue_types: ["Incorrect metadata"],
      request_follow_up: true,
      message: "Check the year.",
    });
  });

  it("clears a dismissed draft and restores focus to the report button", async () => {
    const trigger = openReport("authenticated", mobile);
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Draft" } });
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(trigger));
    fireEvent.click(trigger);
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("");
    expect(screen.getByRole("button", { name: "Submit" }).hasAttribute("disabled")).toBe(true);
    expect(state.submit).not.toHaveBeenCalled();
  });
});
