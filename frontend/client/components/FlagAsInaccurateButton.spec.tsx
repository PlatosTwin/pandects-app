// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FlagAsInaccurateButton } from "./FlagAsInaccurateButton";
import { ApiError } from "@/lib/api/client";
import { DraftOwnerContext } from "@/hooks/use-draft-owner";

const state = vi.hoisted(() => ({
  status: "anonymous",
  user: { id: "first", email: "first@example.com" },
  mobile: false,
  submit: vi.fn(),
  toast: vi.fn(),
  retrySession: vi.fn(),
}));
vi.mock("@/hooks/use-auth", () => ({ useAuth: () => ({ status: state.status, user: state.user, retrySession: state.retrySession }) }));
vi.mock("@/hooks/use-mobile", () => ({ useIsMobile: () => state.mobile }));
vi.mock("@/hooks/use-toast", () => ({ useToast: () => ({ toast: state.toast }) }));
vi.mock("@/lib/auth-api", () => ({ flagAsInaccurate: state.submit }));

const path = "/search?year=2024#section";

const account = 0;
function signIn(id: string) {
  state.user = { id, email: `${id}@example.com` };
}
function report(owner: number, section = "part") {
  return (
    <MemoryRouter initialEntries={[path]}>
      <DraftOwnerContext.Provider value={owner}>
        <FlagAsInaccurateButton source="search_result" agreement_uuid="deal" section_uuid={section} />
      </DraftOwnerContext.Provider>
    </MemoryRouter>
  );
}

function openReport(status: string, mobile: boolean) {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  state.status = status;
  state.mobile = mobile;
  const page = render(report(account));
  const trigger = screen.getByRole("button", { name: "Report an issue" });
  fireEvent.click(trigger);
  return { trigger, page };
}

afterEach(() => {
  cleanup();
  signIn("first");
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe.each([true, false])("report an issue (mobile=%s)", (mobile) => {
  it("discards an unsent report when the account changes", () => {
    const { page } = openReport("authenticated", mobile);
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "personal notes" } });
    signIn("second");
    page.rerender(report(account + 1));
    expect(screen.queryByRole("dialog")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("");
    expect(state.submit).not.toHaveBeenCalled();
  });

  it("offers a session check instead of a blank form while identity is unknown", () => {
    openReport("unavailable", mobile);
    fireEvent.click(screen.getByRole("button", {name: "Retry session check"}));
    expect(state.retrySession).toHaveBeenCalledOnce();
    expect(state.submit).not.toHaveBeenCalled();
  });

  it("says that the report is full when the text reaches the limit", () => {
    openReport("authenticated", mobile);
    const status = screen.getByRole("status");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "a".repeat(1999) } });
    expect(status.textContent).toBe("");
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "a".repeat(2000) } });
    expect(status.textContent).toBe("This field holds 2,000 characters. Longer text is cut.");
  });

  it("lets the reporter sign back in without navigating away from their draft", async () => {
    state.submit.mockRejectedValueOnce(new ApiError({status: 401, message: "Sign in required."}));
    openReport("authenticated", mobile);
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").maxLength).toBe(2000);
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.change(screen.getByRole("textbox"), {target: {value: "My notes"}});
    fireEvent.click(screen.getByRole("button", {name: "Submit"}));
    const link = await screen.findByRole("link", {name: /Sign in again/});
    expect(link.getAttribute("target")).toBe("_blank");
    expect(link.getAttribute("href")).toBe(`/login?next=${encodeURIComponent(path)}`);
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("My notes");
  });

  it("requires sign-in before composing and returns focus on Escape", async () => {
    const { trigger } = openReport("anonymous", mobile);
    const dialog = screen.getByRole("dialog", { name: "Report an issue" });
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.queryByRole("checkbox")).toBeNull();
    const link = screen.getByRole("link", { name: "Sign in to continue" });
    expect(link.getAttribute("href")).toBe(`/login?next=${encodeURIComponent(path)}`);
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

  it("keeps the full report available for an explicit retry when delivery fails", async () => {
    state.submit.mockRejectedValueOnce(new Error("Please try again.")).mockResolvedValueOnce({});
    openReport("authenticated", mobile);
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Request follow-up" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Wrong year" } });
    fireEvent.click(screen.getByRole("button", { name: "Submit" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Please try again.");
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("Wrong year");
    expect(state.submit).toHaveBeenCalledTimes(1);
    expect(state.toast).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(state.submit).toHaveBeenCalledTimes(2);
    expect(state.submit.mock.calls[1]).toEqual(state.submit.mock.calls[0]);
    expect(state.toast).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ title: "Flag submitted" }));
  });

  it("keeps a dismissed draft for the same item until it is sent, and restores focus to the report button", async () => {
    state.submit.mockResolvedValueOnce({});
    const { trigger, page } = openReport("authenticated", mobile);
    const dismiss = () => fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape" });
    const text = () => screen.getByRole<HTMLTextAreaElement>("textbox").value;
    fireEvent.click(screen.getByRole("checkbox", { name: "Incorrect metadata" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Draft" } });
    dismiss();
    await waitFor(() => expect(document.activeElement).toBe(trigger));

    // On phones the button sits in a menu, so it can unmount before the user comes back.
    page.unmount();
    const other = render(report(account, "other"));
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(text()).toBe("");
    other.unmount();
    render(report(account));
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(text()).toBe("Draft");
    expect(screen.getByRole("checkbox", { name: "Incorrect metadata" }).getAttribute("aria-checked")).toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "Submit" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(state.submit).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ message: "Draft" }));
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(text()).toBe("");
  });

  it("never shows one account's draft to the next account, even when the owner number starts again", () => {
    const { page } = openReport("authenticated", mobile);
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "personal notes" } });
    page.unmount();
    // The app-level error screen remounts the session, so the count of owners starts again.
    signIn("second");
    const next = render(report(account));
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("");
    next.unmount();
    // The first account's text is gone, not stored for its next session.
    signIn("first");
    render(report(account));
    fireEvent.click(screen.getByRole("button", { name: "Report an issue" }));
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toBe("");
  });
});
