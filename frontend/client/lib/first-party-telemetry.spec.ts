// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";

beforeEach(() => vi.resetModules());
afterEach(() => vi.unstubAllGlobals());

it.each([
  ["/verify-email?user_id=u1&code=secret&org_id=o1", "/verify-email"],
  ["/reset-password/confirm?user_id=u1&code=secret", "/reset-password/confirm"],
  ["/search?q=fee&token=secret", "/search?q=fee"],
])("removes private values from a referrer on this site: %s", async (from, sent) => {
  const { origin } = window.location;
  expect(await recordedReferrer(origin + from)).toBe(origin + sent);
});

it.each(["https://example.com/a?code=1", "http://localhost.example.com/a?code=1"])(
  "leaves the referrer of another site as it is: %s",
  async (referrer) => expect(await recordedReferrer(referrer)).toBe(referrer),
);

async function recordedReferrer(referrer: string) {
  const fetch = vi.fn(async (_url: string, _init: { body: string }) => new Response());
  vi.stubGlobal("fetch", fetch);
  vi.spyOn(document, "referrer", "get").mockReturnValue(referrer);
  const { recordFirstPartyPageView } = await import("./first-party-telemetry");
  recordFirstPartyPageView("/about");
  return JSON.parse(fetch.mock.calls[0][1].body).referrer;
}
