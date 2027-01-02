// Runs the built site in the nginx image, as the Dockerfile sets it up, with a
// small stand-in for the API. Unit tests cannot tell if nginx accepts the
// config, or if its JavaScript engine can run nginx/pages.ts. Needs Docker.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import https from "node:https";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const UUID = "0fda38e0-7c88-50ad-ae06-b69ce29d868e";
const THIN = UUID.replace("0f", "1f");
const deal = {
  agreement_uuid: UUID, target: "Target <One>, Inc.", acquirer: "Acquirer $& LP; Second LLC",
  filing_date: "2023-09-21", announce_date: null, deal_type: "merger", transaction_price_total: 2.8e10,
  indexable: true, modified_date: "2026-11-01",
};
const page = {
  ...deal, url: "https://www.sec.gov/x.htm", counsel: { target: ["Firm A"], acquirer: [] }, opening: ["Opening words."],
  outline: [{ title: "ARTICLE I", sections: [{ section_uuid: null, title: "1.1 Merger" }] }], related: [],
};
const COLLECTED = UUID.replace("0f", "4f");
let down = false;
let loading = false;
const requests = [];

const dockerfile = fs.readFileSync(path.join(root, "Dockerfile"), "utf8");
const image = dockerfile.match(/^FROM (nginx:\S+)$/m)[1];
const docker = (...args) => execFileSync("docker", args, { encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] }).trim();
// The address of this computer, as the container sees it.
const address = process.platform === "linux"
  ? docker("network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}")
  : docker("run", "--rm", "--entrypoint", "getent", image, "ahostsv4", "host.docker.internal").split(/\s/)[0];

// A chain as long as the live API's. nginx checks it, and refuses a chain
// that is longer than the config allows.
const certs = fs.mkdtempSync(path.join(os.tmpdir(), "nginx-pages-"));
fs.mkdirSync(path.join(certs, "data"));
fs.writeFileSync(path.join(certs, `data/${COLLECTED}.json`), JSON.stringify({ ...page, agreement_uuid: COLLECTED }));
const openssl = (...args) => execFileSync("openssl", args, { cwd: certs, stdio: "pipe" });
openssl("req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes", "-days", "2",
  "-subj", "/CN=root", "-keyout", "0.key", "-out", "0.crt", "-addext", "basicConstraints=critical,CA:TRUE");
for (let level = 1; level <= 5; level += 1) {
  const leaf = level === 5;
  fs.writeFileSync(path.join(certs, "ext"), leaf ? `subjectAltName=IP:${address}` : "basicConstraints=critical,CA:TRUE");
  openssl("req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
    "-subj", `/CN=${leaf ? "api" : `ca${level}`}`, "-keyout", `${level}.key`, "-out", "csr");
  openssl("x509", "-req", "-in", "csr", "-CA", `${level - 1}.crt`, "-CAkey", `${level - 1}.key`,
    "-set_serial", String(level), "-days", "2", "-extfile", "ext", "-out", `${level}.crt`);
}
const pem = (name) => fs.readFileSync(path.join(certs, name), "utf8");
const tls = { key: pem("5.key"), cert: [5, 4, 3, 2, 1].map((level) => pem(`${level}.crt`)).join("") };

const api = https.createServer(tls, (request, response) => {
  requests.push(request);
  const { pathname, search } = new URL(request.url, "http://api");
  const body = {
    "/v1/agreement-pages": { years: [{ year: 2023, count: 1 }] },
    "/v1/agreement-pages?year=2023": { years: [{ year: 2023, count: 1 }], year: 2023, results: [deal] },
    [`/v1/agreement-pages/${UUID}`]: page,
    [`/v1/agreement-pages/${THIN}`]: { ...page, agreement_uuid: THIN, indexable: false },
  }[pathname + search];
  response.writeHead(down ? 500 : body ? 200 : 404, {
    "Content-Type": "application/json",
    Vary: "Origin",
    ...(!loading && { "X-Pandects-Dump-Hash": "r1" }),
    ...(body && !down && { "Cache-Control": "public, max-age=1" }),
  });
  response.end(JSON.stringify(body ?? {}));
});
await new Promise((resolve) => api.listen(0, "0.0.0.0", resolve));

const setup = dockerfile.match(/^RUN (sed .*nginx\.conf)$/m)[1];
const mounts = {
  "dist/spa": "/usr/share/nginx/html",
  "nginx.conf": "/etc/nginx/conf.d/default.conf",
  "dist/nginx/pages.js": "/etc/nginx/njs/pages.js",
  "nginx/pages-api.conf.template": "/etc/nginx/templates/pages-api.conf.template",
};

const container = docker(
  "run", "-d", "-p", "127.0.0.1::80",
  ...Object.entries(mounts).flatMap(([from, to]) => ["-v", `${path.join(root, from)}:${to}:ro`]),
  "-e", "NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1",
  "-v", `${path.join(certs, "0.crt")}:/etc/ssl/certs/ca-certificates.crt:ro`,
  "-v", `${path.join(certs, "data")}:/srv/agreement-pages:ro`,
  "-e", `PAGES_API_ORIGIN=https://${address}:${api.address().port}`,
  "--entrypoint", "sh", image, "-c", `${setup} && exec /docker-entrypoint.sh nginx -g 'daemon off;'`,
);
try {
  const origin = `http://${docker("port", container, "80").split("\n")[0]}`;
  for (let tries = 0; ; tries += 1) {
    try {
      await fetch(`${origin}/robots.txt`);
      break;
    } catch (error) {
      if (tries === 50) throw error;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
  }
  const get = async (pathname) => {
    const response = await fetch(origin + pathname, {
      headers: { Cookie: "session=secret", Authorization: "Bearer secret", "Fly-Client-IP": "192.0.2.1" },
    });
    return { status: response.status, robots: response.headers.get("x-robots-tag"), headers: response.headers, text: await response.text() };
  };

  // Fly and Cloudflare add a Via header, and nginx must still compress.
  const proxied = await fetch(`${origin}/openapi.yaml`, { headers: { Via: "1.1 fly.io" } });
  assert.equal(proxied.headers.get("content-encoding"), "gzip");

  // A page from the image needs no API.
  const collected = await get(`/agreements/${COLLECTED}`);
  assert.equal(collected.status, 200);
  assert.ok(collected.text.includes(`data-path="/agreements/${COLLECTED}"`));
  assert.equal(requests.length, 0);

  const served = await get(`/agreements/${UUID}?focusSectionUuid=x`);
  assert.equal(served.status, 200);
  assert.equal(served.robots, null);
  assert.match(served.headers.get("content-security-policy"), /nonce-/);
  assert.equal(served.headers.get("cache-control"), "no-cache");
  assert.ok(served.text.includes("<title>Target &lt;One&gt; / Acquirer $&amp; and others merger agreement (2023) | Pandects</title>"));
  assert.ok(served.text.includes(`rel="canonical" href="https://pandects.org/agreements/${UUID}"`));
  assert.ok(served.text.includes('name="robots" content="index,follow'));
  assert.ok(served.text.includes("Opening words.") && served.text.includes("1.1 Merger") && served.text.includes("Firm A"));
  assert.ok(requests.length > 0 && requests.every(({ headers }) => !headers.cookie && !headers.authorization),
    "The visitor's credentials reached the API");

  const thin = await get(`/agreements/${THIN}`);
  assert.deepEqual([thin.status, thin.robots], [200, "noindex, follow"]);
  assert.ok(thin.text.includes('name="robots" content="noindex,follow"'));

  for (const missing of [`/agreements/${UUID.replace("0f", "2f")}`, "/agreements/nope", "/agreements/year/1999", "/agreements/year/x"]) {
    const { status, robots, text } = await get(missing);
    assert.deepEqual([status, robots], [404, "noindex, follow"], missing);
    assert.ok(text.includes('<div id="root"></div>'), missing);
  }

  const year = await get("/agreements/year/2023");
  assert.equal(year.status, 200);
  assert.ok(year.text.includes(`href="/agreements/${UUID}"`));
  const index = await get("/sitemap-agreements.xml");
  assert.match(index.headers.get("content-type"), /^text\/xml/);
  assert.ok(index.text.includes("<loc>https://pandects.org/sitemap-agreements-2023.xml</loc>"));
  assert.ok((await get("/sitemap-agreements-2023.xml")).text.includes(`<loc>https://pandects.org/agreements/${UUID}</loc><lastmod>`));
  assert.equal((await get("/sitemap-agreements-1999.xml")).status, 404);
  assert.equal((await get("/_pages/agreement-pages")).status, 404);

  // While the API's database loads, a good page must not look deleted.
  loading = true;
  const early = await get(`/agreements/${UUID.replace("0f", "5f")}`);
  assert.deepEqual([early.status, early.robots], [503, null]);
  loading = false;
  // That answer is not kept: nginx asks again as soon as the API is ready.
  const ready = await get(`/agreements/${UUID.replace("0f", "5f")}`);
  assert.notEqual(ready.status, 503);

  // One visitor cannot use up the server.
  const lists = await Promise.all(Array.from({ length: 80 }, () => get("/agreements/year/2023")));
  const refused = lists.find(({ status }) => status === 429);
  assert.ok(refused && lists.some(({ status }) => status === 200), "No limit on year pages");
  assert.ok(refused.text.includes('<div id="root"></div>'), "A refused visitor does not get the app");
  assert.ok(refused.headers.get("content-security-policy"), "A refused visitor gets no security headers");
  assert.equal(refused.headers.get("retry-after"), "60");
  assert.equal(lists.find(({ status }) => status === 200).headers.get("retry-after"), null);
  // Cloudflare names its visitors. Anyone else's Cloudflare header is ignored.
  const burst = (address, length = 80, page = "/agreements/year/2023") => Promise.all(Array.from({ length }, async (_, index) => (await fetch(`${origin}${page}`, {
    headers: { "Fly-Client-IP": address, "CF-Connecting-IP": `198.51.100.${index}` },
  })).status));
  assert.ok((await burst("192.0.2.2")).includes(429), "A made-up visitor address avoids the limit");
  assert.ok(!(await burst("172.64.0.1")).includes(429), "Visitors behind Cloudflare share one limit");
  // A class behind one address.
  for (const page of [`/agreements/${UUID}`, "/agreements/year/2023"]) {
    assert.ok(!(await burst("192.0.2.3", 40, page)).includes(429), `A class of 40 cannot open ${page}`);
  }

  // Without the API: a page nginx has kept still shows, and a new one asks crawlers to come back.
  down = true;
  await new Promise((resolve) => setTimeout(resolve, 1500));
  assert.equal((await get(`/agreements/${UUID}`)).status, 200);
  const failed = await get(`/agreements/${UUID.replace("0f", "3f")}`);
  assert.deepEqual([failed.status, failed.robots, failed.headers.get("retry-after")], [503, null, "120"]);
  assert.ok(failed.text.includes('<div id="root"></div>'));
  console.log("Checked the agreement pages in the nginx image.");
} catch (error) {
  console.error(docker("logs", container));
  throw error;
} finally {
  docker("rm", "-f", container);
  api.close();
  api.closeAllConnections();
  fs.rmSync(certs, { recursive: true });
}
