import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the RiskDrive interactive lab", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>RiskDrive Hazard Lab<\/title>/i);
  assert.match(html, /Interactive scenario lab/);
  assert.match(html, /Hazard Mixed/);
  assert.match(html, /Rear End Flow/);
  assert.match(
    html,
    /Two ordinary NPCs collide inside a fuller, moving traffic flow/,
  );
  assert.match(html, /NPC-to-NPC impact/);
  assert.match(html, /Traffic seed/);
  assert.match(html, /Model training and seeded evaluation remain in/);
  assert.doesNotMatch(html, /Your site is taking shape|Building your site/);
});

test("keeps the production page and metadata wired to project assets", async () => {
  const [page, layout, lab, css, packageJson, hosting] = await Promise.all([
    readFile(new URL("../app/page.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/RiskDriveLab.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/globals.css", import.meta.url), "utf8"),
    readFile(new URL("../package.json", import.meta.url), "utf8"),
    readFile(new URL("../.openai/hosting.json", import.meta.url), "utf8"),
  ]);

  assert.match(page, /<RiskDriveLab \/>/);
  assert.match(layout, /images:\s*\["\/og\.png"\]/);
  assert.match(lab, /persistent_rockfall/);
  assert.match(lab, /sudden_rockfall/);
  assert.match(lab, /const crashAt = 5\.85/);
  assert.match(lab, /requestAnimationFrame/);
  assert.match(css, /prefers-reduced-motion:\s*reduce/);
  assert.doesNotMatch(packageJson, /react-loading-skeleton/);
  assert.match(
    hosting,
    /"project_id":\s*"appgprj_6a68c74c7b448191997e9aef7de48b5a"/,
  );
});
