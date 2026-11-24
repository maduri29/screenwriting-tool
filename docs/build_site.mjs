#!/usr/bin/env node
/**
 * Build the static public docs site (landing page + documentation guides,
 * without the local "Open studio" links) into ./site-dist for Vercel.
 *
 * Uses only Node built-ins so Vercel needs no npm install or Python runtime.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "site-dist");
const GUIDES_OUT = path.join(OUT, "guides");

const GITHUB_README = "https://github.com/santoshimz/screenwriting-tool#readme";
const GUIDE_HTML_FILES = ["ARCHITECTURE.html", "CODE_MAP.html", "DEPLOYMENT.html"];

function replaceExact(html, target, replacement, label, expectedCount = 1) {
  let count = 0;
  const next = html.replaceAll(target, () => {
    count += 1;
    return replacement;
  });
  if (count !== expectedCount) {
    throw new Error(
      `Expected ${expectedCount} match(es) for "${label}", found ${count}.`
    );
  }
  return next;
}

function buildLanding() {
  let html = fs.readFileSync(path.join(ROOT, "static", "landing.html"), "utf8");

  // Topbar brand points to / (the landing page itself on the static site).
  html = replaceExact(
    html,
    '<a class="brand" href="/" title="Back to ScriptBox home">',
    '<a class="brand" href="/" title="ScriptBox">',
    "topbar brand"
  );

  // Replace the local-studio "Home" nav item with a direct Docs link.
  html = replaceExact(
    html,
    '<a class="nav-home" href="/">Home</a>',
    '<a class="nav-home" href="/guides/ARCHITECTURE.html">Docs</a>',
    "topbar nav home"
  );

  // Replace topbar + hero "Open studio" buttons (2 occurrences: topbar first, hero second).
  let openStudioSeen = 0;
  html = html.replaceAll('<a class="btn primary" href="/">Open studio</a>', () => {
    openStudioSeen += 1;
    if (openStudioSeen === 1) {
      return '<a class="btn primary" href="/guides/DEPLOYMENT.html">Run locally</a>';
    }
    return '<a class="btn primary" href="/guides/ARCHITECTURE.html">Read the docs</a>';
  });
  if (openStudioSeen !== 2) {
    throw new Error(
      `Expected 2 "Open studio" buttons in static/landing.html, found ${openStudioSeen}.`
    );
  }

  // Replace filmmaker card studio CTA with local install guide link.
  html = replaceExact(
    html,
    '<a href="/">Launch studio →</a>',
    '<a href="/guides/DEPLOYMENT.html">Install &amp; run locally →</a>',
    "filmmakers launch studio link"
  );

  // Guard against any leftover studio launch wording.
  for (const forbidden of ["Open studio", "Launch studio"]) {
    if (html.includes(forbidden)) {
      throw new Error(`Static landing output still contains "${forbidden}".`);
    }
  }

  fs.writeFileSync(path.join(OUT, "index.html"), html, "utf8");
}

function buildGuides() {
  fs.mkdirSync(GUIDES_OUT, { recursive: true });

  for (const name of GUIDE_HTML_FILES) {
    let html = fs.readFileSync(path.join(ROOT, "docs", name), "utf8");
    html = html.replaceAll('href="/landing"', 'href="/"');
    html = html.replaceAll(
      '<a href="../README.md">README</a>',
      `<a href="${GITHUB_README}" target="_blank" rel="noopener">README</a>`
    );
    fs.writeFileSync(path.join(GUIDES_OUT, name), html, "utf8");
  }

  fs.copyFileSync(
    path.join(ROOT, "docs", "docs.css"),
    path.join(GUIDES_OUT, "docs.css")
  );
}

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });
buildLanding();
buildGuides();

const written = [
  "index.html",
  ...GUIDE_HTML_FILES.map((f) => `guides/${f}`),
  "guides/docs.css",
];
console.log(`Built static docs site in site-dist/ (${written.length} files):`);
for (const rel of written) {
  console.log(`  - ${rel}`);
}
