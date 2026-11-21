// Builds the whole site as ONE offline HTML file, for a phone: the catalog, the symptom guide
// and every job. Jobs open full screen inside the file; the phone's back button returns.
//   node site/bundle.mjs            every job, private ones included (for your own use only)
//   node site/bundle.mjs --public   leaves out jobs marked private
// Output: site/dist/car-fixes.html (or car-fixes-public.html).
//
// To keep the file small, drawings shared by several jobs, the job engine and its styles are
// stored once; each job's page is put together in the browser when it is opened.
import { mkdirSync, readdirSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import * as k from "../.claude/skills/anatomy/kit/iso-kit.mjs";
import { jobPage, catalogPage, symptomsPage, checkJob } from "./lib/page.mjs";
import { SYMPTOMS, AREAS } from "./symptoms.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const PUBLIC = process.argv.includes("--public");
const theme = "light";

const listed = [];
const jobs = {};
const figs = [];
const figIndex = new Map();
let shared = null;

for (const dir of readdirSync(join(HERE, "jobs")).sort()) {
  const file = join(HERE, "jobs", dir, "job.mjs");
  if (!existsSync(file)) continue;
  const { meta, build } = await import(pathToFileURL(file).href);
  if (PUBLIC && meta.private) continue;
  const data = build();
  checkJob(meta, data);
  const parts = jobPage(meta, data, { theme, back: "javascript:parent.closeJob()", parts: true });
  shared ??= { css: parts.css, runtime: parts.runtime };
  // Replace each drawing with a token pointing into one shared table.
  const figures = {};
  for (const [name, svg] of Object.entries(parts.data.figures)) {
    if (!figIndex.has(svg)) {
      figIndex.set(svg, figs.length);
      figs.push(svg);
    }
    figures[name] = `@@FIG${figIndex.get(svg)}@@`;
  }
  jobs[meta.id] = { title: meta.title, body: parts.body, data: { ...parts.data, figures } };
  listed.push({ meta, href: `#/job/${meta.id}`, steps: data.steps.length });
}

const catalog = catalogPage(listed, { theme, symptoms: true, symptomsHref: "#/symptoms", hashPrefix: "#/?", parts: true });
const symptoms = symptomsPage(SYMPTOMS, AREAS, listed, { theme, backHref: "#/", parts: true });

// The page each job opens in: the same shell as a stand-alone job page, with slots to fill.
const template = k.pageHtml({ title: "@@TITLE@@", theme, body: "<style>@@CSS@@</style>@@BODY@@", script: "@@SCRIPT@@", width: 1180 });
const payload = { template, css: shared.css, runtime: shared.runtime, figs, jobs };
// JSON inside a <script> tag: escape every "<" so nothing in it can close the tag.
const json = JSON.stringify(payload).replace(/</g, "\\u003c");

const router = `
const B = JSON.parse(document.getElementById("bundle").textContent);
const frame = document.querySelector("[data-frame]");
const views = { catalog: document.querySelector("[data-view=catalog]"), symptoms: document.querySelector("[data-view=symptoms]") };
const escapeHtml = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
function pageFor(id) {
  const job = B.jobs[id];
  const data = JSON.stringify(job.data).replace(/"@@FIG(\\d+)@@"/g, (_, n) => JSON.stringify(B.figs[Number(n)]));
  const script = B.runtime.replace("__DATA__", () => data).replace(/<\\/(script)/gi, "<\\\\/$1");
  return B.template.replace("@@TITLE@@", () => escapeHtml(job.title)).replace("@@CSS@@", () => B.css).replace("@@BODY@@", () => job.body).replace("@@SCRIPT@@", () => script);
}
let openedFromList = false;
let shownJob = "";
let lastView = "catalog";
function route(fromList) {
  const m = location.hash.match(/^#\\/job\\/([\\w-]+)/);
  if (m && B.jobs[m[1]]) {
    if (shownJob !== m[1]) {
      frame.srcdoc = pageFor(m[1]);
      shownJob = m[1];
    }
    openedFromList = fromList;
    frame.hidden = false;
    document.documentElement.style.overflow = "hidden";
    document.title = B.jobs[m[1]].title;
    return;
  }
  frame.hidden = true;
  document.documentElement.style.overflow = "";
  const view = location.hash.startsWith("#/symptoms") ? "symptoms" : "catalog";
  views.catalog.hidden = view !== "catalog";
  views.symptoms.hidden = view !== "symptoms";
  if (view !== lastView) scrollTo(0, 0);
  lastView = view;
  document.title = view === "symptoms" ? "Diagnose by symptom" : "Car fixes";
}
// "All jobs" inside a job: go back if we came from the list, so its filters and scroll stay.
window.closeJob = () => (openedFromList ? history.back() : (location.hash = "#/"));
addEventListener("hashchange", () => route(true));
route(false);`;

const css = `${catalog.css}${symptoms.css}
.bundle-frame{position:fixed;inset:0;width:100%;height:100%;border:0;background:var(--anatomy-page);z-index:10}`;
const body = `<div data-view="catalog">${catalog.body}</div><div data-view="symptoms" hidden>${symptoms.body}</div><iframe class="bundle-frame" data-frame hidden title="Job"></iframe><script type="application/json" id="bundle">${json}</script>`;
const script = `{${catalog.script}\n}\n{${symptoms.script}\n}\n${router}`;
const page = k.pageHtml({ title: "Car fixes", theme, body: `<style>${css}</style>${body}`, script, width: 1000 });

mkdirSync(join(HERE, "dist"), { recursive: true });
const out = join(HERE, "dist", PUBLIC ? "car-fixes-public.html" : "car-fixes.html");
writeFileSync(out, page);
console.log("wrote", out.replace(HERE + "/", "site/"), `${(page.length / 1024 / 1024).toFixed(1)} MB`, `${listed.length} jobs`, `${figs.length} drawings`, PUBLIC ? "(public)" : "(includes private jobs: for your own use only)");
