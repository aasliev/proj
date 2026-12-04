// Builds the whole site as ONE offline HTML file, for a phone: the catalog, the symptom guide
// and every job. Jobs open full screen inside the file; the phone's back button returns.
//   node site/bundle.mjs            every job, private ones included (for your own use only)
//   node site/bundle.mjs --public   leaves out jobs marked private
//   node site/bundle.mjs --artifact for a claude.ai page: site/dist/artifact/index.html plus
//                                   bundle.json, with plain #names for links and no downloads
//                                   or printing (the viewer blocks both)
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
const ARTIFACT = process.argv.includes("--artifact");
// --variants: a preview with a switcher for trying phone layouts of the job page.
const VARIANTS = process.argv.includes("--variants");
// Addresses inside the page. A claude.ai page only passes plain #names, so it gets those.
const R = ARTIFACT
  ? { job: (id) => `#job-${id}`, list: "#list", symptoms: "#symptoms", jobRe: "^#job-([\\w-]+)$", symRe: "^#symptoms", filters: null }
  : { job: (id) => `#/job/${id}`, list: "#/", symptoms: "#/symptoms", jobRe: "^#\\/job\\/([\\w-]+)", symRe: "^#\\/symptoms", filters: "#/?" };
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
  const parts = jobPage(meta, data, { theme, back: "#", parts: true, env: ARTIFACT ? { download: false, print: false } : undefined, variantPreview: VARIANTS });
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
  listed.push({ meta, href: R.job(meta.id), steps: data.steps.length });
}

const catalog = catalogPage(listed, { theme, symptoms: true, symptomsHref: R.symptoms, hashPrefix: R.filters, parts: true });
const symptoms = symptomsPage(SYMPTOMS, AREAS, listed, { theme, backHref: R.list, parts: true });

// The page each job opens in: the same shell as a stand-alone job page, with slots to fill.
const template = k.pageHtml({ title: "@@TITLE@@", theme, body: "<style>@@CSS@@</style>@@BODY@@", script: "@@SCRIPT@@", width: 1180 });
const payload = { template, css: shared.css, runtime: shared.runtime, figs, jobs };
// JSON inside a <script> tag: escape every "<" so nothing in it can close the tag.
const json = JSON.stringify(payload).replace(/</g, "\\u003c");

const router = `
const JOB = new RegExp(${JSON.stringify(R.jobRe)});
const SYM = new RegExp(${JSON.stringify(R.symRe)});
const LIST = ${JSON.stringify(R.list)};
const ARTIFACT = ${ARTIFACT};
let B = null;
const frame = document.querySelector("[data-frame]");
const loading = document.querySelector("[data-loading]");
const views = { catalog: document.querySelector("[data-view=catalog]"), symptoms: document.querySelector("[data-view=symptoms]") };
const escapeHtml = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// "All jobs" inside a job asks this page to close it.
const BACK = ';document.querySelector(".rb-back")?.addEventListener("click",(e)=>{e.preventDefault();parent.closeJob();});';
function pageFor(id) {
  const job = B.jobs[id];
  const data = JSON.stringify(job.data).replace(/"@@FIG(\\d+)@@"/g, (_, n) => JSON.stringify(B.figs[Number(n)]));
  const script = (B.runtime.replace("__DATA__", () => data) + BACK).replace(/<\\/(script)/gi, "<\\\\/$1");
  return B.template.replace("@@TITLE@@", () => escapeHtml(job.title)).replace("@@CSS@@", () => B.css).replace("@@BODY@@", () => job.body).replace("@@SCRIPT@@", () => script);
}
// Screen readers and keyboards land on the job's heading when a job opens.
function focusJob() {
  const h = frame.contentDocument?.querySelector(".rb-top h1");
  if (!h) return;
  h.tabIndex = -1;
  h.focus({ preventScroll: true });
}
frame.addEventListener("load", focusJob);
let openedFromList = false;
let shownJob = "";
let lastView = "catalog";
function route(fromList) {
  const m = location.hash.match(JOB);
  if (m) {
    if (!B) { loading.hidden = false; return; }
    loading.hidden = true;
    if (B.jobs[m[1]]) {
      if (shownJob !== m[1]) {
        frame.srcdoc = pageFor(m[1]);
        shownJob = m[1];
      } else focusJob();
      frame.title = B.jobs[m[1]].title;
      openedFromList = fromList;
      frame.hidden = false;
      document.documentElement.style.overflow = "hidden";
      document.title = B.jobs[m[1]].title;
      return;
    }
  }
  loading.hidden = true;
  frame.hidden = true;
  document.documentElement.style.overflow = "";
  const view = SYM.test(location.hash) ? "symptoms" : "catalog";
  views.catalog.hidden = view !== "catalog";
  views.symptoms.hidden = view !== "symptoms";
  if (view !== lastView) scrollTo(0, 0);
  lastView = view;
  document.title = view === "symptoms" ? "Diagnose by symptom" : ${JSON.stringify(ARTIFACT ? "A4 Repair Trainer" : "Car fixes")};
}
// Back to the list or symptom guide the job was opened from. In the file, the browser's own
// history keeps the list's filters and scroll; a claude.ai page sets the address instead.
window.closeJob = () => {
  if (!ARTIFACT && openedFromList) return history.back();
  location.hash = lastView === "symptoms" ? ${JSON.stringify(R.symptoms)} : LIST;
};
addEventListener("hashchange", () => route(true));
route(false);
${ARTIFACT ? 'fetch("bundle.json").then((r) => r.json()).then((b) => { B = b; route(false); }, () => { loading.textContent = "Could not load the jobs. Reload the page."; });' : 'B = JSON.parse(document.getElementById("bundle").textContent); route(false);'}`;

const frameCss = `
[hidden]{display:none!important}
.bundle-frame{position:fixed;inset:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px) 0;width:100%;height:calc(100% - env(safe-area-inset-top,0px) - env(safe-area-inset-bottom,0px));border:0;background:#f2f2ef;z-index:10}
.bundle-loading{position:fixed;inset:0;display:grid;place-items:center;background:#f2f2ef;color:#57575a;font:14px ui-sans-serif,system-ui,sans-serif;z-index:11}`;
const css = `${catalog.css}${symptoms.css}${frameCss}`;
const views = `<div data-view="catalog">${catalog.body}</div><div data-view="symptoms" hidden>${symptoms.body}</div><iframe class="bundle-frame" data-frame hidden title="Job"></iframe><p class="bundle-loading" data-loading hidden>Loading the job…</p>`;
const script = `{${catalog.script}\n}\n{${symptoms.script}\n}\n${router}`;
mkdirSync(join(HERE, "dist"), { recursive: true });

if (ARTIFACT) {
  // A page fragment: claude.ai adds the html/head/body skeleton when it publishes.
  const dir = join(HERE, "dist", VARIANTS ? "artifact-variants" : "artifact");
  mkdirSync(dir, { recursive: true });
  const base = `
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#f2f2ef;color:#57575a;font:14px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
.iso-page{max-width:1000px;margin:0 auto;padding-block:24px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}`;
  const fragment = `<title>${VARIANTS ? "A4 Trainer Layouts" : "A4 Repair Trainer"}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>${k.ISO_CSS}${base}${css}</style>
<div class="iso" data-theme="light"><main class="iso-page">${views}</main></div>
<script type="module">${script.replace(/<\/(script)/gi, "<\\/$1")}</script>`;
  writeFileSync(join(dir, "index.html"), fragment);
  writeFileSync(join(dir, "bundle.json"), JSON.stringify(payload));
  console.log(`wrote site/dist/${VARIANTS ? "artifact-variants" : "artifact"}/index.html`, `${(fragment.length / 1024).toFixed(0)} KB`, "+ bundle.json", `${(JSON.stringify(payload).length / 1024 / 1024).toFixed(1)} MB`, `${listed.length} jobs`);
} else {
  const body = `${views}<script type="application/json" id="bundle">${json}</script>`;
  const page = k.pageHtml({ title: "Car fixes", theme, body: `<style>${css}</style>${body}`, script, width: 1000 });
  const out = join(HERE, "dist", PUBLIC ? "car-fixes-public.html" : "car-fixes.html");
  writeFileSync(out, page);
  console.log("wrote", out.replace(HERE + "/", "site/"), `${(page.length / 1024 / 1024).toFixed(1)} MB`, `${listed.length} jobs`, `${figs.length} drawings`, PUBLIC ? "(public)" : "(includes private jobs: for your own use only)");
}
