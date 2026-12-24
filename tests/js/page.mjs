// What the tests in this folder share: the page without a browser. Its scripts run as
// they are. Every element takes whatever is done to it, and keeps it for the test to
// look at. The clock stands still until the test lets time pass, and the test answers in
// place of the server. Whatever takes a real browser isn't tested here: how things look,
// and how they work with a keyboard or a screen reader (see docs/accessibility.md).
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";

const STATIC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../src/cursbreaker/static");

// ---- what the server says ------------------------------------------------- //
// tests/test_frontend_js.py checks that its real answers have the same fields, so that
// none can be renamed on one side only.

const service = (id, label, company, key_field) => ({
  id, label, short_label: label.split(" ")[1], company, key_field,
  console_url: `https://${id}/keys`, billing_url: `https://${id}/billing`, pricing_url: `https://${id}/prices`,
  key_steps: ["Sign in.", "Copy the key."], env_vars: [`${id.toUpperCase()}_API_KEY`],
  in_brief: `${company} in brief.`, cost_note: `What ${company} <costs>.`,
});
const TOKENS = {
  input: 0, output: 0, thinking: 0, calls: 0, total: 0, cost: 0, on_plan: "", models: [],
  free_possible: false, prices_as_of: "2026-12-23", pricing_urls: [],
};
const ESTIMATE = {
  files: 1, pages: 1, billable: true, on_plan: false, provider: "gemini", provider_label: "Google Gemini",
  company: "Google", model: "gemini-3.5-flash-lite", model_label: "Gemini 3.5 Flash-Lite", cost_low: 0.0017,
  cost_high: 0.008, free_possible: true, free_per_day: 500, prices_as_of: "2026-12-23",
  pricing_url: "https://gemini/prices",
};
const RESULT = {
  source_name: "letter.tif", n_pages: 2, n_left: 0, n_lines: 18, problems: [], error: null, in_work: false,
  txt: "/api/download/j1/letter.txt", html: "/api/download/j1/letter.html", hocr: "/api/download/j1/letter.hocr",
  alto: "/api/download/j1/letter.alto.xml", pdf: "/api/download/j1/letter.pdf",
  pages: [
    { name: "letter_page_0001.jpg", url: "/api/pages/j1/letter_page_0001.jpg", lines: 10, checked: 4, doubts: 1 },
    { name: "letter_page_0002.jpg", url: "/api/pages/j1/letter_page_0002.jpg", lines: 8, checked: 0, doubts: 0 },
  ],
  unsaved: false, tokens: TOKENS,
};
const SUMMARY = {
  id: "j1", name: "letter", started: 1798069333, content_type: "handwriting", status: "done", files: 1,
  total_units: 2, done_units: 2, checked: 0, with_text: 2, unfinished: false, failed: 0,
};
const SAMPLES = {
  providers: {
    providers: [
      service("gemini", "Google Gemini", "Google", "api_key"),
      service("anthropic", "Anthropic Claude", "Anthropic", "anthropic_api_key"),
      service("openai", "OpenAI ChatGPT", "OpenAI", "openai_api_key"),
    ],
    default: "gemini",
  },
  settings: {
    provider: "gemini", chatgpt_plan: false, chosen_models: {}, thinking_level: "", media_resolution: "high",
    temperature: 0.3, max_output_tokens: 16384, mode: "one_pass", content_type: "handwriting",
    update_figures: true, refine_word_boxes: false, pdf_dpi: 300, max_dimension: 2576, preprocess: true,
    outputs: [], scans_from: "", s3_key_id: "", s3_endpoint: "",
    cloud_keys: { s3_secret: false, gcs_key: false, azure_key: false }, results_folder: "", word_confidence: 95, interpolated_confidence: 60, language: "en",
    model: "gemini-3.5-flash-lite", model_label: "Gemini 3.5 Flash-Lite",
    keys: {
      gemini: { set: true, hint: "••••1234", source: "config" },
      anthropic: { set: false, hint: "", source: null }, openai: { set: false, hint: "", source: null },
    },
    results_root: "/home/me/Documents/CursBreaker",
    print: { error: "", knows_language: true },
    chatgpt: { signed_in: false, account: "", problem: "" },
  },
  staged: { files: [{ id: "a", name: "a.tif", pages: 1, has_text: false }] },
  estimate: ESTIMATE,
  jobs: { jobs: [SUMMARY] },
  job: {
    ...SUMMARY, error: "", current: "", stage: "file_done", log: ["a"], log_total: 1, waiting: null,
    results: [RESULT], folder: "/home/me/Documents/CursBreaker/2026-12-23 letter", folder_in_cloud: false, folder_problem: "",
    tokens: TOKENS,
  },
  page: {
    width: 100, height: 100, problem: "", other: "",
    lines: [{ id: 1, text: "some words", box: [10, 10, 60, 30], turned: 0, words: [[10, 10, 60, 30]],
      checked: false, doubt: "", second_reading: [] }],
  },
  again: { ...ESTIMATE, ready: true, again: true, stronger: true, or_free: "" },
  fetching: { active: false, done: 0, files: 0, bytes: 0, bytes_done: 0, skipped: 0, problem: "" },
  browse: {
    path: "/home/me/Scans", parent: "/home/me", dirs: [{ name: "1887", path: "/home/me/Scans/1887" }],
    supported_files: 12, roots: [{ name: "/", path: "/" }],
  },
};
if (process.argv.includes("--samples")) console.log(JSON.stringify(SAMPLES));

// A sample, with some of it changed.
export const sample = (name, changes = {}) => ({ ...structuredClone(SAMPLES[name]), ...changes });

// ---- the page ------------------------------------------------------------- //

function eventTarget() {
  const listeners = [];
  return {
    addEventListener(kind, fn, { once } = {}) { listeners.push({ kind, fn, once }); },
    fire(kind, event = {}) {
      for (const listener of listeners.filter((l) => l.kind === kind)) {
        if (listener.once) listeners.splice(listeners.indexOf(listener), 1);
        listener.fn({ preventDefault() {}, ...event });
      }
    },
  };
}

function makeEl() {
  const inside = {};
  let parent = null;
  const el = {
    children: [], options: new Proxy([], { get: (t, k) => (k in t ? t[k] : (t[k] = {})) }),
    style: {}, dataset: {}, attributes: {}, textContent: "", innerHTML: "", value: "", href: "", className: "",
    hidden: false, checked: false, disabled: false, open: false, clicks: 0,
    selectionStart: 0, scrollTop: 0, clientWidth: 100, clientHeight: 100,
    get scrollHeight() { return Math.max(el.clientHeight, 20 * el.children.length); },
    get parentElement() { return (parent = parent || makeEl()); },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute(name, value) { el.attributes[name] = String(value); },
    getAttribute: (name) => el.attributes[name], removeAttribute(name) { delete el.attributes[name]; },
    focus() { el.document.activeElement = el; }, select() {}, setSelectionRange() {}, remove() {},
    scrollIntoView() {}, scrollTo() {}, checkValidity: () => true, insertAdjacentHTML(_, html) { el.innerHTML += html; },
    append(...c) { el.children.push(...c); }, appendChild(c) { el.children.push(c); return c; },
    replaceChildren(...c) { el.children = c; }, replaceWith() {}, prepend() {}, after() {},
    getBoundingClientRect: () => ({ width: 100 }), closest: () => null, matches: () => false,
    querySelector: (what) => (inside[what] = inside[what] || makeEl()), querySelectorAll: () => [],
    ...eventTarget(),
    click() { el.clicks++; if (el.onclick) return el.onclick(); },
    showModal() { el.open = true; }, close() { el.open = false; el.fire("close"); },
  };
  el.document = makeEl.document;
  return el;
}

// Open the page. `answer(method, url, body)` is what the server says: a value, or
// something thrown by `refuse`. What it leaves open is answered from the samples.
export async function openPage(answer = () => undefined) {
  const document = (makeEl.document = {});
  const elements = {}, timers = [], made = [], browser = eventTarget();
  const $ = (id) => (elements[id] = elements[id] || makeEl());
  let now = 0, hash = "";

  const page = { $, answer, requests: [], made, offline: false, asked: [], reply: true, copied: "" };
  page.refuse = (status, detail) => { throw { status, detail }; };
  page.settle = async () => { for (let i = 0; i < 100; i++) await null; };
  page.passTime = async (ms) => {
    const until = now + ms;
    for (;;) {
      const [next] = timers.filter((t) => t.at <= until).sort((a, b) => a.at - b.at);
      if (!next) break;
      now = next.at;
      if (next.every) next.at += next.every; else timers.splice(timers.indexOf(next), 1);
      next.fn();
      await page.settle();
    }
    now = until;
    await page.settle();
  };
  page.happens = browser.fire;

  const ask = async (method, url, body, last = false) => {
    if (page.offline) throw page.run("new TypeError('Failed to fetch')");
    if (!url.startsWith("/api/heartbeat")) page.requests.push({ method, url, body, last });
    try {
      let said = await page.answer(method, url, body);
      if (said === undefined) said = structuredClone({
        "/api/providers": SAMPLES.providers, "/api/settings": SAMPLES.settings, "/api/staged": { files: [] },
        "/api/jobs": { jobs: [] }, "/api/key-status": { state: "valid", message: "", provider: "gemini" },
        "/api/estimate": SAMPLES.estimate,
      }[url] || {});
      return { ok: true, status: 200, statusText: "OK", json: async () => said };
    } catch (refusal) {
      if (!refusal.status) throw refusal;
      return { ok: false, status: refusal.status, statusText: "", json: async () => ({ detail: refusal.detail }) };
    }
  };
  class FormData {
    files = [];
    append(name, file) { this.files.push(file); }
  }
  class XMLHttpRequest {
    upload = {};
    open(method, url) { Object.assign(this, { method, url }); }
    async send(form) {
      try {
        const said = await ask(this.method, this.url, form);
        Object.assign(this, { status: said.status, statusText: "", responseText: JSON.stringify(await said.json()) });
      } catch (e) { this.onerror(); return; }
      this.onload();
    }
  }
  const store = () => {
    const kept = {};
    return {
      getItem: (name) => (name in kept ? kept[name] : null),
      setItem(name, value) { kept[name] = String(value); }, removeItem(name) { delete kept[name]; },
    };
  };
  const setTimer = (fn, ms = 0, every = 0) => { const t = { fn, at: now + ms, every }; timers.push(t); return t; };
  const clearTimer = (t) => { if (timers.includes(t)) timers.splice(timers.indexOf(t), 1); };
  Object.assign(document, {
    getElementById: $, body: makeEl(), documentElement: makeEl(), activeElement: null, title: "",
    querySelector: (what) => (what === "dialog[open]" ? null : $(what)), querySelectorAll: () => [],
    createElement: () => { const el = makeEl(); made.push(el); return el; },
    addEventListener() {}, contains: () => false, execCommand: () => false,
  });
  const sandbox = {
    document, console, structuredClone, FormData, XMLHttpRequest,
    fetch: async (url, { method = "GET", body, keepalive } = {}) =>
      ask(method, url, typeof body === "string" ? JSON.parse(body) : body, Boolean(keepalive)),
    localStorage: store(), sessionStorage: store(),
    location: {
      get hash() { return hash; },
      set hash(to) {
        const before = hash;
        hash = to ? "#" + to.replace(/^#/, "") : "";
        if (hash !== before) queueMicrotask(() => page.happens("hashchange"));
      },
      reload() { page.reloaded = true; },
    },
    history: { replaceState() { hash = ""; } },
    navigator: { sendBeacon() {}, clipboard: { writeText: async (text) => { page.copied = text; } } },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    setTimeout: setTimer, clearTimeout: clearTimer,
    setInterval: (fn, ms) => setTimer(fn, ms, ms), clearInterval: clearTimer,
    confirm: (question) => { page.asked.push(question); return page.reply; },
    scrollTo() {}, addEventListener: browser.addEventListener,
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  page.run = (code) => vm.runInContext(code, sandbox);
  for (const name of ["common", "settings", "files", "review", "app"]) {
    vm.runInContext(fs.readFileSync(path.join(STATIC, `${name}.js`), "utf-8"), sandbox, { filename: `${name}.js` });
  }
  await page.settle();
  page.requests.length = 0;
  return page;
}

// ---- checking ------------------------------------------------------------- //

let passed = 0, failures = 0;
export function check(name, ok, got) {
  if (ok) { passed++; console.log("PASS", name); }
  else { failures++; console.log("FAIL", name, got !== undefined ? ":: " + JSON.stringify(got) : ""); }
}
export const equal = (name, got, wanted) =>
  check(name, JSON.stringify(got) === JSON.stringify(wanted), { got, wanted });
process.on("exit", (code) => {
  if (code) console.log("\nIT BROKE OFF");
  else if (failures) { console.log(`\n${failures} FAILED`); process.exitCode = 1; }
  else if (passed) console.log(`\nALL ${passed} PASSED`);
});
