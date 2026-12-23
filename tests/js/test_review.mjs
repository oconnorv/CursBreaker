// Harness for the correction screen (review.js): whatever someone types has to
// reach the server -- in order, on the right page, and in spite of a lost
// connection -- or they have to be told that it didn't.
// Run: node tests/js/test_review.mjs
"use strict";
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import { fileURLToPath } from "node:url";

const STATIC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../src/cursbreaker/static");

// ---- a page without a browser: every element accepts whatever is done to it //
function makeEl() {
  const listeners = {};
  const el = {
    children: [], options: new Proxy([], { get: (t, k) => (k in t ? t[k] : (t[k] = {})) }),
    style: {}, dataset: {}, textContent: "", innerHTML: "", value: "", hidden: false,
    selectionStart: 0, clientWidth: 100, clientHeight: 100,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {}, focus() {}, select() {}, setSelectionRange() {}, scrollIntoView() {}, scrollTo() {},
    replaceChildren(...c) { el.children = c; }, replaceWith() {}, prepend() {}, after() {},
    getBoundingClientRect: () => ({ width: 100 }), closest: () => null, matches: () => false,
    querySelector: (what) => (el[what] = el[what] || makeEl()), querySelectorAll: () => [],
    addEventListener: (kind, fn) => { listeners[kind] = fn; },
    fire: (kind, event = {}) => listeners[kind] && listeners[kind]({ preventDefault() {}, ...event }),
    showModal() { el.open = true; }, close() { el.open = false; el.fire("close"); },
  };
  return el;
}
const elements = {};
const $ = (id) => (elements[id] = elements[id] || makeEl());
const status = () => $("review-status").textContent;

// ---- a clock and a server the test controls ------------------------------ //
let timers = [];
const passTime = async (ms) => {
  const due = timers.filter((t) => t.ms <= ms);
  timers = timers.filter((t) => t.ms > ms);
  for (const t of due) t.fn();
  await settle();
};
const settle = async () => { for (let i = 0; i < 20; i++) await null; };

const LINE = (id, text) => ({ id, text, box: [10, 10, 60, 30], turned: 0, words: [[10, 10, 60, 30]], checked: false, doubt: "", second_reading: [] });
let pages, requests, waiting, answer, asked;
function reset() {
  pages = {
    "/pages/1": { width: 100, height: 100, lines: [LINE(1, "frist"), LINE(2, "second")] },
    "/pages/2": { width: 100, height: 100, lines: [LINE(1, "other page")] },
  };
  requests = []; waiting = []; timers = []; asked = [];
  answer = async (url, body) => ({ ...pages[url], lines: body.lines.map((l) => ({ ...LINE(l.id, l.text), ...l, words: [[1, 1, 2, 2]] })) });
}
const windowEvents = {};
const sandbox = {
  $, console, escapeHtml: String,
  api: async (method, url, body) => {
    if (method === "GET") return structuredClone(pages[url]);
    const texts = body.lines.map((l) => l.text).join("|");
    requests.push(`${url} ${texts}`);
    const result = await answer(url, structuredClone(body));
    pages[url] = result;
    return structuredClone(result);
  },
  setTimeout: (fn, ms = 0) => { const t = { fn, ms }; timers.push(t); return t; },
  clearTimeout: (t) => { timers = timers.filter((x) => x !== t); },
  confirm: (message) => { asked.push(message); return sandbox.reply; },
  document: { createElement: makeEl, execCommand: () => false },
  addEventListener: (kind, fn) => { windowEvents[kind] = fn; },
  fetch: async (url, options) => { requests.push(`last ${url} ${JSON.parse(options.body).lines.map((l) => l.text).join("|")}`); },
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(STATIC, "review.js"), "utf-8"), sandbox, { filename: "review.js" });
const run = (code) => vm.runInContext(code, sandbox);

let failures = 0;
const check = (name, cond, extra) => {
  if (cond) console.log("PASS", name);
  else { failures++; console.log("FAIL", name, extra !== undefined ? ":: " + JSON.stringify(extra) : ""); }
};

let file, closed;
async function open() {
  reset();
  closed = 0;
  file = { source_name: "letter.tif", pages: [
    { name: "p1", url: "/pages/1", lines: 2, checked: 0, doubts: 0 },
    { name: "p2", url: "/pages/2", lines: 1, checked: 0, doubts: 0 },
  ] };
  await run("openReview")(file, () => { closed++; });
  await settle();
}
const type = (n, text) => run(`(text) => { const l = review.lines[${n}]; l.text = text; edited(l); }`)(text);

// --- saving as someone types ---------------------------------------------- //
await open();
type(0, "firs");
type(0, "first");
check("nothing is sent while someone is still typing", requests.length === 0);
check("the screen says that it is saving", $("review-saving").hidden === false);
await passTime(700);
check("a pause sends the page once, as it is then", requests.join() === "/pages/1 first|second", requests);
check("the screen says that it is saved", status() === "Saved" && $("review-saving").hidden, status());
check("a line that was changed counts as checked", file.pages[0].checked === 1, file.pages[0]);
check("the file has corrections to download", file.undownloaded === true);
check("the words' new places are taken in", run("review.lines[0].words[0][0]") === 1);

// --- edits made while a save is on its way ---------------------------------- //
await open();
let release;
const held = answer;
answer = async (...args) => { await new Promise((go) => { release = go; }); return held(...args); };
type(0, "first");
await passTime(700);
type(1, "second, again");
await passTime(700);
check("only one save is on its way at a time", requests.length === 1, requests);
release(); await settle();
check("it is not called saved while a newer edit isn't", status() !== "Saved", status());
check("the newer edit follows by itself", requests.length === 2 && requests[1] === "/pages/1 first|second, again", requests);
check("what was typed meanwhile isn't overwritten by the answer", run("review.lines[1].text") === "second, again");
release(); await settle();
check("then everything is saved", status() === "Saved");

// --- turning the page ------------------------------------------------------- //
await open();
type(0, "first");
const turned = run("showPage")(1);
await settle(); await turned;
check("turning the page saves the old page first", requests.join() === "/pages/1 first|second", requests);
check("and shows the next", run("review.index") === 1 && run("review.lines[0].text") === "other page");
type(0, "this page");
await passTime(700);
check("later edits go to the page they were made on", requests[1] === "/pages/2 this page", requests);
await run("showPage")(0);
check("the old page comes back with its corrections", run("review.lines[0].text") === "first");

// --- the server doesn't answer ---------------------------------------------- //
await open();
const working = answer;
answer = async () => { throw run('new TypeError("Failed to fetch")'); };
type(0, "first");
await passTime(700);
check("a failed save is announced", /Not saved.*isn't answering.*Trying again/.test(status()), status());
await run("showPage")(1);
check("the page can't be left while it isn't saved", run("review.index") === 0 && run("review.lines[0].text") === "first");
sandbox.reply = false;
await run("closeReview")();
check("closing asks first", asked.length === 1 && /Not saved/.test(asked[0]) && $("review").open, asked);
let stopped = false;
windowEvents.beforeunload({ preventDefault: () => { stopped = true; } });
check("closing the tab warns", stopped);
windowEvents.pagehide();
check("and a last try goes out", requests[requests.length - 1] === "last /pages/1 first|second", requests);
answer = working;
await passTime(5000);
check("it is saved as soon as the server is back", status() === "Saved" && pages["/pages/1"].lines[0].text === "first", status());
await run("closeReview")();
check("closing doesn't ask when everything is saved", asked.length === 1 && !$("review").open && closed === 1, [asked, closed]);

// --- a disk that is full ------------------------------------------------------ //
await open();
answer = async () => { throw new Error("Not saved: there is no space left on the disk."); };
type(0, "first");
await passTime(700);
check("the server's own reason is shown", /no space left on the disk\. Trying again/.test(status()), status());
sandbox.reply = true;
await run("closeReview")();
check("someone who insists can close", !$("review").open);
stopped = false;
windowEvents.beforeunload({ preventDefault: () => { stopped = true; } });
check("and isn't asked again", !stopped);

// --- drawing a line's box by keyboard ------------------------------------------ //
await open();
const key = (name, shiftKey = false, times = 1) => {
  for (let i = 0; i < times; i++) $("review-pane").fire("keydown", { key: name, shiftKey });
};
let sent;
answer = async (url, body) => { sent = body; return working(url, body); };
run("startDrawing")(run("review.lines[0]"));
key("ArrowRight", false, 10); key("ArrowDown", false, 4);
check("arrow keys move the box", run("drawing.box").join() === "15,12,65,32", run("drawing.box"));
key("ArrowLeft", true, 20);
check("with Shift they resize it", run("drawing.box").join() === "15,12,55,32", run("drawing.box"));
key("ArrowLeft", false, 200);
check("it stays on the page", run("drawing.box")[0] === 0, run("drawing.box"));
key("Enter");
await passTime(700);
check("Enter keeps it", run("drawing") === null && sent.lines[0].box.join() === "0,12,40,32", sent && sent.lines[0]);
run("startDrawing")(run("review.lines[1]"));
key("ArrowDown", false, 9);
$("review").fire("cancel");
check("Escape cancels drawing, not the screen", run("drawing") === null && $("review").open
  && run("review.lines[1].box").join() === "10,10,60,30");

// --- removing a line, and thinking better of it ---------------------------------- //
run("ACTIONS").remove(run("review.lines[1]"));
await passTime(700);
check("a removed line is sent without text", sent.lines[1].text === "", sent.lines[1]);
check("and no longer counted", file.pages[0].lines === 1, file.pages[0]);
run("ACTIONS").restore(run("review.lines[1]"));
await passTime(700);
check("Undo brings it back", sent.lines[1].text === "second" && file.pages[0].lines === 2, sent.lines[1]);

// --- writing that runs up the page ------------------------------------------------ //
await open();
answer = async (url, body) => { sent = body; return working(url, body); };
const upright = run("review.lines[0]"), across = run("review.lines[1]");
Object.assign(across, { text: "in margin", turned: 90, box: [10, 20, 20, 90], words: [[10, 60, 20, 90], [10, 20, 20, 55]] });
let selected;
run("fieldOf")(across).setSelectionRange = (from, to) => { selected = across.text.slice(from, to); };
run("pickWord")(across, [15, 85]);
check("the word at the foot of the page is the first", selected === "in", selected);
run("pickWord")(across, [15, 30]);
check("and the one further up the second", selected === "margin", selected);
run("addLine")(across);
check("a line added below it is to its right, and runs the same way",
  run("drawing.box").join() === "20,20,30,90" && run("drawing.line.turned") === 90, run("drawing"));
key("Enter");
run("ACTIONS").turn(across);
await passTime(700);
check("the direction is saved, and can be changed", sent.lines.map((l) => l.turned).join() === "0,180,90", sent.lines);
run("startDrawing")(upright);
run("drawing").box = [2, 5, 12, 95];
key("Enter");
check("writing in a tall, narrow box is taken to run up the page", upright.turned === 90 && upright.words.length === 0, upright);
run("startDrawing")(upright);
run("drawing").box = [2, 5, 92, 15];
key("Enter");
check("and in a wide one not any more", upright.turned === 0, upright);

console.log(failures === 0 ? "\nALL PASSED" : `\n${failures} FAILED`);
process.exit(failures === 0 ? 0 : 1);
