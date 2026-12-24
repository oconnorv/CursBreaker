// The page of one batch: how far it is, what it is waiting for, and what has come of it.
import { check, equal, openPage, sample } from "./page.mjs";

const page = await openPage();
const { $, run } = page;
const job = (changes) => sample("job", changes);
const show = (changes) => run("showBatch")(job(changes));
const state = () => $("batch-state").textContent;
const title = () => run("document.title");

// --- how far it is ------------------------------------------------------------------ //
show({ status: "running", total_units: 4, done_units: 1, results: [] });
check("the bar fills page by page", $("progress-bar").style.width === "25%" && !$("progress").hidden, $("progress-bar").style.width);
equal("and says the same to a screen reader", [$("progress").attributes["aria-valuenow"], $("progress").attributes["aria-valuemax"],
  $("progress").attributes["aria-valuetext"]], ["1", "4", "1 of 4 pages read."]);
check("it can be stopped, not carried on", !$("stop").hidden && $("carry-on").hidden);
equal("the title of the page says how far it is, for whoever is in another window", title(), "1 of 4 read: letter - CursBreaker");
show({ status: "running", total_units: 0, done_units: 0 });
check("before the pages are counted", state() === "Getting your files ready…" && $("progress-bar").style.width === "0%");
show({ status: "running", total_units: 4, done_units: 4 });
check("after the last page the files are still being made", /Your files are being made/.test(state()), state());
show({});
check("in the end", state() === "Finished. All 2 pages have been read." && title().startsWith("Finished: ")
  && $("progress").hidden && $("stop").hidden, state());
show({ total_units: 1, done_units: 1 });
equal("one page", state(), "Finished. The page has been read.");
show({ total_units: 9, failed: 2 });
check("pages that couldn't be read can be tried again",
  /^Finished, but 2 pages of 9 couldn't be read\.$/.test(state()) && $("carry-on").textContent === "Try those pages again", state());
show({ status: "stopped", total_units: 4, done_units: 2, unfinished: true });
check("a batch that was stopped says what it has, and can be carried on",
  state() === "Stopped. 2 of 4 pages read." && $("carry-on").textContent === "Carry on" && !$("carry-on").hidden, state());
show({ status: "error", error: "Something broke." });
equal("a batch that broke says why", state(), "It had to stop. Something broke.");
show({ content_type: "own", unfinished: true, with_text: 1 });
equal("where a person types the text", state(), "1 of 2 pages have their text.");

// How long it will still take is only said once there is something to go by.
const left = (done, minute) => run("timeLeft")({ id: "t", total_units: 60, done_units: done }, minute * 60000);
equal("not from one page", [left(0, 0), left(1, 1)], ["", ""]);
equal("but from two", left(2, 2), "About 58 minutes left.");
equal("a break in between doesn't count until the next page", left(2, 30), "About 58 minutes left.");
equal("in hours, if it is long", left(3, 60), "About 19 hours left.");
equal("nearly done", left(59, 62), "About a minute left.");

// --- what a screen reader is told: enough, but not every page ------------------------------ //
const told = [];
run("(told) => { const say = announce; announce = (words) => { told.push(words); say(words); }; }")(told);
let then = job({ status: "running", total_units: 100, done_units: 0 });
for (let done = 1; done <= 100; done++) {
  const now = job({ status: done < 100 ? "running" : "done", total_units: 100, done_units: done });
  run("showBatch")(now);
  run("tellChanges")(then, now);
  then = now;
}
equal("four times in a hundred pages", told.map((words) => words.replace(/ About.*/, "")),
  ["25 of 100 pages read.", "50 of 100 pages read.", "75 of 100 pages read.", "letter: Finished. All 100 pages have been read."]);

// --- when something is in the way ------------------------------------------------------------ //
const waiting = { kind: "credit", message: "There is no credit left.", link: "https://openai/billing", until: null };
show({ status: "waiting", waiting, total_units: 4, done_units: 2 });
check("it says what, where to do something about it, and that nothing is lost", !$("waiting").hidden
  && $("waiting-why").textContent === waiting.message && $("waiting-link").href === waiting.link
  && !$("waiting-link").hidden && state() === "Waiting. 2 of 4 pages read so far.", state());
check("another key or service may help", !$("waiting-key").hidden);
check("a batch that waits can be stopped", !$("stop").hidden);
show({ status: "waiting", waiting: { kind: "offline", message: "No connection.", link: "", until: Date.now() / 1000 + 60 } });
check("if it goes on by itself, it says when", /^It tries again by itself at .*\d:\d\d/.test($("waiting-until").textContent)
  && $("waiting-link").hidden && $("waiting-key").hidden, $("waiting-until").textContent);
show({ status: "running" });
check("then that is gone again", $("waiting").hidden);

// --- what has happened, step by step ------------------------------------------------------------ //
const log = $("activity-log");
const lines = () => log.children.map((line) => line.textContent).join(" ");
const logged = (id, total, ...latest) => show({ id, log: latest, log_total: total });
logged("a", 2, "1", "2");
logged("a", 3, "1", "2", "3");
logged("a", 3, "1", "2", "3");
equal("every line comes once", lines(), "1 2 3");
// The server only keeps the latest. That once made this stand still at line 500.
logged("a", 4, "2", "3", "4");
logged("a", 7, "5", "6", "7");
equal("also once the server has let go of the first", lines(), "1 2 3 4 5 6 7");
logged("a", 20, "19", "20");
equal("what was missed in between isn't made up", lines(), "1 2 3 4 5 6 7 19 20");
logged("b", 1, "x");
equal("another batch has its own", lines(), "x");
const many = (n) => Array.from({ length: n }, (_, i) => String(i));
logged("c", 30, ...many(30));
equal("it follows what is new", log.scrollTop, log.scrollHeight);
log.scrollTop = 100;
logged("c", 31, ...many(31));
check("but doesn't pull anyone away from what they are reading", log.scrollTop === 100 && log.children.length === 31);

// --- its files ------------------------------------------------------------------------------------- //
const [file] = job().results;
show({});
const results = () => $("results").innerHTML;
equal("one button for each file", (results().match(/<button/g) || []).length, 1);
check("that says which file it is for", /aria-label="Check and correct letter\.tif">Check and correct</.test(results()));
check("how far checking has got", results().includes("2 pages, 18 lines. 4 checked. 1 line to look at."), results());
equal("where the files are", $("folder-name").textContent, "/home/me/Documents/CursBreaker/2026-12-23 letter");
const kinds = ["txt", "html", "pdf", "hocr", "alto"];
const ticks = () => kinds.filter((kind) => !$(`dl-${kind}`).parentElement.hidden);
check("every kind can be downloaded, and is explained", ticks().join() === kinds.join()
  && kinds.every((kind) => !$(`about-${kind}`).hidden) && !$("dl-types-fieldset").hidden, ticks());
check("nobody is offered the pictures of the pages, which are only copies", !/\.(jpg|png)"/.test($("dl-files").innerHTML));
show({ results: [{ ...file, txt: null, html: null, alto: null, pdf: null }] });
check("with only one kind there is nothing to choose", $("dl-types-fieldset").hidden && ticks().join() === "hocr", ticks());
check("only the others' explanations are gone", $("about-pdf").hidden && !$("about-hocr").hidden);
check("no link leads to nothing", !/null/.test($("dl-files").innerHTML) && /letter\.hocr/.test($("dl-files").innerHTML), $("dl-files").innerHTML);
show({ results: [{ ...file, problems: [{ page: 1, why: "Too busy." }, { page: 2, why: "Too busy." }], n_pages: 5 }] });
check("pages with the same trouble are named together", results().includes("Pages 1 and 2 couldn&#39;t be read. Too busy."), results());
show({ results: [{ ...file, source_name: '<img src=x onerror="x()">.tif' }] });
check("the name of a file can't put anything into the page", !results().includes("<img") && !$("dl-files").innerHTML.includes("<img"));
show({ results: [{ ...file, in_work: true }] });
check("a file that is being read can't be corrected meanwhile", !/<button/.test(results()) && /being read again/.test(results()));
show({ folder: "", folder_problem: "There is no space left on the disk." });
check("if the files couldn't be put into the folder, it says so, and that they are safe", $("folder-line").hidden
  && /couldn't be put into your folder\. There is no space left on the disk\. They are safe here/.test($("folder-problem").textContent));

// --- downloads ---------------------------------------------------------------------------------------- //
show({});
for (const kind of kinds) $(`dl-${kind}`).checked = kind === "txt" || kind === "html";
page.answer = () => ({ ok: true });
page.requests.length = page.made.length = 0;
$("dl-selected").onclick();
await page.settle();
const links = () => page.made.filter((el) => el.clicks).map((el) => el.href);
equal("it asks first whether the download will work", page.requests.map((r) => r.url), ["/api/download/j1.zip?types=txt,html&probe=1"]);
equal("then gets what was ticked", links(), ["/api/download/j1.zip?types=txt,html"]);
page.made.length = 0;
page.answer = () => page.refuse(507, "Not enough free disk space.");
$("dl-selected").onclick();
await page.settle();
check("a full disk is a message, not a broken file", $("download-note").textContent === "Not enough free disk space." && !links().length);
for (const kind of kinds) $(`dl-${kind}`).checked = false;
$("dl-selected").onclick();
await page.settle();
check("nothing ticked", /Tick at least one/.test($("download-note").textContent) && !links().length);

// --- starting one, and coming back to it ------------------------------------------------------------------ //
page.answer = (method, url) => ({
  "/api/process": { job_id: "j1" }, "/api/jobs/j1": job({ status: "running", done_units: 0 }), "/api/clear": { ok: true },
}[url]);
run("location").hash = "";
await page.settle();
await run("transcribe")();
check("without files it says what is missing, and leads there",
  /Add some scans first\. See step 2\./.test($("read-problem").textContent) && run("document.activeElement") === $("browse"));
run("staged.push({ id: 'a', name: 'a.tif', pages: 2, has_text: true })");
run("showFiles()");
$("skip-overlay").checked = true;
page.requests.length = 0;
await run("transcribe")();
await page.settle();
const [start] = page.requests.filter((r) => r.url === "/api/process");
equal("it is started with the files on the list", start.body, { file_ids: ["a"], skip_existing_text_overlay: true });
check("which makes room for others", run("staged").length === 0);
check("and its page opens", run("location").hash === "#job=j1" && $("home").hidden && !$("batch").hidden && title().startsWith("0 of 2 read"), title());
run("location").hash = "";
await page.settle();
check("the way back leads to the start page", !$("home").hidden && $("batch").hidden && title() === "CursBreaker");
page.answer = (method, url) => (url === "/api/jobs/gone" ? page.refuse(404, "This batch isn't there any more.") : undefined);
run("location").hash = "job=gone";
await page.settle();
check("an old address says so", !$("home").hidden && /isn't there any more/.test($("open-problem").textContent));

// --- earlier work --------------------------------------------------------------------------------------------- //
const short = (changes) => run("shortState")(sample("jobs").jobs.map((j) => ({ ...j, ...changes }))[0]);
equal("how far each batch is, in a few words", [short({}), short({ checked: 1 }), short({ checked: 2 }),
  short({ status: "running", done_units: 1 }), short({ status: "stopped", done_units: 1, unfinished: true })],
["2 pages.", "2 pages, 1 checked.", "2 pages, all checked.", "Being read: 1 of 2 pages.", "Not finished: 1 of 2 pages read."]);

// --- the program behind the page has ended --------------------------------------------------------------------- //
page.offline = true;
await page.passTime(10000);
check("one or two answers that don't come mean nothing", $("gone").hidden);
await page.passTime(5000);
check("after that, it says that the program has ended", !$("gone").hidden);
page.offline = false;
await page.passTime(5000);
check("and starts afresh when it is back", $("gone").hidden && page.reloaded === true);
