"use strict";
// The start page's last step and the list of earlier work, and the page of one batch.
// Which of the two is shown goes by the address (#job=...), so that the browser's
// back button works.

let job = null;       // the batch that is shown, as the server last described it
let following = null;

const isBusy = (j) => j.status === "running" || j.status === "waiting";

// ---- step 3: what it costs, and the start --------------------------------------- //

let pricing = null;
function showPrice() {
  clearTimeout(pricing);
  $("price-details").hidden = true;
  if (!staged.length) { $("price").textContent = ""; return; }
  pricing = setTimeout(async () => {
    const ids = staged.map((f) => f.id);
    try {
      const estimate = await api("POST", "/api/estimate", { file_ids: ids });
      if (String(ids) !== String(staged.map((f) => f.id))) return;  // it has changed since
      $("price").textContent = priceText(estimate);
      $("price-basis").innerHTML = priceBasis(estimate);
      $("price-details").hidden = !estimate.billable || estimate.on_plan;
    } catch (e) {
      $("price").textContent = "";
    }
  }, 250);
}

// One line that says what it will cost: always marked as an estimate.
function priceText(e) {
  const pages = count(e.pages, "page");
  if (!e.billable) return `${pages}. This is free.`;
  if (e.on_plan) return `${pages}. There is nothing to pay: it counts toward the limits of your ChatGPT plan.`;
  if (e.cost_low === null) {
    return `${pages}. CursBreaker doesn't know the price of ${e.model_label}.`;
  }
  const sum = e.cost_high === null
    ? `${money(e.cost_low)} or more` : about(moneyRange(e.cost_low, e.cost_high));
  if (!e.free_possible) return `${pages}. Estimated cost: ${sum}.`;
  const days = e.free_per_day ? Math.ceil(e.pages / e.free_per_day) : 1;
  return `${pages}. This is free with a free ${e.company} key`
    + (days > 1 ? `, but takes about ${days} days: ${e.company} reads about ${number(e.free_per_day)} pages a day for free.` : ".")
    + ` If you have turned on billing at ${e.company}, the estimated cost is ${sum}.`;
}

function priceBasis(e) {
  return `${escapeHtml(e.model_label)} reads the pages. The sum goes by the size of your pages and by `
    + `${escapeHtml(e.company)}'s prices as of ${escapeHtml(e.prices_as_of)}. It can only be an estimate: `
    + "a page with much writing costs more than one with little, and a page that is written on both ways, "
    + "down and across, is read twice. "
    + `<a href="${escapeHtml(e.pricing_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(e.company)}'s own price list (in a new tab)</a>`;
}

// PDFs that can be searched already don't have to get our text on top.
function showSkipOverlay() {
  const n = staged.filter((f) => f.has_text).length;
  const pdf = !(settings.outputs || []).length || settings.outputs.includes("pdf");
  $("skip-overlay-wrap").hidden = !(n && pdf);
  $("skip-overlay-label").textContent = n === 1
    ? "One of the PDF files can be searched already. Leave its own text as it is, and don't put the new text into it."
    : `${number(n)} of the PDF files can be searched already. Leave their own text as it is, and don't put the new text into them.`;
}

async function transcribe() {
  const problem = $("read-problem");
  problem.textContent = "";
  if (keyState === "rejected") await checkKey();  // a new key can take a minute to work
  if (!readyToRead()) {
    problem.textContent = `${isSetUp() ? `${service().label} doesn't accept your key.` : whatIsMissing()} See step 2.`;
    startChoosing();
    return;
  }
  if (fetching) {
    problem.textContent = "Some scans are still on their way. Wait until they are here, or stop getting them in step 1.";
    $("fetch-stop").focus();
    return;
  }
  if (!staged.length) {
    problem.textContent = "Add some scans first. See step 1.";
    $("browse").focus();
    return;
  }
  $("transcribe").disabled = true;
  try {
    const { job_id } = await api("POST", "/api/process", {
      file_ids: staged.map((f) => f.id),
      skip_existing_text_overlay: !$("skip-overlay-wrap").hidden && $("skip-overlay").checked,
    });
    await unstage();
    location.hash = `job=${job_id}`;
  } catch (e) {
    problem.textContent = why(e);
  } finally {
    $("transcribe").disabled = false;
  }
}

// ---- earlier work ---------------------------------------------------------------- //

let refreshing = null;
async function showEarlier() {
  clearTimeout(refreshing);
  if ($("home").hidden) return;
  let earlier = [];
  try { earlier = (await api("GET", "/api/jobs")).jobs; } catch (e) { /* see heartbeat() */ }
  // What isn't finished comes first.
  earlier.sort((a, b) => Number(!isBusy(a)) - Number(!isBusy(b)) || Number(b.unfinished) - Number(a.unfinished));
  redraw($("earlier"), earlier.map((j) => `
    <li data-id="${j.id}"><a href="#job=${j.id}">${escapeHtml(j.name)}</a>
      <span class="hint">${escapeHtml(day(j.started))}. ${escapeHtml(shortState(j))}</span>
      ${isBusy(j) ? "" : `<button class="rm" type="button" aria-label="Remove ${escapeHtml(j.name)} from this list">&times;</button>`}</li>`).join(""));
  $("earlier-hint").textContent = earlier.length
    ? "The last ten finished batches stay here, to go on correcting them."
    : "Nothing yet. What you transcribe is listed here, so that you can go on with it another day.";
  if (earlier.some(isBusy)) refreshing = setTimeout(showEarlier, 3000);
}

// How far a batch is, in a few words.
function shortState(j) {
  const read = `${number(j.done_units)} of ${count(j.total_units, "page")}`;
  if (j.status === "waiting") return `Waiting: ${read} read.`;
  if (j.status === "running") return `Being read: ${read}.`;
  if (j.status !== "done") return j.total_units ? `Not finished: ${read} read.` : "Not finished.";
  if (j.content_type === "own" && j.unfinished) return `${number(j.with_text)} of ${count(j.total_units, "page")} typed.`;
  if (j.checked && j.checked === j.with_text) return `${count(j.total_units, "page")}, all checked.`;
  return count(j.total_units, "page") + (j.checked ? `, ${number(j.checked)} checked.` : ".");
}

async function removeEarlier(row) {
  const name = row.querySelector("a").textContent;
  if (!confirm(`Remove “${name}” from this list? The finished files stay in your folder, but you can't go on correcting them here.`)) return;
  const at = [...$("earlier").children].indexOf(row);
  try { await api("DELETE", `/api/jobs/${row.dataset.id}`); }
  catch (e) { $("open-problem").textContent = why(e); return; }
  await showEarlier();
  const rows = $("earlier").children;
  const next = rows[Math.min(at, rows.length - 1)];
  (next ? next.querySelector("a") : $("earlier-heading")).focus();
  announce(`${name} is off the list.`);
}

// Scans together with the .hocr files that were made from them.
async function openFinished(files) {
  $("open-problem").textContent = "";
  if (!files.length) return;
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  try {
    const { job_id, left_out } = await api("POST", "/api/open", form);
    alone = { id: job_id, files: left_out };
    location.hash = `job=${job_id}`;
  } catch (e) {
    $("open-problem").textContent = why(e);
  }
}
let alone = { id: "", files: [] };  // files without their other half, in the last batch opened

// ---- the page of one batch --------------------------------------------------------- //

// Show the start page, or the batch in the address.
async function showView() {
  const [, id] = location.hash.match(/^#job=(\w+)/) || [];
  if (id) sessionStorage.removeItem(LEFT_WAITING);
  clearTimeout(following);
  $("home").hidden = Boolean(id);
  $("batch").hidden = !id;
  job = null;
  if (id) await follow(id);
  else { document.title = "CursBreaker"; showEarlier(); }
  window.scrollTo(0, 0);
}

let pace = null;      // when pages were read, to say how long the rest will take
let told = -1;        // the last quarter that was announced

async function follow(id) {
  pace = null; told = -1;
  try { showBatch(await api("GET", `/api/jobs/${id}`)); }
  catch (e) {
    location.hash = "";
    $("open-problem").textContent = why(e);
    return;
  }
  if (isBusy(job)) followOn(id);
}

function followOn(id) {
  clearTimeout(following);
  following = setTimeout(async () => {
    try {
      const now = await api("GET", `/api/jobs/${id}`);
      if (!job || job.id !== id) return;  // they have left the page
      const before = job;
      showBatch(now);
      tellChanges(before, now);
      if (!isBusy(now)) return;
    } catch (e) { /* see heartbeat() */ }
    if (job && job.id === id) followOn(id);
  }, 1000);
}

// Say what is worth hearing: each quarter, and the end. A wait says so by itself.
function tellChanges(before, now) {
  const quarter = now.total_units ? Math.floor((4 * now.done_units) / now.total_units) : 0;
  if (!isBusy(now)) announce(`${now.name}: ${batchState(now)}`);
  else if (now.status === "running" && quarter > told && 0 < quarter && quarter < 4 && now.total_units > 3) announce(batchState(now));
  told = Math.max(told, quarter);
  // The button to stop is gone now. Don't leave anyone with nothing in focus.
  if (isBusy(before) && !isBusy(now) && document.activeElement === document.body) $("batch-heading").focus({ preventScroll: true });
}

function batchState(j) {
  const { total_units: total, done_units: done, failed } = j;
  const read = `${number(done)} of ${count(total, "page")}`;
  if (j.status === "running" && !total) return "Getting your files ready…";
  if (j.status === "running" && done === total) return "All pages have been read. Your files are being made…";
  if (j.status === "running") return `${read} read. ${timeLeft(j)}`.trim();
  if (j.status === "waiting") return `Waiting. ${read} read so far.`;
  if (j.status === "error") return `It had to stop. ${j.error}`;
  if (j.status === "stopped") return total ? `Stopped. ${read} read.` : "Stopped before the first page.";
  if (j.content_type === "own") {
    return j.unfinished ? `${number(j.with_text)} of ${count(total, "page")} have their text.` : "All pages have their text.";
  }
  if (failed) return `Finished, but ${count(failed, "page")} of ${number(total)} couldn't be read.`;
  return total === 1 ? "Finished. The page has been read." : `Finished. All ${number(total)} pages have been read.`;
}

// The same in two words, for the title of the page: it shows how far things are while
// the person is doing something else.
function inTitle(j) {
  if (j.status === "running") return `${number(j.done_units)} of ${number(j.total_units)} read`;
  if (j.status === "waiting") return "Waiting";
  if (j.status !== "done") return "Stopped";
  return j.content_type === "own" && j.unfinished ? `${number(j.with_text)} of ${number(j.total_units)} typed` : "Finished";
}

// How long the rest will take, by the pages that were read while this page was open.
function timeLeft(j, now = Date.now()) {
  if (!pace || pace.id !== j.id || j.done_units < pace.from) pace = { id: j.id, from: j.done_units, since: now, last: now, done: j.done_units };
  if (j.done_units > pace.done) Object.assign(pace, { done: j.done_units, last: now });
  if (pace.done - pace.from < 2) return "";
  const minutes = ((pace.last - pace.since) / (pace.done - pace.from)) * (j.total_units - j.done_units) / 60000;
  if (minutes < 1.5) return "About a minute left.";
  if (minutes < 90) return `About ${Math.round(minutes)} minutes left.`;
  return `About ${Math.round(minutes / 60)} hours left.`;
}

function showBatch(j) {
  job = j;
  const state = batchState(j);
  $("batch-heading").textContent = j.name;
  $("batch-state").textContent = state;
  document.title = `${inTitle(j)}: ${j.name} - CursBreaker`;

  $("progress").hidden = !isBusy(j);
  $("progress").setAttribute("aria-valuemax", String(j.total_units || 1));
  $("progress").setAttribute("aria-valuenow", String(j.done_units));
  $("progress").setAttribute("aria-valuetext", state);
  $("progress-bar").style.width = `${j.total_units ? (100 * j.done_units) / j.total_units : 0}%`;

  showWaiting(j.waiting);
  $("stop").hidden = !isBusy(j);
  $("stop").disabled = false;
  const again = j.status === "stopped" || j.status === "error" ? "Carry on"
    : j.status === "done" && j.failed ? `Try ${j.failed === 1 ? "that page" : "those pages"} again` : "";
  $("carry-on").hidden = !again;
  $("carry-on").textContent = again;
  showResults(j);
  showLog(j);
}

function showWaiting(waiting) {
  const box = $("waiting");
  if (waiting) {
    // Only what is new, or it would be read out again and again.
    const until = !waiting.until ? "" : `It tries again by itself at ${clock(waiting.until)}. Leave CursBreaker open until then, or come back and press “Carry on”.`;
    if ($("waiting-why").textContent !== waiting.message) $("waiting-why").textContent = waiting.message;
    if ($("waiting-until").textContent !== until) $("waiting-until").textContent = until;
    $("waiting-link").hidden = !waiting.link;
    $("waiting-link").href = waiting.link || "#";
    $("waiting-link").textContent = { credit: "See your account (in a new tab)", tomorrow: "Manage usage (in a new tab)" }[waiting.kind]
      || "See the page for keys (in a new tab)";
    $("waiting-key").hidden = !["key", "credit", "tomorrow", "refused", "model"].includes(waiting.kind);
  }
  box.hidden = !waiting;
}

// "Use another key or service" leads to step 2 on the start page. Once that is done,
// it leads back, and the batch goes on. (To sign in, the person even leaves the page.)
const LEFT_WAITING = "cb.left-waiting";
async function goOnWaiting() {
  const id = sessionStorage.getItem(LEFT_WAITING);
  if (!id) { goOn(); return; }
  try { await api("POST", `/api/jobs/${id}/try-again`); } catch (e) { /* its page shows how it is */ }
  location.hash = `job=${id}`;
}

// ---- its files ------------------------------------------------------------------------ //

const KINDS = { txt: "Text", html: "Web page", pdf: "Searchable PDF", hocr: "hOCR", alto: "ALTO" };

// How far checking a file has got: "12 of 36 lines checked. 2 to look at."
function checkingText(result) {
  const sum = (key) => result.pages.reduce((n, page) => n + page[key], 0);
  return [
    `${count(result.n_pages, "page")}, ${count(sum("lines"), "line")}.`,
    sum("checked") ? `${number(sum("checked"))} checked.` : "",
    sum("doubts") ? `${count(sum("doubts"), "line")} to look at.` : "",
  ].filter(Boolean).join(" ");
}

const typingText = (result) =>
  `${number(result.pages.filter((page) => page.lines).length)} of ${count(result.n_pages, "page")} have their text.`;

// Which pages couldn't be read, those with the same reason together.
function problemsText(result) {
  const byReason = new Map();
  for (const { page, why: reason } of result.problems) {
    byReason.set(reason, [...(byReason.get(reason) || []), page]);
  }
  return [...byReason].map(([reason, pages]) => {
    const which = result.n_pages === 1 ? "It" : pages.length === 1 ? `Page ${pages[0]}` : `Pages ${list(pages.map(String))}`;
    return `${which} couldn't be read. ${reason}`;
  });
}

function showResults(j) {
  $("finished-files").hidden = !j.results.length;
  if (!j.results.length) return;
  $("folder-line").hidden = !j.folder;
  $("folder-name").textContent = j.folder;
  $("folder-where").textContent = (j.folder_problem ? "Those that could be saved are" : "They are saved")
    + (j.folder_in_cloud ? " in the cloud, in" : " on this computer in");
  $("open-folder").hidden = j.folder_in_cloud;
  $("save-again").hidden = !j.folder_problem || isBusy(j);
  $("folder-problem").hidden = !j.folder_problem;
  $("folder-problem").textContent = j.folder_problem
    && `Your files couldn't be put into your folder. ${j.folder_problem} They are safe here in the meantime.`;
  $("batch-cost").textContent = costText(j.tokens, isBusy(j));

  const typing = j.content_type === "own";
  redraw($("results"), (alone.id === j.id && alone.files.length
    ? `<li class="problem">Left out, because the scan or its .hocr file is missing: ${escapeHtml(list(alone.files))}.</li>` : "")
    + j.results.map((r, i) => `
    <li class="result" data-at="${i}">
      <h4>${escapeHtml(r.source_name)}</h4>
      ${r.pages.length ? `<p class="hint">${escapeHtml(typing ? typingText(r) : checkingText(r))}</p>` : ""}
      ${problemsText(r).map((text) => `<p class="problem">${escapeHtml(text)}</p>`).join("")}
      ${r.error && !r.problems.length ? `<p class="problem">${escapeHtml(r.error)}</p>` : ""}
      ${r.in_work ? `<p class="hint">It is being read again at the moment.</p>` : r.pages.length ? `
      <button class="btn" type="button" data-do="review" aria-label="${typing ? "Type or paste the text of" : "Check and correct"} ${escapeHtml(r.source_name)}">${typing ? "Type or paste the text" : "Check and correct"}</button>` : ""}
    </li>`).join(""));

  const kinds = Object.keys(KINDS).filter((kind) => j.results.some((r) => r[kind]));
  $("downloads").hidden = !kinds.length;
  $("dl-types-fieldset").hidden = kinds.length < 2;
  for (const kind of Object.keys(KINDS)) {
    $(`dl-${kind}`).parentElement.hidden = $(`about-${kind}`).hidden = !kinds.includes(kind);
  }
  redraw($("dl-files"), j.results.map((r) => `<li>${escapeHtml(r.source_name)}: `
    + Object.keys(KINDS).filter((kind) => r[kind]).map((kind) =>
      `<a href="${escapeHtml(r[kind])}" aria-label="${KINDS[kind]} of ${escapeHtml(r.source_name)}">${KINDS[kind]}</a>`).join(" ")
    + "</li>").join(""));
}

// What it did cost, by what the service says it used. While pages are still being read,
// that is only the sum so far.
function costText({ calls, cost, free_possible, on_plan }, unfinished = false) {
  if (!calls) return "";
  const soFar = unfinished ? " so far" : "";
  if (on_plan === "all") return "This was part of your ChatGPT plan.";
  if (on_plan === "some" && cost !== null) return `Actual cost${soFar}: ${about(money(cost))}. The rest was part of your ChatGPT plan.`;
  if (cost === null) return "CursBreaker doesn't know what this has cost.";
  return free_possible ? `This was free if you have a free key. If you pay for it, the actual cost${soFar} is ${about(money(cost))}.`
    : `Actual cost${soFar}: ${about(money(cost))}.`;
}

// The same for people who want to know exactly.
const usageText = (t) => (t.calls
  ? `${list(t.models)} ${t.models.length > 1 ? "have" : "has"} read ${count(t.input, "token")} and written ${number(t.output)}, `
    + (t.thinking ? `${number(t.thinking)} more of them for thinking, ` : "")
    + `in ${count(t.calls, "answer")}. The cost goes by prices as of ${t.prices_as_of}.` : "");

function openResult(button) {
  const at = Number(button.closest("[data-at]").dataset.at), id = job.id;
  openReview(job.results[at], async (later) => {
    // Put the corrections into the person's folder.
    let now = null;
    try { now = await api("POST", `/api/jobs/${id}/save`); }
    catch (e) { /* see heartbeat() */ }
    if (!job || job.id !== id) return;  // they have left the page
    if (now) showBatch(now);
    const again = $("results").querySelector(`[data-at="${at}"] button`);
    if (again && !later) again.focus();
    if (isBusy(job)) followOn(id);
  }, job.content_type === "own");
}

// ---- downloads ---------------------------------------------------------------------------- //

// Have the server get a download ready first: corrections go into the files at this
// point, and what is in the way, such as a full disk, can be said here.
async function download(url) {
  $("download-note").textContent = "";
  try {
    await api("GET", `${url}${url.includes("?") ? "&" : "?"}probe=1`);
  } catch (e) {
    $("download-note").textContent = why(e);
    return;
  }
  const link = document.createElement("a");
  link.href = url;
  link.download = "";
  document.body.append(link);
  link.click();
  link.remove();
}

function downloadAll() {
  const kinds = Object.keys(KINDS).filter((kind) => !$(`dl-${kind}`).parentElement.hidden && $(`dl-${kind}`).checked);
  if (!kinds.length) { $("download-note").textContent = "Tick at least one kind of file."; return; }
  download(`/api/download/${job.id}.zip?types=${kinds.join(",")}`);
}

// ---- what has happened ----------------------------------------------------------------------- //

// The server keeps the latest lines and counts all there ever were (log_total). Add
// those that aren't here yet.
function showLog(j) {
  $("batch-usage").textContent = usageText(j.tokens);
  const log = $("activity-log");
  const first = j.log_total - j.log.length;  // how many it has let go of
  let here = Number(log.dataset.shown || 0);
  if (log.dataset.job !== j.id || j.log_total < here) { log.replaceChildren(); here = 0; }
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight <= 4;  // else they are reading
  for (let i = Math.max(here, first) - first; i < j.log.length; i++) {
    const line = document.createElement("li");
    line.textContent = j.log[i];
    log.appendChild(line);
  }
  log.dataset.shown = String(j.log_total);
  log.dataset.job = j.id;
  if (atEnd) log.scrollTop = log.scrollHeight;
}

// ---- wiring ------------------------------------------------------------------------------------ //

async function tellBatch(what) {
  const id = job.id;
  try { showBatch(await api("POST", `/api/jobs/${id}/${what}`)); }
  catch (e) { announce(why(e)); return; }
  if (isBusy(job)) followOn(id);
}

function wireApp() {
  $("transcribe").onclick = transcribe;
  whenFilesChange.push(showPrice, showSkipOverlay, () => { $("read-problem").textContent = ""; });
  whenSettingsChange.push(showPrice, showSkipOverlay);

  $("earlier").addEventListener("click", (e) => {
    const button = e.target.closest(".rm");
    if (button) removeEarlier(button.closest("li"));
  });
  $("open-finished").onclick = () => $("finished-input").click();
  $("finished-input").addEventListener("change", (e) => {
    const chosen = [...e.target.files];
    e.target.value = "";
    openFinished(chosen);
  });

  $("stop").onclick = () => {
    $("stop").disabled = true;
    announce("Stopping, once the page that is being read has come back.");
    tellBatch("stop").then(() => { $("batch-heading").focus(); });
  };
  $("try-again").onclick = () => tellBatch("try-again").then(() => { $("batch-heading").focus(); });
  $("carry-on").onclick = () => tellBatch("continue").then(() => { $("batch-heading").focus(); });
  $("waiting-key").onclick = () => {
    sessionStorage.setItem(LEFT_WAITING, job.id);
    location.hash = "";
    startChoosing();
  };
  afterChoosing = goOnWaiting;
  $("save-again").onclick = async () => {
    $("save-again").disabled = true;
    announce("Saving…");
    await tellBatch("save");
    $("save-again").disabled = false;
    if ($("save-again").hidden) { announce("Your files are saved."); $("files-ready").focus(); }
  };
  $("open-folder").onclick = async () => {
    try { await api("POST", `/api/jobs/${job.id}/open-folder`); }
    catch (e) { $("folder-problem").hidden = false; $("folder-problem").textContent = why(e); }
  };
  $("results").addEventListener("click", (e) => {
    const button = e.target.closest("[data-do=review]");
    if (button) openResult(button);
  });
  $("dl-selected").onclick = downloadAll;
  $("dl-files").addEventListener("click", (e) => {
    const link = e.target.closest("a");
    if (link) { e.preventDefault(); download(link.getAttribute("href")); }
  });

  document.querySelector(".skip-link").addEventListener("click", (e) => {
    e.preventDefault();  // the address says which batch is shown
    $("main").focus();
  });
  window.addEventListener("hashchange", async () => {
    await showView();
    $(job ? "batch-heading" : "who-heading").focus({ preventScroll: true });
  });
}

// ---- the program behind the page ------------------------------------------------------------------ //

// The program ends by itself some time after the last page of it has been closed. This
// tells it that there still is one; and the person, if the program has ended.
let unanswered = 0;
async function heartbeat() {
  try {
    await fetch("/api/heartbeat", { method: "POST", keepalive: true });
    // It was started again, and doesn't know which files had been added.
    if (unanswered > 2 && !document.querySelector("dialog[open]")) location.reload();
    unanswered = 0;
  } catch (e) { unanswered++; }
  $("gone").hidden = unanswered <= 2;
}

async function init() {
  heartbeat();
  setInterval(heartbeat, 5000);
  window.addEventListener("pagehide", (e) => {
    if (!e.persisted) navigator.sendBeacon("/api/heartbeat?bye=true");
  });
  wireDialogs();
  wireLook();
  wireSettings();
  wireFiles();
  wireApp();
  const cameTo = location.hash;
  await loadSettings();
  await loadFiles();
  await showView();
  if (/^#sign/.test(cameTo)) backFromSignIn(cameTo);
}
init();
