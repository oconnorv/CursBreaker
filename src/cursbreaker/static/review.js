"use strict";
// The correction screen: the scan on one side and, on the other, every line's
// piece of the scan directly above its text. Edits are saved as they are made.
// They are put into the finished files when the screen is closed.

let review = null;    // what is open: the file, which of its pages, and that page's lines
let current = null;   // the line being worked on
let drawing = null;   // the box being drawn for a line, if any
let unsaved = false;  // there are edits the server doesn't have yet
let saving = null;    // the request sending them, if there is one
let saveTimer = null;
const asking = new Set();  // pages that are being read again, or get another text

const rowOf = (line) => $("review-lines").querySelector(`[data-id="${line.id}"]`);
const fieldOf = (line) => rowOf(line).querySelector(".line-text");
const markedOf = (line) => rowOf(line).querySelector(".strip .marked");
const lineOf = (el) => {
  const row = el.closest("[data-id]");
  return row && review.lines.find((l) => l.id === Number(row.dataset.id));
};
const written = (lines) => lines.filter((l) => l.text.trim());
// A box once the page has been turned clockwise about its top left corner. Turned
// by a line's `turned`, any line runs from left to right.
const turnBox = ([x0, y0, x1, y1], by) =>
  by ? turnBox([-y1, x0, -y0, x1], by - 90) : [x0, y0, x1, y1];

function tell(message) {
  $("review-saving").hidden = true;
  $("review-status").textContent = message;
}

// ---- opening, turning pages, closing ------------------------------------ //

// `file` is one of a job's results. Its page counts are kept up to date here.
// `onClose` is called when everything is saved and the screen is closed, and with
// `true` if something still came in after that. `typing`: the person types the text.
async function openReview(file, onClose, typing = false) {
  review = { file, onClose, index: 0, lines: [], zoom: 1 };
  $("review-title").textContent = file.source_name;
  $("review-turn").hidden = file.pages.length < 2;
  $("review-progress").hidden = file.pages.length > 1;  // the list of pages says it
  $("review-page").replaceChildren(...file.pages.map(() => document.createElement("option")));
  $("review-lines").replaceChildren();
  $("review-sheet").replaceChildren();
  tell("");
  showWholePage(false);
  $("review").showModal();
  // Carry on where typing or checking stopped.
  const empty = typing ? file.pages.findIndex((p) => !p.lines) : -1;
  await showPage(empty >= 0 ? empty : Math.max(0, file.pages.findIndex((p) => p.checked < p.lines)));
}

async function showPage(index) {
  stopDrawing(false);
  let page = null;
  if (await settled()) {  // if not, the status says why, and this page stays
    try { page = await api("GET", review.file.pages[index].url); }
    catch (e) { tell("That page can't be opened. " + e.message); }
  }
  if (page) {
    review.index = index;
    showText(page);
  }
  showProgress();
}

// Show what the server has of the page: its lines, or where to type them if it has none.
function showText(page) {
  Object.assign(review, page);
  current = null;
  $("review-sheet").setAttribute("viewBox", `0 0 ${page.width} ${page.height}`);
  $("review-sheet").innerHTML = `${scan()}<g id="review-boxes"></g>`;
  $("review-lines").replaceChildren(...page.lines.map(lineRow));
  numberLines();
  drawBoxes();
  $("review-problem").textContent = page.problem && `This page couldn't be read. ${page.problem}`;
  $("review-other").hidden = !page.other;
  $("review-other-note").textContent = page.other === "earlier"
    ? "This is the new text of this page. The earlier one is kept, with your corrections."
    : "This is the earlier text of this page. The newer one is kept, too.";
  $("review-switch-text").textContent = page.other === "earlier" ? "Go back to the earlier text" : "Go to the newer text";
  $("again").open = false;
  $("again-title").textContent = page.lines.length ? "This page came out badly?" : "Have an AI service read it";
  $("review-lines").inert = asking.has(pageUrl());
  $("own-text-field").value = kept(TYPED + pageUrl());
  typeText(!page.lines.length || notOnPage());
  const next = page.lines.find((l) => !l.checked) || page.lines[0];
  if ($("own-text").hidden) goTo(next); else $("own-text-field").focus();
}

async function closeReview() {
  if (!(await settled()) && !confirm(
    $("review-status").textContent + "\n\nClose anyway and lose the changes that aren't saved?"
  )) return;
  unsaved = false;
  $("review").close();
}

function countPage(page, lines) {
  page.lines = written(lines).length;
  page.checked = written(lines).filter((l) => l.checked).length;
  page.doubts = written(lines).filter((l) => l.doubt && !l.checked).length;
  return page;
}

function showProgress() {
  const { file, index, lines } = review;
  const page = countPage(file.pages[index], lines);
  $("review-progress").textContent = `${page.checked} of ${page.lines} lines checked`;
  file.pages.forEach((p, i) => {
    $("review-page").options[i].textContent = `Page ${i + 1} of ${file.pages.length}: `
      + (p.lines ? `${p.checked} of ${p.lines} checked` : "no text yet") + (p.doubts ? `, ${p.doubts} to look at` : "");
  });
  $("review-page").selectedIndex = index;
  $("review-prev").disabled = index === 0;
  $("review-next").disabled = index === file.pages.length - 1;
}

// ---- saving -------------------------------------------------------------- //

const pageAsEdited = () => ({
  lines: review.lines.map(
    ({ id, text, box, turned, checked }) => ({ id, text, box, turned, checked })),
});

// The person has changed `line`, which also means they have looked at it.
function edited(line, checked = true) {
  line.checked = checked;
  rowOf(line).querySelector(".line-checked input").checked = checked;
  rowOf(line).classList.toggle("doubtful", Boolean(line.doubt) && !checked);
  unsaved = true;
  $("review-saving").hidden = false;
  $("review-status").textContent = "";
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 700);
  showProgress();
  drawBoxes();
}

// Save now. One request at a time; edits made during it go in another straight
// after. Resolves to whether the server has everything.
function save() {
  clearTimeout(saveTimer);
  saving = saving || send().finally(() => { saving = null; });
  return saving;
}

async function send() {
  while (unsaved) {
    const page = pageAsEdited();
    unsaved = false;
    try {
      update(await api("PUT", pageUrl(), page), page.lines);
    } catch (e) {
      unsaved = true;
      saveTimer = setTimeout(save, 5000);
      tell(`${e instanceof TypeError ? "Not saved. " : ""}${why(e)} It is tried again every few seconds.`);
      return false;
    }
    if (!unsaved) tell("Saved");
  }
  return true;
}

// Take in what the server worked out for the lines sent: where their words are
// now. Lines edited since are left alone.
function update(page, sent) {
  for (const { id, words, second_reading } of page.lines) {
    const line = review.lines.find((l) => l.id === id);
    const was = sent.find((l) => l.id === id);
    if (line.text !== was.text || line.turned !== was.turned
        || String(line.box) !== String(was.box)) continue;
    Object.assign(line, { words, second_reading });
    showNote(line);
  }
  drawBoxes();
}

// ---- another text for the whole page ------------------------------------- //

// What is typed into the field for the whole page is kept in this browser until it is on
// the page: the power may go. (It is only put on the page as a whole.)
const TYPED = "cb.typed:";  // and the address of the page
const linesIn = (text) => text.split("\n").map((l) => l.trim()).filter(Boolean).join("\n");
const textNow = () => written(review.lines).map((l) => l.text).join("\n");
const notOnPage = () => {
  const text = linesIn($("own-text-field").value);
  return Boolean(text) && text !== linesIn(textNow());
};
const hasTyped = () => $("review").open && !$("own-text").hidden && notOnPage();

// Before the person leaves the page: save its lines, and put text on it that was typed
// for it, whether or not they have pressed the button. Resolves to whether that worked.
const settled = async () => (await save()) && (!hasTyped() || putTextOnPage());

// Show the field to type or paste the text of the page in, instead of its lines.
function typeText(typing) {
  $("own-text").hidden = !typing;
  $("own-text-cancel").hidden = $("own-text-now").hidden = !review.lines.length;
  $("review-help").hidden = typing;
  $("review-lines").hidden = $("review-add").hidden = typing;
  $("again-type-note").hidden = $("again-type").hidden = typing;
  $("own-text-problem").textContent = "";
  $("own-text-picture").href = `${pageUrl()}/image`;
  $("own-text-picture").download = `${review.file.pages[review.index].name.replace(/\.\w+$/, "")}.jpg`;
}

// What it takes to have the page read again: asked for once someone looks there.
async function aboutReadingAgain() {
  if (!$("again").open) return;
  const at = review.index;
  $("again-note").textContent = "";
  $("again-read").hidden = true;
  let e;
  try { e = await api("GET", `${pageUrl()}/again`); }
  catch (error) { $("again-note").textContent = why(error); return; }
  if (at !== review.index) return;
  $("again-read").hidden = !e.ready;
  $("again-note").textContent = !e.ready
    ? `${e.provider_label} can read it, but isn't set up yet. See step 2 on the start page.`
    : `${e.provider_label} can read it${e.again ? " again" : ""}${e.stronger ? ", with a stronger model" : ""}. `
      + priceOfOne(e)
      + (review.lines.length ? " The text you have now is kept, too." : "");
}

function priceOfOne(e) {
  if (e.on_plan) return "It counts toward the limits of your ChatGPT plan.";
  if (e.cost_low === null) return "CursBreaker doesn't know what that costs.";
  const sum = e.cost_high === null ? `${money(e.cost_low)} or more` : about(moneyRange(e.cost_low, e.cost_high));
  if (e.free_possible) return `That is free with a free ${e.company} key. Otherwise the estimated cost is ${sum}.`;
  return `Estimated cost: ${sum}` + (e.or_free ? `, or nothing with a free ${e.company} key: then a smaller model reads it.` : ".");
}

// Have the server give this page another text, and show it. That can take a while, and
// the person may go on to another page meanwhile, or close the screen. Resolves to
// whether it worked.
async function anotherText(what, button, waiting, done) {
  const url = pageUrl(), { index, file, onClose } = review;
  if (asking.has(url)) { tell("This page is still being read."); return false; }
  asking.add(url);
  let page = null, problem = "";
  try {
    if (!(await save())) return false;
    tell(waiting);
    $("review-lines").inert = true;
    page = await what(url);
  } catch (e) { problem = why(e); }
  finally {
    asking.delete(url);
    $("review-lines").inert = asking.has(pageUrl());
  }
  const which = file.pages.length > 1 ? `Page ${index + 1}` : "The page";
  if (!$("review").open) onClose(true);
  else if (pageUrl() === url) {
    if (page) showText(page);
    showProgress();
    tell(page ? done(page, which) : problem);
    if (!page) button.focus();
  } else {
    const known = review.file.pages.find((p) => p.url === url);
    if (page && known) countPage(known, page.lines);
    showProgress();
    tell(page ? done(page, which) : `${which}: ${problem}`);
  }
  return Boolean(page);
}

const readAgain = () => anotherText(
  (url) => api("POST", `${url}/again`), $("again-read"),
  "Reading this page. That can take a minute or two…",
  (page, which) => `${which} has been read.`);

async function putTextOnPage() {
  const text = $("own-text-field").value;
  if (!text.trim()) {
    $("own-text-problem").textContent = "Type or paste the text of this page first.";
    $("own-text-field").focus();
    return false;
  }
  return anotherText(
    async (url) => {
      const page = await api("PUT", `${url}/text`, { text });
      keep(TYPED + url, "");
      return page;
    }, $("own-text-save"), "Finding the place of every word…",
    ({ lines }, which) => (lines.filter((l) => l.doubt === "position").length * 2 > lines.length
      ? `The place of most lines on ${which.toLowerCase()} couldn't be found. Does your text have a line for each line on the page?`
      : `The text is on ${which.toLowerCase()}: ${count(lines.length, "line")}.`));
}

const switchText = () => anotherText(
  (url) => api("POST", `${url}/other`), $("review-switch-text"), "",
  (page) => (page.other === "newer" ? "This is the earlier text." : "This is the newer text."));

async function copyQuestion() {
  try {
    await navigator.clipboard.writeText((await api("GET", "/api/question")).text);
    tell("Copied. Now paste it into the chat.");
  } catch (e) { tell(`It couldn't be copied. ${why(e)}`); }
}

// ---- the list of lines --------------------------------------------------- //

const pageUrl = () => review.file.pages[review.index].url;
const scan = () => `<image href="${pageUrl()}/image"
  width="${review.width}" height="${review.height}" />`;

function lineRow(line) {
  const [x0, y0, x1, y1] = turnBox(line.box, line.turned);
  const pad = (y1 - y0) * 0.2;  // show letters that reach out of the box
  const w = x1 - x0 + 2 * pad, h = y1 - y0 + 2 * pad;
  const li = document.createElement("li");
  li.dataset.id = line.id;
  li.className = "review-line" + (line.doubt && !line.checked ? " doubtful" : "");
  li.innerHTML = `
    <div class="line-body">
      <svg class="strip" viewBox="${x0 - pad} ${y0 - pad} ${w} ${h}" style="aspect-ratio: ${w} / ${h}"
           preserveAspectRatio="xMinYMid meet" aria-hidden="true"
        ><g transform="rotate(${line.turned})">${scan()}<g class="marked"></g></g></svg>
      <div class="line-row">
        <input type="text" class="line-text" dir="auto" spellcheck="false" autocomplete="off"
               autocapitalize="off" aria-describedby="note-${line.id}" />
        <label class="line-checked"><input type="checkbox" /> Checked</label>
      </div>
      <div class="line-tools" role="group">
        <b class="line-number"></b>
        <button type="button" class="btn" data-do="draw">Redraw box</button>
        <button type="button" class="btn" data-do="turn">Turn writing</button>
        <button type="button" class="btn" data-do="add">Add line below</button>
        <button type="button" class="btn" data-do="remove">Remove line</button>
      </div>
      <p class="line-note" id="note-${line.id}"></p>
    </div>
    <p class="line-removed" hidden>Line removed.
      <button type="button" class="btn" data-do="restore">Undo</button></p>`;
  // Only for writing that may not be upright here. The software's own lines are.
  li.querySelector("[data-do=turn]").hidden = !line.guessed && x1 - x0 >= y1 - y0;
  li.querySelector(".line-text").value = line.text;
  li.querySelector(".line-text").setSelectionRange(0, 0);  // reading starts at the first word
  li.querySelector(".line-checked input").checked = line.checked;
  showNote(line, li);
  return li;
}

const DOUBTS = {
  extra: "<b>Needs a look:</b> only one of the two readings found this line, so the text file "
    + "leaves it out until you check it.",
  cut_off: "<b>Needs a look:</b> the AI service stopped after this line. Use Add line below for "
    + "any writing that is missing.",
  position: "<b>Needs a look:</b> its place on the page is a guess.",
  unsure: "<b>Needs a look:</b> some of its words were hard to read.",
};

function showNote(line, row = rowOf(line)) {
  const other = (line.second_reading || []).map(([word, differs]) =>
    differs ? `<mark>${escapeHtml(word)}</mark>` : escapeHtml(word)).join(" ");
  const note = row.querySelector(".line-note");
  note.innerHTML = (DOUBTS[line.doubt] || "") + (other
    ? ` Also read as: <span dir="auto">${other}</span>
       <button type="button" class="btn" data-do="use">Use this</button>` : "");
  note.hidden = !note.innerHTML;
}

function numberLines() {
  [...$("review-lines").children].forEach((row, i) => {
    row.querySelector(".line-text").setAttribute("aria-label", `Line ${i + 1}`);
    row.querySelector(".line-tools").setAttribute("aria-label", `Line ${i + 1}`);
    row.querySelector(".line-number").textContent = `Line ${i + 1}`;
  });
}

function goTo(line) {
  fieldOf(line).focus({ preventScroll: true });
  rowOf(line).scrollIntoView({ block: "center" });
}

// Go to the next line, or the one before. Past the last, offer the next page.
function step(line, by) {
  const rest = by > 0 ? review.lines.slice(review.lines.indexOf(line) + 1)
    : review.lines.slice(0, review.lines.indexOf(line)).reverse();
  const next = rest.find((l) => l.removed === undefined);
  if (next) goTo(next);
  else if (by > 0) $($("review-next").disabled ? "review-close" : "review-next").focus();
}

// Which word of the line the cursor is in. The boxes don't fit the text while an
// added or removed space is still on its way to the server: then none is.
function wordAtCursor() {
  if (!current || current.removed !== undefined) return null;
  const words = current.text.trim().split(/\s+/);
  if (words.length !== (current.words || []).length) return null;
  const field = fieldOf(current);
  const before = field.value.slice(0, field.selectionStart).trimStart();
  return current.words[Math.min(before.split(/\s+/).length, words.length) - 1];
}

// Select the word written at a point on the page, so that typing replaces it.
function pickWord(line, [x, y]) {
  const words = [...line.text.matchAll(/\S+/g)];
  if (words.length !== (line.words || []).length) return;
  const [at] = turnBox([x, y, x, y], line.turned);
  const away = line.words.map((box) => {
    const [x0, , x1] = turnBox(box, line.turned);
    return Math.max(x0 - at, at - x1, 0);
  });
  const { index, 0: word } = words[away.indexOf(Math.min(...away))];
  fieldOf(line).setSelectionRange(index, index + word.length);
  drawBoxes();
}

const ACTIONS = {
  use(line) {
    const field = fieldOf(line);
    const text = line.second_reading.map(([word]) => word).join(" ");
    field.focus();
    field.select();
    // As if typed, so that the browser's own undo takes it back.
    if (!document.execCommand("insertText", false, text)) {
      field.value = line.text = text;
      edited(line);
    }
  },
  draw: startDrawing,
  turn(line) {
    Object.assign(line, { turned: (line.turned + 90) % 360, guessed: true });
    showAfresh(line);
    goTo(line);  // only the current line's buttons can be used
    rowOf(line).querySelector("[data-do=turn]").focus();
  },
  add: addLine,
  // A line without text is left out of every file.
  remove(line) {
    line.removed = line.text;
    line.text = "";
    showRemoved(line);
    rowOf(line).querySelector("[data-do=restore]").focus();
  },
  restore(line) {
    line.text = line.removed;
    delete line.removed;
    showRemoved(line);
    goTo(line);
  },
};

// The line has another piece of the scan now, or the same one turned.
function showAfresh(line) {
  line.words = [];
  if (current === line) current = null;
  rowOf(line).replaceWith(lineRow(line));
  numberLines();
  edited(line);
}

function showRemoved(line) {
  const removed = line.removed !== undefined;
  rowOf(line).querySelector(".line-body").hidden = removed;
  rowOf(line).querySelector(".line-removed").hidden = !removed;
  edited(line);
}

function addLine(after) {
  const { width, height, lines } = review;
  const line = {
    id: 1 + Math.max(0, ...lines.map((l) => l.id)),
    text: "", words: [], checked: true, turned: after ? after.turned : 0,
  };
  if (after) {  // below it, as one reads it, but still on the page
    const [x0, y0, x1, y1] = turnBox(after.box, after.turned);
    const box = turnBox([x0, y1, x1, 2 * y1 - y0], 360 - after.turned);
    const dx = Math.max(0, -box[0]) - Math.max(0, box[2] - width);
    const dy = Math.max(0, -box[1]) - Math.max(0, box[3] - height);
    line.box = box.map((v, i) => v + (i % 2 ? dy : dx));
  } else {
    line.box = [0.05, 0.05, 0.95, 0.09].map((v, i) => Math.round(v * (i % 2 ? height : width)));
  }
  lines.splice(lines.indexOf(after) + 1, 0, line);
  const row = lineRow(line);
  if (after) rowOf(after).after(row); else $("review-lines").prepend(row);
  numberLines();
  startDrawing(line);
}

// ---- the scan ------------------------------------------------------------ //

// Where there is only room for one of the two (see styles.css): the scan or its lines.
function showWholePage(whole) {
  $("review").classList.toggle("whole-page", whole);
  $("review-switch").textContent = whole ? "Show the lines" : "Show the whole page";
}

// Whether a line runs another way than the current one. Where lines are written
// across each other, those stay in the background.
const isAcross = (line) => Boolean(current) && line.turned !== current.turned;

function drawBoxes() {
  const rect = ([x0, y0, x1, y1], look) =>
    `<rect class="${look}" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" />`;
  const look = (l) =>
    (l === current ? "current" : l.checked ? "checked" : l.doubt ? "doubtful" : "")
    + (isAcross(l) ? " across" : "");
  const word = wordAtCursor();
  $("review-boxes").innerHTML = review.lines
    .filter((l) => l.removed === undefined && !(drawing && drawing.line === l))
    .map((l) => rect(l.box, look(l))).join("")
    + (drawing ? rect(drawing.box, "drawn") : word ? rect(word, "word") : "");
  if (current) markedOf(current).innerHTML = word ? rect(word, "word") : "";
}

// Bring the current line to the middle of the scan.
function centre() {
  if (!current) return;
  const pane = $("review-pane");
  const scale = $("review-sheet").getBoundingClientRect().width / review.width;
  const [x0, y0, x1, y1] = wordAtCursor() || current.box;
  pane.scrollTo({
    left: ((x0 + x1) / 2) * scale - pane.clientWidth / 2,
    top: ((y0 + y1) / 2) * scale - pane.clientHeight / 2,
  });
}

function zoom(by) {
  review.zoom = Math.min(4, Math.max(1, review.zoom + by));
  $("review-sheet").style.width = `${review.zoom * 100}%`;
  centre();
}

function pointIn(svg, event) {
  const p = new DOMPoint(event.clientX, event.clientY)
    .matrixTransform(svg.getScreenCTM().inverse());
  return [p.x, p.y];
}

// Go to the word that was clicked on the scan.
function pickFromScan(event) {
  if (drawing) return;
  const [x, y] = pointIn($("review-sheet"), event);
  const middle = ({ box, turned }) => {  // how far the click is from the middle of a line
    const [, y0, , y1] = turnBox(box, turned), [, at] = turnBox([x, y, x, y], turned);
    return Math.abs(at - (y0 + y1) / 2);
  };
  const [line] = review.lines
    .filter(({ box: [x0, y0, x1, y1], removed }) =>
      removed === undefined && x >= x0 && x <= x1 && y >= y0 && y <= y1)
    .sort((a, b) => isAcross(a) - isAcross(b) || middle(a) - middle(b));
  if (!line) return;
  showWholePage(false);
  goTo(line);
  pickWord(line, [x, y]);
}

// ---- drawing a line's box ------------------------------------------------ //
// By dragging, by clicking two opposite corners, or with the arrow keys.

function startDrawing(line) {
  drawing = { line, box: line.box, from: null };
  $("review-help").hidden = true;
  $("review-draw-help").hidden = false;
  $("review-sheet").classList.add("drawing");
  $("review-pane").setAttribute("role", "application");  // screen readers: pass the arrow keys on
  showWholePage(true);
  $("review-pane").focus();
  drawBoxes();
}

function stopDrawing(keep) {
  if (!drawing) return;
  const { line, box } = drawing;
  drawing = null;
  $("review-draw-help").hidden = true;
  $("review-help").hidden = false;
  $("review-sheet").classList.remove("drawing");
  $("review-pane").setAttribute("role", "group");
  showWholePage(false);
  if (keep) {
    line.box = box.map(Math.round);
    if (line.doubt === "position") line.doubt = "";
    const [x0, y0, x1, y1] = turnBox(line.box, line.turned);
    // As tall as that, it runs up the page (or, if it did before, no longer).
    if (y1 - y0 > 4 * (x1 - x0)) {
      Object.assign(line, { turned: line.turned % 180 ? 0 : 90, guessed: true });
    }
    showAfresh(line);
  }
  goTo(line);
}

function drawTo([x, y]) {
  const [fromX, fromY] = drawing.from;
  const within = (v, most) => Math.max(0, Math.min(most, v));
  const xs = [fromX, within(x, review.width)].sort((a, b) => a - b);
  const ys = [fromY, within(y, review.height)].sort((a, b) => a - b);
  drawing.box = [xs[0], ys[0], xs[1], ys[1]];
  drawBoxes();
}

const bigEnough = ([x0, y0, x1, y1]) => x1 - x0 > review.width / 100 && y1 - y0 > review.height / 200;

function drawWithKeys(event) {
  const step = review.width / 200;
  const [dx, dy] = {
    ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
  }[event.key] || [0, 0];
  if (event.key === "Enter") stopDrawing(true);
  else if (dx || dy) {
    let [x0, y0, x1, y1] = drawing.box;
    if (!event.shiftKey) { x0 += dx; y0 += dy; }
    const box = [x0, y0, x1 + dx, y1 + dy];
    const inside = box[0] >= 0 && box[1] >= 0 && box[2] <= review.width && box[3] <= review.height;
    if (inside && bigEnough(box)) drawing.box = box;
    drawBoxes();
  } else return;
  event.preventDefault();
}

// ---- wiring -------------------------------------------------------------- //

function wireReview() {
  const list = $("review-lines"), sheet = $("review-sheet"), dialog = $("review");

  list.addEventListener("focusin", (e) => {
    const line = lineOf(e.target);
    if (!line || line === current) return;
    if (current && rowOf(current)) {
      rowOf(current).classList.remove("current");
      markedOf(current).innerHTML = "";
    }
    current = line;
    rowOf(line).classList.add("current");
    drawBoxes();
    centre();
  });
  list.addEventListener("input", (e) => {
    if (!e.target.matches(".line-text")) return;
    const line = lineOf(e.target);
    line.text = e.target.value;
    edited(line);
  });
  list.addEventListener("change", (e) => {
    if (e.target.matches("[type=checkbox]")) edited(lineOf(e.target), e.target.checked);
  });
  list.addEventListener("click", (e) => {
    const line = lineOf(e.target);
    const button = e.target.closest("[data-do]"), strip = e.target.closest(".strip");
    if (button) ACTIONS[button.dataset.do](line);
    else if (strip) {
      fieldOf(line).focus({ preventScroll: true });
      pickWord(line, pointIn(strip.firstElementChild, e));
    } else if (e.target.matches(".line-text")) drawBoxes();
  });
  list.addEventListener("keyup", (e) => { if (e.target.matches(".line-text")) drawBoxes(); });
  list.addEventListener("keydown", (e) => {
    // While an input method is composing a character, Enter and the arrows are its own.
    if (!e.target.matches(".line-text") || e.isComposing) return;
    const line = lineOf(e.target);
    if (e.key === "Enter") { if (!line.checked) edited(line); step(line, 1); }
    else if (e.key === "ArrowDown") step(line, 1);
    else if (e.key === "ArrowUp") step(line, -1);
    else return;
    e.preventDefault();
  });

  sheet.addEventListener("click", pickFromScan);
  sheet.addEventListener("pointerdown", (e) => {
    if (!drawing) return;
    e.preventDefault();
    drawing.from = drawing.from || pointIn(sheet, e);
    sheet.setPointerCapture(e.pointerId);
  });
  sheet.addEventListener("pointermove", (e) => { if (drawing && drawing.from) drawTo(pointIn(sheet, e)); });
  sheet.addEventListener("pointerup", (e) => {
    if (!drawing || !drawing.from) return;
    drawTo(pointIn(sheet, e));
    // Not dragged: that was one corner, and the next click is the other.
    if (bigEnough(drawing.box)) setTimeout(() => stopDrawing(true));  // after this click
  });
  $("review-pane").addEventListener("keydown", (e) => { if (drawing) drawWithKeys(e); });
  $("review-draw-cancel").onclick = () => stopDrawing(false);

  $("review-prev").onclick = () => showPage(review.index - 1);
  $("review-next").onclick = () => showPage(review.index + 1);
  $("review-page").onchange = (e) => showPage(e.target.selectedIndex);
  $("review-switch").onclick = () => {
    showWholePage(!$("review").classList.contains("whole-page"));
    centre();
  };
  $("review-zoom-in").onclick = () => zoom(0.5);
  $("review-zoom-out").onclick = () => zoom(-0.5);
  $("review-add").onclick = () => addLine(review.lines[review.lines.length - 1]);
  $("again").addEventListener("toggle", aboutReadingAgain);
  $("again-read").onclick = readAgain;
  $("again-type").onclick = () => { $("again").open = false; typeText(true); $("own-text-field").focus(); };
  $("own-text-save").onclick = putTextOnPage;
  $("own-text-cancel").onclick = () => {
    keep(TYPED + pageUrl(), "");
    typeText(false);
    goTo(review.lines[0]);
  };
  $("own-text-field").addEventListener("input", (e) => keep(TYPED + pageUrl(), e.target.value));
  $("own-text-now").onclick = () => {
    const field = $("own-text-field");
    field.value = textNow();
    field.focus();
    field.setSelectionRange(0, 0);
    field.scrollTop = 0;
  };
  $("own-text-question").onclick = copyQuestion;
  $("review-switch-text").onclick = switchText;
  $("review-close").onclick = closeReview;
  dialog.addEventListener("cancel", (e) => {  // Escape
    e.preventDefault();
    if (drawing) stopDrawing(false); else closeReview();
  });
  dialog.addEventListener("close", () => { save(); review.onClose(false); });

  // The tab is closing or reloading: warn, and if it goes ahead, send what's left.
  window.addEventListener("beforeunload", (e) => { if (unsaved || hasTyped()) e.preventDefault(); });
  window.addEventListener("pagehide", () => {
    if (unsaved) fetch(pageUrl(), {
      method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pageAsEdited()),
    });
  });
}
wireReview();
