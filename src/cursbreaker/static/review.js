"use strict";
// The correction screen: the scan on one side and, on the other, every line's
// piece of the scan directly above its text. Edits are saved as they are made;
// the server puts them into the output files when those are next downloaded.
// Uses $, api and escapeHtml from app.js.

let review = null;    // what is open: the file, which of its pages, and that page's lines
let current = null;   // the line being worked on
let drawing = null;   // the box being drawn for a line, if any
let unsaved = false;  // there are edits the server doesn't have yet
let saving = null;    // the request sending them, if there is one
let saveTimer = null;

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

// `file` is one of a job's results. Its page counts are kept up to date here, and
// `onClose` is called so that the list of results can show them.
async function openReview(file, onClose) {
  review = { file, onClose, index: 0, lines: [], zoom: 1 };
  $("review-title").textContent = file.source_name;
  $("review-turn").hidden = file.pages.length < 2;
  $("review-progress").hidden = file.pages.length > 1;  // the list of pages says it
  $("review-page").replaceChildren(...file.pages.map(() => document.createElement("option")));
  $("review-lines").replaceChildren();
  $("review-sheet").replaceChildren();
  tell("");
  $("review").showModal();
  // Carry on where checking stopped.
  await showPage(Math.max(0, file.pages.findIndex((p) => p.checked < p.lines)));
}

async function showPage(index) {
  stopDrawing(false);
  let page = null;
  if (await save()) {  // if not, the status says why, and this page stays
    try { page = await api("GET", review.file.pages[index].url); }
    catch (e) { tell("That page can't be opened. " + e.message); }
  }
  if (page) {
    Object.assign(review, page, { index });
    current = null;
    $("review-sheet").setAttribute("viewBox", `0 0 ${page.width} ${page.height}`);
    $("review-sheet").innerHTML = `${scan()}<g id="review-boxes"></g>`;
    $("review-lines").replaceChildren(...page.lines.map(lineRow));
    numberLines();
    drawBoxes();
    const next = page.lines.find((l) => !l.checked) || page.lines[0];
    if (next) goTo(next); else $("review-add").focus();
  }
  showProgress();
}

async function closeReview() {
  if (!(await save()) && !confirm(
    $("review-status").textContent + "\n\nClose anyway and lose the changes that aren't saved?"
  )) return;
  unsaved = false;
  $("review").close();
}

function showProgress() {
  const { file, index, lines } = review;
  const page = file.pages[index];
  page.lines = written(lines).length;
  page.checked = written(lines).filter((l) => l.checked).length;
  page.doubts = written(lines).filter((l) => l.doubt && !l.checked).length;
  $("review-progress").textContent = `${page.checked} of ${page.lines} lines checked`;
  file.pages.forEach((p, i) => {
    $("review-page").options[i].textContent = `Page ${i + 1} of ${file.pages.length}: `
      + `${p.checked} of ${p.lines} checked` + (p.doubts ? `, ${p.doubts} to look at` : "");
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
  review.file.undownloaded = true;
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
      update(await api("PUT", review.file.pages[review.index].url, page), page.lines);
    } catch (e) {
      unsaved = true;
      saveTimer = setTimeout(save, 5000);
      // fetch reports an unreachable server as a TypeError.
      tell((e instanceof TypeError ? "Not saved: CursBreaker isn't answering." : e.message)
        + " Trying again every few seconds.");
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

// ---- the list of lines --------------------------------------------------- //

const scan = () => `<image href="${review.file.pages[review.index].url}/image"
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
        <button type="button" class="btn small" data-do="draw">Redraw box</button>
        <button type="button" class="btn small" data-do="turn">Turn writing</button>
        <button type="button" class="btn small" data-do="add">Add line below</button>
        <button type="button" class="btn small" data-do="remove">Remove line</button>
      </div>
      <p class="line-note" id="note-${line.id}"></p>
    </div>
    <p class="line-removed" hidden>Line removed.
      <button type="button" class="btn small" data-do="restore">Undo</button></p>`;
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
       <button type="button" class="btn small" data-do="use">Use this</button>` : "");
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
  $("review-zoom-in").onclick = () => zoom(0.5);
  $("review-zoom-out").onclick = () => zoom(-0.5);
  $("review-add").onclick = () => addLine(review.lines[review.lines.length - 1]);
  $("review-close").onclick = closeReview;
  dialog.addEventListener("cancel", (e) => {  // Escape
    e.preventDefault();
    if (drawing) stopDrawing(false); else closeReview();
  });
  dialog.addEventListener("close", () => { save(); review.onClose(); });

  // The tab is closing or reloading: warn, and if it goes ahead, send what's left.
  window.addEventListener("beforeunload", (e) => { if (unsaved) e.preventDefault(); });
  window.addEventListener("pagehide", () => {
    if (unsaved) fetch(review.file.pages[review.index].url, {
      method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pageAsEdited()),
    });
  });
}
wireReview();
