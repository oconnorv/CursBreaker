"use strict";
// Adding scans (step 1). Files that are chosen or dropped are copied to the program's
// own folder, since a browser doesn't tell where they are. A whole folder is read
// where it is. After every change, whatever is listed in `whenFilesChange` is called.

let staged = [];  // [{id, name, pages, has_text}]: what is going to be transcribed
const whenFilesChange = [];

// ---- copying --------------------------------------------------------------- //

const SUPPORTED_EXT = [".tif", ".tiff", ".jpg", ".jpeg", ".png", ".gif", ".pdf"];
const isSupportedFile = (f) =>
  SUPPORTED_EXT.some((ending) => ((f && f.name) || "").toLowerCase().endsWith(ending));

// Bound each request by a number of files and of bytes, so that the list fills
// steadily and one that fails doesn't take the rest with it.
const UPLOAD_MAX_FILES = 20;
const UPLOAD_MAX_BYTES = 256 * 1024 * 1024;
function planUploadBatches(files, maxFiles = UPLOAD_MAX_FILES, maxBytes = UPLOAD_MAX_BYTES) {
  const batches = [];
  let batch = [], bytes = 0;
  for (const f of files) {
    const size = f.size || 0;
    if (batch.length && (batch.length >= maxFiles || bytes + size > maxBytes)) {
      batches.push(batch); batch = []; bytes = 0;
    }
    batch.push(f); bytes += size;
  }
  if (batch.length) batches.push(batch);
  return batches;
}

// Send one batch. XMLHttpRequest, because fetch can't tell how much of it is through.
function uploadBatch(files, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    const request = new XMLHttpRequest();
    request.open("POST", "/api/upload");
    request.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded); };
    request.onload = () => {
      let body = {};
      try { body = JSON.parse(request.responseText); } catch (e) { /* no words with it */ }
      if (request.status >= 200 && request.status < 300) resolve(body);
      else reject(new Error(body.detail || request.statusText || `Error ${request.status}`));
    };
    request.onerror = () => reject(new TypeError("no answer"));
    request.send(form);
  });
}

// "Adding… 45% (3.4 MB of 7.5 MB), 3 of 12 files". Not "uploading": nothing leaves
// this computer here.
function addingText({ sent, total, done, files }) {
  const share = total ? Math.min(100, Math.round((sent / total) * 100)) : 0;
  return `Adding… ${share}% (${formatBytes(sent)} of ${formatBytes(total)}), ${number(done)} of ${count(files, "file")}`;
}

async function addFiles(chosen) {
  const all = [...chosen], files = all.filter(isSupportedFile);
  if (!all.length) return;
  const skipped = all.length - files.length;
  if (!files.length) {
    showFiles("CursBreaker can't read files of this kind. It reads TIFF, JPEG, PNG, GIF and PDF.");
    return;
  }
  const total = files.reduce((sum, f) => sum + (f.size || 0), 0);
  let before = 0, done = 0, problem = "";
  const show = (sent) => {
    $("files-status").textContent = addingText({ sent: Math.min(before + sent, total), total, done, files: files.length });
  };
  show(0);
  try {
    for (const batch of planUploadBatches(files)) {
      const added = (await uploadBatch(batch, show)).files;
      before += batch.reduce((sum, f) => sum + (f.size || 0), 0);
      done += added.length;
      staged.push(...added);
      showFiles();
      show(0);
    }
  } catch (e) {
    problem = `Not all files could be added. ${why(e)}`;
  }
  showFiles(problem || leftOut(skipped));
  countPages();
}

const leftOut = (skipped) =>
  skipped ? `${count(skipped, "file")} left out: only pictures and PDF files can be read.` : "";

// ---- the list ----------------------------------------------------------------- //

// "12 files, 40 pages". The pages follow once the server has counted them.
function filesText(files = staged) {
  if (!files.length) return "";
  const counted = files.every((f) => f.pages !== null && f.pages !== undefined);
  return count(files.length, "file")
    + (counted ? `, ${count(files.reduce((sum, f) => sum + f.pages, 0), "page")}` : "");
}

function showFiles(message = "") {
  $("files-status").textContent = [filesText() && filesText() + ".", message].filter(Boolean).join(" ");
  $("staged").innerHTML = staged.map((f) => `
    <li><span>${escapeHtml(f.name)}</span>
      <button class="rm" type="button" data-id="${escapeHtml(f.id)}" aria-label="Take ${escapeHtml(f.name)} off the list">&times;</button></li>`).join("");
  $("unstage").hidden = staged.length < 2;
  if (message) announce($("files-status").textContent);
  for (const tell of whenFilesChange) tell();
}

function takeOff(id) {
  const at = staged.findIndex((f) => f.id === id);
  const [gone] = staged.splice(at, 1);
  api("DELETE", `/api/staged/${id}`).catch(() => { /* it is off this list all the same */ });
  showFiles();
  announce(`${gone.name} is off the list.`);
  // The button that was pressed is gone. Go on with the next one.
  const buttons = $("staged").querySelectorAll(".rm");
  (buttons[Math.min(at, buttons.length - 1)] || $("browse")).focus();
}

// Empty the list, and let the server delete its copies.
async function unstage() {
  staged = [];
  showFiles();
  try { await api("POST", "/api/clear"); } catch (e) { /* it does so when it ends, too */ }
}

// What was on the list before the page was left, or loaded again.
async function loadFiles() {
  staged = (await api("GET", "/api/staged")).files;
  showFiles();
  countPages();
  showPlace();
  if (settings.scans_from && (await api("GET", "/api/fetching")).active) followFetching();
}

// The server counts pages in the background, and looks for PDFs with text in them.
let counting = null;
function countPages(tries = 0) {
  clearTimeout(counting);
  if (!staged.some((f) => f.pages === null || f.pages === undefined) || tries > 900) return;
  counting = setTimeout(async () => {
    try {
      const { files } = await api("GET", "/api/staged");
      for (const f of staged) Object.assign(f, files.find((known) => known.id === f.id));
      if (staged.length && staged.every((f) => typeof f.pages === "number")) {
        showFiles();
        announce(`${filesText()} added.`);
      }
    } catch (e) { /* ask again */ }
    countPages(tries + 1);
  }, tries ? 700 : 100);
}

// ---- a whole folder --------------------------------------------------------------- //

// Let the person choose a folder of this computer. Resolves to its path, or "" if they
// don't. With `forScans`, it says how many scans there are.
function chooseFolder(title, start = "", forScans = false) {
  const dialog = $("folder-modal");
  $("folder-title").textContent = title;
  $("folder-status").textContent = "";
  folderForScans = forScans;
  openDialog(dialog);
  $("folder-title").focus();
  goToFolder(start);
  return new Promise((resolve) => {
    let chosen = "";
    $("folder-use").onclick = () => { chosen = $("folder-path").value.trim(); dialog.close(); };
    dialog.addEventListener("close", () => resolve(chosen), { once: true });
  });
}

let folderForScans = false;
let folderAbove = "";

async function goToFolder(path) {
  let folder;
  try {
    folder = await api("GET", "/api/browse" + (path ? `?path=${encodeURIComponent(path)}` : ""));
  } catch (e) {
    $("folder-status").textContent = `This folder can't be opened. ${why(e)}`;
    return;
  }
  folderAbove = folder.parent || "";
  $("folder-path").value = folder.path;
  $("folder-up").disabled = !folderAbove;
  // Drives, on Windows.
  $("folder-roots").innerHTML = folder.roots.length < 2 ? "" : folder.roots.map((root) =>
    `<button class="btn" type="button" data-path="${escapeHtml(root.path)}">${escapeHtml(root.name)}</button>`).join("");
  $("folder-list").innerHTML = folder.dirs.map((d) =>
    `<li><button class="folder-item" type="button" data-path="${escapeHtml(d.path)}"><span aria-hidden="true">&#128193;</span> ${escapeHtml(d.name)}</button></li>`).join("");
  $("folder-status").textContent = [
    folderForScans ? `${count(folder.supported_files, "scan")} in this folder.` : "",
    folder.dirs.length ? `${count(folder.dirs.length, "folder")} in it.` : "No other folders in it.",
  ].join(" ");
}

// Into one of the folders shown. Its button is gone afterwards, so the focus goes to
// the first folder there, or to the button that leads out again.
async function openShownFolder(event) {
  const button = event.target.closest("[data-path]");
  if (!button) return;
  await goToFolder(button.dataset.path);
  if (!document.contains(button)) ($("folder-list").querySelector("button") || $("folder-up")).focus();
}

async function addFolder() {
  const path = await chooseFolder("Choose the folder with your scans", "", true);
  if (!path) return;
  $("files-status").textContent = "Adding…";
  try {
    const { files, skipped } = await api("POST", "/api/stage-path", { path });
    staged.push(...files);
    showFiles(leftOut(skipped));
    countPages();
  } catch (e) {
    showFiles(why(e));
  }
}

// ---- the usual place, here or in the cloud ------------------------------------------- //

let fetching = false;  // whether scans from the cloud are on their way

function showPlace() {
  $("from-place").hidden = $("from-place-name").hidden = !settings.scans_from;
  $("from-place-name").textContent = settings.scans_from;
}

async function addFromPlace() {
  $("files-status").textContent = "Looking for scans…";
  $("from-place").disabled = true;
  try {
    const { files, skipped, fetching: now } = await api("POST", "/api/stage-from");
    if (now) { announce("Getting the scans."); followFetching(); return; }
    staged.push(...files);
    showFiles(leftOut(skipped));
    countPages();
  } catch (e) {
    showFiles(why(e));
  }
  $("from-place").disabled = false;
}

// Scans from the cloud arrive one by one. Say how far it is, until all are here.
async function followFetching(silent = 0) {
  let now;
  try {
    now = await api("GET", "/api/fetching");
    if (now.done || !now.active) staged = (await api("GET", "/api/staged")).files;
  } catch (e) {
    if (silent < 30) { setTimeout(() => followFetching(silent + 1), 1000); return; }
    now = { active: false, problem: why(e), done: 0, files: 0, skipped: 0 };
  }
  const had = document.activeElement === $("fetch-stop");
  fetching = now.active;
  $("fetch-stop").hidden = !fetching;
  $("from-place").disabled = fetching;
  if (fetching) {
    showFiles();
    $("files-status").textContent = `Getting scans… ${number(now.done)} of ${count(now.files, "file")}`
      + (now.bytes ? ` (${formatBytes(Math.min(now.bytes_done, now.bytes))} of ${formatBytes(now.bytes)})` : "");
    setTimeout(followFetching, 1000);
    return;
  }
  const missing = now.files - now.done;
  showFiles(now.problem ? `${missing === 1 ? "One scan is" : `${number(missing)} scans are`} missing. ${now.problem} Press the button again to get the rest.`
    : missing ? "Stopped. Press the button again to get the rest." : now.files ? leftOut(now.skipped) : "All of its scans are on the list already.");
  if (had) $("from-place").focus();
  countPages();
}

async function stopFetching() {
  try { await api("DELETE", "/api/fetching"); } catch (e) { /* it shows */ }
}

// ---- wiring -------------------------------------------------------------------------- //

function wireFiles() {
  $("browse").onclick = () => $("file-input").click();
  $("file-input").addEventListener("change", (e) => {
    const chosen = [...e.target.files];
    e.target.value = "";  // so that choosing the same files again counts as a change
    addFiles(chosen);
  });
  $("staged").addEventListener("click", (e) => {
    const button = e.target.closest(".rm");
    if (button) takeOff(button.dataset.id);
  });
  $("unstage").onclick = async () => {
    await unstage();
    announce("The list is empty.");
    $("browse").focus();
  };

  // Files can be dropped anywhere on the page: beside the marked place, the browser
  // would otherwise leave the page and show the file.
  document.addEventListener("dragover", (e) => { e.preventDefault(); $("dropzone").classList.add("drag"); });
  document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("dropzone").classList.remove("drag"); });
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("drag");
    const dropped = [...e.dataTransfer.files];
    if ($("home").hidden || document.querySelector("dialog[open]")) return;
    if (dropped.some((f) => /\.hocr$/i.test(f.name))) openFinished(dropped);
    else addFiles(dropped);
  });

  $("browse-folder").onclick = addFolder;
  $("from-place").onclick = addFromPlace;
  $("fetch-stop").onclick = stopFetching;
  whenSettingsChange.push(showPlace);
  $("folder-up").onclick = () => goToFolder(folderAbove);
  $("folder-go").onclick = () => goToFolder($("folder-path").value.trim());
  $("folder-path").addEventListener("keydown", (e) => {
    if (e.key === "Enter") goToFolder(e.target.value.trim());
  });
  $("folder-list").addEventListener("click", openShownFolder);
  $("folder-roots").addEventListener("click", openShownFolder);
}
