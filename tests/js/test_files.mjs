// Adding scans: nothing that was chosen is lost, nothing that can't be read is sent, and
// the list always says how many there are.
import { check, equal, openPage, sample } from "./page.mjs";

const page = await openPage();
const { $, run } = page;
const MB = 1024 * 1024;
const file = (name, size = 1) => ({ name, size });

// --- which files ----------------------------------------------------------------- //
const isSupported = run("isSupportedFile");
for (const name of ["scan.png", "p.PDF", "x.Tiff", "a.tif", "b.jpg", "c.jpeg", "d.gif"]) {
  check(`${name} can be read`, isSupported({ name }));
}
for (const name of ["notes.docx", "readme.txt", "Thumbs.db", ".DS_Store", "noext", undefined]) {
  check(`${name} can't`, !isSupported({ name }));
}

// --- how they are sent ------------------------------------------------------------- //
equal("sizes in words", [812, 3.4 * MB, 10 * 1024 * MB].map(run("formatBytes")), ["812 B", "3.4 MB", "10 GB"]);
const sizes = (files, ...most) => run("planUploadBatches")(files, ...most).map((batch) => batch.length);
equal("so many at a time", sizes(Array(45).fill(file("a.png")), 20, 256 * MB), [20, 20, 5]);
equal("or so many bytes", sizes(Array(5).fill(file("a.png", 100 * MB)), 20, 256 * MB), [2, 2, 1]);
equal("one that is larger goes by itself, and isn't dropped",
  sizes([file("a.png", 900 * MB), file("b.png", 10 * MB)], 20, 256 * MB), [1, 1]);
equal("nothing to send", sizes([]), []);

const says = () => $("files-status").textContent;
let n = 0;
page.answer = (method, url, form) => (url === "/api/upload"
  ? { files: form.files.map(({ name }) => ({ id: `id${++n}`, name, pages: null })) } : undefined);
const before = page.requests.length;
await run("addFiles")([file("notes.docx"), ...Array(25).fill(file("a.png", MB)), file("b.PDF", MB)]);
const sent = page.requests.slice(before).filter((r) => r.url === "/api/upload").map((r) => r.body.files.map((f) => f.name));
equal("all that can be read are sent, in two goes", sent.map((names) => names.length), [20, 6]);
check("and nothing else", !sent.flat().includes("notes.docx"));
equal("the person is told what was left out", says(), "26 files. 1 file left out: only pictures and PDF files can be read.");
await page.passTime(100);
equal("so are screen readers", $("a11y-status").textContent, says());
equal("they are all on the list", run("staged").length, 26);
await run("addFiles")([file("notes.docx")]);
check("if none can be read, it says which could be", /26 files\. CursBreaker can't read files of this kind\. It reads TIFF/.test(says()), says());
equal("while they are being copied, it says how far that is",
  run("addingText")({ sent: MB, total: 4 * MB, done: 3, files: 10 }), "Adding… 25% (1.0 MB of 4.0 MB), 3 of 10 files");
equal("also if they are empty", run("addingText")({ sent: 0, total: 0, done: 0, files: 1 }), "Adding… 0% (0 B of 0 B), 0 of 1 file");

page.answer = (method, url) => (url === "/api/upload" ? page.refuse(507, "There isn't enough disk space.") : undefined);
await run("addFiles")([file("c.png")]);
check("the server's reason is passed on", /Not all files could be added\. There isn't enough disk space\./.test(says()), says());
page.offline = true;
await run("addFiles")([file("c.png")]);
check("a program that has ended isn't blamed on the files", /CursBreaker isn't answering\. Is it still running\?/.test(says()), says());
page.offline = false;

// --- how many pages: the server counts them in the background --------------------------- //
let counted = [sample("staged").files[0], { id: "b", name: "b.pdf", pages: null, has_text: null }];
page.answer = (method, url) => (url === "/api/staged" ? { files: counted } : undefined);
await run("loadFiles")();
equal("a page that is loaded again has its list back", says(), "2 files.");
check("nothing is said about PDFs before they have been looked at", $("skip-overlay-wrap").hidden);
page.requests.length = 0;
counted = [counted[0], { ...counted[1], pages: 4, has_text: true }];
await page.passTime(1000);
equal("the number of pages follows", says(), "2 files, 5 pages.");
equal("and is told to screen readers", $("a11y-status").textContent, "2 files, 5 pages added.");
check("PDFs that can be searched already are pointed out", !$("skip-overlay-wrap").hidden
  && /^One of the PDF files can be searched already/.test($("skip-overlay-label").textContent), $("skip-overlay-label").textContent);
await page.passTime(5000);
equal("then it stops asking", page.requests.filter((r) => r.url === "/api/staged").length, 1);

// --- taking them off again ---------------------------------------------------------------- //
page.requests.length = 0;
run("takeOff")("a");
await page.settle();
check("one file", run("staged").length === 1 && page.requests.some((r) => r.method === "DELETE" && r.url === "/api/staged/a"));
check("the keyboard isn't left on a button that is gone", run("document.activeElement") === $("browse"));
await page.passTime(100);
equal("it says which", $("a11y-status").textContent, "a.tif is off the list.");
await run("unstage")();
check("all of them", run("staged").length === 0 && says() === "" && $("unstage").hidden
  && page.requests.some((r) => r.url === "/api/clear"));

// --- the usual place, here or in the cloud ------------------------------------------------- //
check("without a usual place there is no button for it", $("from-place").hidden);
run("settings.scans_from = 's3://letters/1862'; showPlace()");
check("with one there is, and it says which", !$("from-place").hidden && $("from-place-name").textContent === "s3://letters/1862");
let coming = { active: true, done: 0, files: 3, bytes: 3000000, bytes_done: 500000, skipped: 1, problem: "" };
let here = [];
page.answer = (method, url) => {
  if (url === "/api/stage-from") return { files: [], skipped: 0, fetching: coming };
  if (url === "/api/fetching") { if (method === "DELETE") coming = { ...coming, active: false }; return coming; }
  if (url === "/api/staged") return { files: here };
  return undefined;
};
await run("addFromPlace")();
await page.settle();
check("it says how far it is", /^Getting scans… 0 of 3 files \(.* of .*\)$/.test(says()) && !$("fetch-stop").hidden && $("from-place").disabled, says());
page.requests.length = 0;
await run("transcribe")();
check("nothing is begun before all are here", /still on their way/.test($("read-problem").textContent) && !page.requests.some((r) => r.url === "/api/process"));
here = [{ id: "c1", name: "p1.tif", pages: 1, has_text: false }];
coming = { ...coming, done: 1 };
await page.passTime(1000);
check("they are on the list one by one", run("staged").length === 1 && /1 of 3 files/.test(says()), says());
coming = { ...coming, active: false, problem: "Amazon S3 can't be reached." };
await page.passTime(1000);
equal("if some are missing, it says so and what to do", says(), "1 file, 1 page. 2 scans are missing. Amazon S3 can't be reached. Press the button again to get the rest.");
check("and the button is there again", $("fetch-stop").hidden && !$("from-place").disabled);
coming = { ...coming, active: true, problem: "" };
await run("addFromPlace")();
await page.settle();
await run("stopFetching")();
await page.passTime(1000);
check("it can be stopped", /Stopped\. Press the button again/.test(says()), says());
page.answer = (method, url) => (url === "/api/stage-from" ? page.refuse(400, "There are no scans at s3://letters/1862") : undefined);
await run("addFromPlace")();
check("why it can't be done", /There are no scans at/.test(says()) && !$("from-place").disabled, says());
await run("unstage")();

// --- a whole folder ------------------------------------------------------------------------- //
const added = [];
page.answer = (method, url, body) => {
  if (url.startsWith("/api/browse")) return url.endsWith("%2Fgone") ? page.refuse(404, "There is no folder /gone")
    : url.endsWith("=%2F") ? sample("browse", { path: "/", parent: null, dirs: [], supported_files: 0 }) : sample("browse");
  if (url === "/api/stage-path") { added.push(body.path); return { files: [{ id: "f", name: "p1.tif", pages: null }], skipped: 2 }; }
  return undefined;
};
let adding = run("addFolder")();
await page.settle();
check("the window opens in a folder and says what is in it", $("folder-modal").open
  && $("folder-path").value === "/home/me/Scans" && /^12 scans in this folder\. 1 folder in it\.$/.test($("folder-status").textContent),
  $("folder-status").textContent);
check("its folders can be opened", /data-path="\/home\/me\/Scans\/1887"/.test($("folder-list").innerHTML));
await run("goToFolder")("/gone");
check("a folder that can't be opened changes nothing", /can't be opened\. There is no folder/.test($("folder-status").textContent)
  && $("folder-path").value === "/home/me/Scans");
await run("goToFolder")("/");
check("at the top there is no way further up", $("folder-up").disabled);
$("folder-path").value = "/home/me/Scans";
$("folder-use").onclick();
await adding;
check("the folder that is shown is the one that is added", added.join() === "/home/me/Scans" && !$("folder-modal").open, added);
equal("with what was left out", says(), "1 file. 2 files left out: only pictures and PDF files can be read.");
adding = run("addFolder")();
await page.settle();
$("folder-modal").close();
await adding;
equal("closing the window adds nothing", added.length, 1);
