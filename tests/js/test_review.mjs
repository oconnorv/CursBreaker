// The correction screen (review.js): whatever someone types has to reach the server --
// in order, on the right page, and in spite of a lost connection -- or they have to be
// told that it didn't. And a page that came out badly can get another text without
// losing the one it has.
import { check, equal, openPage, sample } from "./page.mjs";

const page = await openPage();
const { $, run, passTime, settle } = page;
const status = () => $("review-status").textContent;

const LINE = (id, text) => ({ ...sample("page").lines[0], id, text });
const PAGE = (...texts) => sample("page", { lines: texts.map((text, i) => LINE(i + 1, text)) });

// ---- a server that keeps two pages ---------------------------------------- //
let pages, requests, answer;
const save = (url, body) => ({
  ...pages[url], problem: "", lines: body.lines.map((l) => ({ ...LINE(l.id, l.text), ...l, words: [[1, 1, 2, 2]] })),
});
page.answer = async (method, url, body) => {
  if (url === "/api/question") return { text: "Transcribe this page." };
  if (!url.startsWith("/pages")) return undefined;
  if (method === "GET" && pages[url]) return structuredClone(pages[url]);
  const texts = body && body.lines ? " " + body.lines.map((l) => l.text).join("|") : "";
  requests.push((page.requests[page.requests.length - 1].last ? "last " : method === "PUT" ? "" : method + " ") + url + texts);
  const result = await answer(url, structuredClone(body), method);
  if (method === "GET") return result;
  pages[url.replace(/\/(again|text|other)$/, "")] = result;
  return structuredClone(result);
};

let file, closed;
async function open(typing = false) {
  await passTime(700);  // whatever is still being saved
  pages = { "/pages/1": PAGE("frist", "second"), "/pages/2": PAGE("other page") };
  requests = [];
  answer = save;
  closed = [];
  page.asked.length = 0;
  page.reply = true;
  file = { source_name: "letter.tif", pages: [
    { name: "p1.jpg", url: "/pages/1", lines: 2, checked: 0, doubts: 0 },
    { name: "p2.jpg", url: "/pages/2", lines: 1, checked: 0, doubts: 0 },
  ] };
  await run("openReview")(file, (later) => { closed.push(later); }, typing);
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
check("the words' new places are taken in", run("review.lines[0].words[0][0]") === 1);

// --- edits made while a save is on its way ---------------------------------- //
await open();
let release;
const held = async (...args) => { await new Promise((go) => { release = go; }); return save(...args); };
answer = held;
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
page.offline = true;
type(0, "first");
await passTime(700);
check("a failed save is announced", /^Not saved\. CursBreaker isn't answering.*tried again every few seconds/.test(status()), status());
await run("showPage")(1);
check("the page can't be left while it isn't saved", run("review.index") === 0 && run("review.lines[0].text") === "first");
page.reply = false;
await run("closeReview")();
check("closing asks first", page.asked.length === 1 && /Not saved/.test(page.asked[0]) && $("review").open, page.asked);
let stopped = false;
page.happens("beforeunload", { preventDefault: () => { stopped = true; } });
check("closing the tab warns", stopped);
page.offline = false;
page.happens("pagehide");
await settle();
check("and a last try goes out", requests[requests.length - 1] === "last /pages/1 first|second", requests);
await passTime(5000);
check("it is saved as soon as the server is back", status() === "Saved" && pages["/pages/1"].lines[0].text === "first", status());
await run("closeReview")();
check("closing doesn't ask when everything is saved", page.asked.length === 1 && !$("review").open && closed.join() === "false", [page.asked, closed]);

// --- a disk that is full ------------------------------------------------------ //
await open();
answer = () => page.refuse(507, "Not saved: there is no space left on the disk.");
type(0, "first");
await passTime(700);
check("the server's own reason is shown", /^Not saved: there is no space left on the disk\. It is tried again/.test(status()), status());
await run("closeReview")();
check("someone who insists can close", !$("review").open);
stopped = false;
page.happens("beforeunload", { preventDefault: () => { stopped = true; } });
check("and isn't asked again", !stopped);

// --- drawing a line's box by keyboard ------------------------------------------ //
await open();
const key = (name, shiftKey = false, times = 1) => {
  for (let i = 0; i < times; i++) $("review-pane").fire("keydown", { key: name, shiftKey });
};
let sent;
answer = (url, body) => { sent = body; return save(url, body); };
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
answer = (url, body) => { sent = body; return save(url, body); };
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

// --- a page that came out badly ------------------------------------------------------ //
await open();
const NEW = { ...PAGE("first", "second", "third"), other: "earlier" };
$("again").open = true;
answer = () => sample("again", { free_possible: false, cost_low: 0.009, cost_high: 0.068 });
await run("aboutReadingAgain")();
check("before it is read again, it says by whom, for how much, and that nothing is lost",
  $("again-note").textContent === "Google Gemini can read it again, with a stronger model. Estimated cost: up to 7 cents. "
  + "The text you have now is kept, too." && !$("again-read").hidden, $("again-note").textContent);
answer = () => sample("again", { ready: false });
await run("aboutReadingAgain")();
check("without a key it says where to set that up", /isn't set up yet\. See step 2/.test($("again-note").textContent)
  && $("again-read").hidden, $("again-note").textContent);
requests.length = 0;
type(0, "firt");
answer = (url, body, method) => (method === "POST" ? NEW : save(url, body));
await run("readAgain")();
equal("what was typed is saved first", requests, ["/pages/1 firt|second", "POST /pages/1/again"]);
check("then the new text is there", run("review.lines.length") === 3 && file.pages[0].lines === 3
  && status() === "Page 1 has been read.", status());
check("and a way back to the other", !$("review-other").hidden && /The earlier one is kept, with your corrections/.test($("review-other-note").textContent)
  && $("review-switch-text").textContent === "Go back to the earlier text");
answer = () => ({ ...PAGE("firt", "second"), other: "newer" });
await run("switchText")();
check("which works both ways", run("review.lines[0].text") === "firt" && status() === "This is the earlier text."
  && $("review-switch-text").textContent === "Go to the newer text");
answer = () => page.refuse(502, "It found no writing on this page. The text is as it was.");
await run("readAgain")();
check("if it doesn't work, the page stays as it is, and it says why", run("review.lines.length") === 2
  && /found no writing on this page/.test(status()) && run("document.activeElement") === $("again-read"), status());

// It takes a minute or two. Nobody has to sit and wait for it.
let finish;
const slowly = (url, body, method) => (method === "POST"
  ? new Promise((go, fail) => { finish = (e) => (e ? fail(e) : go(NEW)); }) : save(url, body));
await open();
answer = slowly;
let reading = run("readAgain")();
await settle();
check("it says that it is being read, and its lines can't be changed meanwhile", /Reading this page/.test(status()) && $("review-lines").inert);
await run("readAgain")();
check("a page is only read once at a time", /still being read/.test(status()) && requests.length === 1, requests);
await run("showPage")(1);
check("another page can be worked on in the meantime", run("review.index") === 1 && !$("review-lines").inert);
await run("showPage")(0);
check("the one that is being read still can't", $("review-lines").inert);
await run("showPage")(1);
finish(); await reading; await settle();
check("whoever is at another page stays there, and is told", run("review.lines[0].text") === "other page"
  && file.pages[0].lines === 3 && status() === "Page 1 has been read.", status());
await run("showPage")(0);
reading = run("readAgain")();
await settle();
await run("showPage")(1);
finish({ status: 502, detail: "The service is too busy." }); await reading; await settle();
check("also if it doesn't work", status() === "Page 1: The service is too busy.", status());
await open();
answer = slowly;
reading = run("readAgain")();
await settle();
await run("closeReview")();
finish(); await reading; await settle();
equal("closed in the meantime, the new text still gets into the files", closed, [false, true]);

// --- one's own text -------------------------------------------------------------------- //
await open();
pages["/pages/2"] = PAGE();
file.pages[1].lines = 0;
await run("openReview")(file, () => {}, true);
await settle();
check("someone who types starts at the first page without text, in the field for it", run("review.index") === 1
  && !$("own-text").hidden && $("review-lines").hidden && run("document.activeElement") === $("own-text-field"));
check("there is nothing to go back to yet", $("own-text-cancel").hidden && $("own-text-now").hidden);
$("own-text-field").value = " \n";
await run("putTextOnPage")();
check("without any text it says so", /Type or paste the text/.test($("own-text-problem").textContent));
let given;
answer = (url, body) => { given = [url, body]; return PAGE("My dear", "Anna"); };
$("own-text-field").value = "My dear\nAnna";
await run("putTextOnPage")();
equal("the text is sent as it is", given, ["/pages/2/text", { text: "My dear\nAnna" }]);
check("and comes back in its place", status() === "The text is on page 2: 2 lines." && $("own-text").hidden
  && !$("review-lines").hidden && run("review.lines[1].text") === "Anna", status());
$("own-text-now").onclick();
equal("it can be worked over as a whole", $("own-text-field").value, "My dear\nAnna");
answer = () => ({ ...PAGE("My dear Anna, how are you"), lines: [{ ...LINE(1, "My dear Anna, how are you"), doubt: "position" }] });
await run("putTextOnPage")();
check("if most of it has no place, it says what helps", /Does your text have a line for each line on the page\?/.test(status()), status());
pages["/pages/2"] = sample("page", { lines: [], problem: "It was too busy." });
await run("showPage")(1);
equal("a page that couldn't be read says why", $("review-problem").textContent, "This page couldn't be read. It was too busy.");

// Nobody has to remember the button. Text for a whole page can be half an hour's work.
const typeAll = (text) => { $("own-text-field").value = text; $("own-text-field").fire("input", { target: { value: text } }); };
const byLines = (url, body, method) => (body.text !== undefined ? PAGE(...body.text.split("\n")) : save(url, body, method));
await open();
answer = byLines;
$("again-type").onclick();
typeAll("Dear\nsister");
await run("showPage")(1);
equal("text that was typed for a page goes on it when the person turns the page", requests, ["/pages/1/text"]);
check("and is there when they come back", run("review.index") === 1 && pages["/pages/1"].lines[1].text === "sister" && file.pages[0].lines === 2);
$("again-type").onclick();
typeAll("Your\nbrother");
await run("closeReview")();
check("or when they close the screen", requests[1] === "/pages/2/text" && !$("review").open && page.asked.length === 0, requests);
await open();
answer = byLines;
$("again-type").onclick();
$("own-text-now").onclick();
await run("showPage")(1);
check("text that is on the page already isn't put there again", requests.length === 0 && run("review.index") === 1, requests);
$("again-type").onclick();
typeAll("a mistake");
$("own-text-cancel").onclick();
await run("showPage")(0);
check("nor any that was cancelled", requests.length === 0 && run("review.index") === 0, requests);
$("again-type").onclick();
typeAll("Dear\nbrother");
stopped = false;
page.happens("beforeunload", { preventDefault: () => { stopped = true; } });
check("closing the tab warns about it", stopped);
answer = () => page.refuse(507, "Not saved: there is no space left on the disk.");
await run("showPage")(1);
check("if it can't be put on the page, the page stays, with the text in its field", run("review.index") === 0
  && /no space left/.test(status()) && $("own-text-field").value === "Dear\nbrother", status());
page.reply = true;
await run("closeReview")();
check("closing asks first", page.asked.length === 1 && !$("review").open);
await run("openReview")(file, () => {});
await settle();
check("after a power cut, or on another day, the text is still in its field", !$("own-text").hidden
  && $("own-text-field").value === "Dear\nbrother");
answer = byLines;
await run("putTextOnPage")();
await run("showPage")(1);
await run("showPage")(0);
check("until it is on the page", $("own-text").hidden && $("own-text-field").value === "" && run("review.lines[1].text") === "brother");

// A chat in the browser can read it, too.
await run("copyQuestion")();
check("the request for that is copied", page.copied === "Transcribe this page." && /Now paste it into the chat/.test(status()));
check("the picture has the name of the page", $("own-text-picture").href === "/pages/1/image" && $("own-text-picture").download === "p1.jpg");
