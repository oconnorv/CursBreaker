// Step 2, who reads the pages, and Advanced settings. Someone who has never heard of a
// key has to get through this, and someone who wants a certain model has to get it.
import { check, equal, openPage, sample } from "./page.mjs";

let settings, saved;
const noKey = { set: false, hint: "", source: null };
const withKeys = (keys, changes = {}) => sample("settings", { ...changes, keys: { ...sample("settings").keys, gemini: noKey, ...keys } });
const server = (keyState = "valid") => (method, url, body) => {
  if (url === "/api/settings" && method === "POST") {
    saved.push(body);
    for (const [name, value] of Object.entries(body)) {
      if (name === "api_key") settings.keys.gemini = { set: true, hint: `••••${value.slice(-4)}`, source: "config" };
      else if (name === "chosen_models") Object.assign(settings.chosen_models, value);
      else settings[name] = value;
    }
  }
  if (url === "/api/settings/chatgpt") { settings.chatgpt.signed_in = false; return { ...structuredClone(settings), ended: true }; }
  if (url.startsWith("/api/settings")) return structuredClone(settings);
  if (url === "/api/key-status") return { state: keyState, message: keyState === "invalid" ? "Google doesn't accept this key." : "", provider: settings.provider };
  return undefined;
};
async function open(start, keyState) {
  settings = start; saved = [];
  return openPage(server(keyState));
}

// --- the first time ------------------------------------------------------------------ //
let page = await open(withKeys({}));
let { $, run } = page;
const focused = () => run("document.activeElement");
check("without a key, the choices and the way to a key are open", !$("who-body").hidden && $("who-chosen").hidden && $("key-help").open);
check("every service can be chosen, and says what it is like in brief",
  ["gemini", "anthropic", "openai"].every((id) => $("who-choices").querySelector("legend").innerHTML.includes(`value="${id}"`))
  && $("who-choices").querySelector("legend").innerHTML.includes("<b>Google Gemini reads them</b>"));
equal("what it costs, as it is", $("cost-note").textContent, "What Google <costs>.");
equal("the steps to a key", $("key-steps").innerHTML, "<li>Sign in.</li><li>Copy the key.</li>");
check("and where to start", $("key-link").href === "https://gemini/keys" && /in a new tab/.test($("key-link").textContent));
await run("saveKey")();
check("an empty field is pointed out", /Paste the key here first/.test($("key-problem").textContent)
  && $("key-input").attributes["aria-invalid"] === "true" && focused() === $("key-input"));
$("key-input").value = "AIza-mine";
await run("saveKey")();
equal("a key is saved for the service it is for", saved, [{ api_key: "AIza-mine" }]);
check("once it works, only a summary is left, and the key isn't on the screen any more",
  $("who-body").hidden && $("who-summary").textContent === "Google Gemini reads them. The key works." && $("key-input").value === ""
  && !$("key-input").attributes["aria-invalid"], $("who-summary").textContent);
check("without scans, adding some is next", focused() === $("files-heading"));
run("staged.push({ id: 'a', name: 'a.tif', pages: 1, has_text: false })");
run("finishChoosing")();
check("with some, transcribing is", focused() === $("read-heading"));

// --- a key that isn't accepted ------------------------------------------------------------ //
page = await open(withKeys({ gemini: { set: true, hint: "••••1234", source: "config" } }), "invalid");
({ $, run } = page);
check("it says so before anything is sent", !$("who-body").hidden && /Google Gemini key ending in 1234\. It isn't accepted\./.test($("key-state").textContent)
  && $("key-problem").textContent === "Google doesn't accept this key." && !$("key-check").hidden, $("key-state").textContent);
run("staged.push({ id: 'a', name: 'a.tif' })");
await run("transcribe")();
check("nothing is started with it", /doesn't accept your key\. See step 2\./.test($("read-problem").textContent)
  && !page.requests.some((r) => r.url === "/api/process"), $("read-problem").textContent);
page.answer = server("valid");
await run("checkKey")();
check("new keys can take a minute: checked again, it works", /It works\.$/.test($("key-state").textContent), $("key-state").textContent);
page.reply = false;
await run("removeKey")();
check("removing it asks first", page.asked.length === 1 && !page.requests.some((r) => r.method === "DELETE"));
page = await open(withKeys({ gemini: { set: true, hint: "••••1234", source: "env" } }));
({ $, run } = page);
check("one from the computer's own settings can't be removed here", $("key-remove").hidden
  && /from this computer's GEMINI_API_KEY setting/.test($("key-state").textContent), $("key-state").textContent);
page = await open(withKeys({ gemini: { set: true, hint: "••••1234", source: "config" } }), "unknown");
({ $, run } = page);
check("no answer isn't a bad key", $("who-body").hidden && $("key-problem").textContent === ""
  && $("who-summary").textContent === "Google Gemini reads them.", $("who-summary").textContent);

// --- without an AI service -------------------------------------------------------------------- //
page.requests.length = 0;
await run("chooseWho")("text");
equal("this computer reads print", saved, [{ content_type: "text" }]);
check("which takes no key", $("key-part").hidden && !$("print-note").hidden && !$("who-done").hidden && run("readyToRead")());
check("the languages have names", /^It reads English\./.test($("print-note").textContent), $("print-note").textContent);
await run("chooseWho")("own");
check("or the person types", run("whoReads")() === "You type or paste the text yourself." && run("readyToRead")());
await run("chooseWho")("anthropic");
equal("back to a service", saved[2], { provider: "anthropic", content_type: "handwriting" });
check("which needs a key of its own", !run("readyToRead")() && $("key-help").open && /Anthropic Claude needs a key first/.test(run("whatIsMissing")()));

// --- a ChatGPT plan ------------------------------------------------------------------------------ //
page = await open(withKeys({}, { provider: "openai" }));
({ $, run } = page);
check("signing in comes first, and a key second", !$("plan-part").hidden && !$("plan-sign-in").hidden && !$("key-help").open
  && $("key-help-title").textContent === "Use a key instead");
const signedIn = { signed_in: true, account: "me@example.org", problem: "" };
page = await open(withKeys({ openai: { set: true, hint: "••••9999", source: "config" } }, { provider: "openai", chatgpt_plan: true, chatgpt: signedIn }));
({ $, run } = page);
check("signed in, it says so, and as whom", $("plan-state").textContent === "Using ChatGPT plan, signed in as me@example.org"
  && /Using ChatGPT plan\.$/.test($("who-summary").textContent) && $("plan-sign-in").hidden && !$("plan-sign-out").hidden, $("who-summary").textContent);
check("a key that is there can be used instead, but only if someone says so", !$("key-use").hidden && $("key-state").hidden);
run("backFromSignIn")("#signed-in");
check("the first time, it is explained", $("plan-dialog").open);
$("plan-dialog").close();
run("backFromSignIn")("#signed-in");
check("but only once, and then the next step is next", !$("plan-dialog").open && focused() === $("files-heading"));
await run("signOut")();
check("signed out, the key isn't used by itself: that would cost extra", !run("readyToRead")() && $("plan-sign-out").hidden
  && !$("plan-sign-in").hidden && saved.length === 0);
settings.chatgpt.problem = "Your organization doesn't allow it.";
await run("loadSettings")();
run("backFromSignIn")("#sign-in");
equal("why it didn't work", $("plan-problem").textContent, "Your organization doesn't allow it.");

// --- Advanced settings ------------------------------------------------------------------------------- //
page = await open(sample("settings"));
({ $, run } = page);
const MODEL = (provider, id, label, per_hundred_letters, more = {}) => ({ id, label, provider, provider_label: provider, best_value: false, purpose: "Good.",
  free_possible: false, on_plan: false, per_hundred_letters, input_per_mtok: 1, output_per_mtok: 2, words_right: 96.55, letters_wrong: 0.86, cost_in_test: 2.32, own: null, ...more });
let models = { models: [MODEL("gemini", "small", "Small", 0.23, { best_value: true }), MODEL("gemini", "large", "Large", 1.79),
  MODEL("anthropic", "claude", "Clever", 3.57, { best_value: true }), MODEL("openai", "gpt", "Chatty", 0.07, { best_value: true, words_right: null, letters_wrong: null, cost_in_test: null })],
  own_others: { retired: { pages: 1, words: 90, words_right: 88 } }, published_test: { by: "A Tester", url: "https://tester/", date: "2026-12-21" }, prices_as_of: "2026-12-23", price_lists: [{ company: "Google", url: "https://gemini/prices" }] };
const base = page.answer;
page.answer = (method, url, body) => (url.startsWith("/api/models") ? models : base(method, url, body));
await run("openAdvanced")();
const listed = () => $("models").innerHTML;
check("the best value comes first, and is what is recommended", /Small<\/b> \(recommended\)/.test(listed()) && !/Large<\/b> \(recommended\)/.test(listed()));
const rowOf = (label) => listed().split("<tr ").find((row) => row.includes(`<b>${label}</b>`));
const ticked = () => [...listed().matchAll(/<input type="radio"[^>]*>/g)].filter(([tag]) => / checked /.test(tag)).map(([tag]) => /value="([^"]*)"/.exec(tag)[1]);
check("the models of every service are there", ["Small", "Large", "Clever", "Chatty"].every(rowOf) && listed().split('scope="rowgroup"').length === 4);
check("each says what a hundred letters cost, by our estimate and in the test", /about 23 cents.*\$2\.32 in the test/.test(rowOf("Small")) && /about \$1\.79/.test(rowOf("Large")), listed());
check("and how accurate it is, or that nobody has tested it", /96\.[56]% of words right.*0\.9% of letters wrong/.test(rowOf("Small")) && /Not tested/.test(rowOf("Chatty")));
check("with where the figures are from", /https:\/\/tester\/.*2026-12-21/.test($("model-prices").innerHTML));
check("models that aren't listed any more keep their figures", /retired: 88\.0% of words right, on 1 page\./.test($("model-prices").innerHTML));
check("a service without a key says so", /not set up yet/.test(listed()));
check("own pages have a column only once there are some", !/your own pages/.test(listed()));
equal("until someone chooses one, the recommended one is ticked", ticked(), [""]);
run("chooseModel")({ target: { name: "model", value: "large", dataset: { provider: "gemini" } } });
await page.settle();
equal("a choice is saved for this service only", saved, [{ provider: "gemini", content_type: "handwriting", chosen_models: { gemini: "large" } }]);
await run("loadModels")();
equal("and stays ticked", ticked(), ["large"]);
$("model-service").value = "gemini";
$("model-name").value = " their-newest ";
await run("useOtherModel")();
equal("any other model can be used by its name", saved[1], { provider: "gemini", content_type: "handwriting", chosen_models: { gemini: "their-newest" } });
await run("loadModels")();
check("and is shown", /id="model-other" value="other" checked/.test(listed()) && /value="their-newest"/.test(listed()));
run("chooseModel")({ target: { name: "model", value: "", dataset: { provider: "anthropic" } } });
await page.settle();
equal("a model of another service brings its service along", saved[2], { provider: "anthropic", content_type: "handwriting", chosen_models: { anthropic: "" } });
check("and what that still needs is said", /Anthropic Claude needs a key first.*step 2/.test($("advanced-status").textContent), $("advanced-status").textContent);
models.models[1].own = { pages: 3, words: 700, words_right: 94.2 };
models.models[3].on_plan = true;
await run("loadModels")();
equal("the service's recommended model is ticked", ticked(), [""]);
check("how well one read a person's own pages", /94\.2% of words right.*on 3 pages/.test(rowOf("Large")) && /No pages yet/.test(rowOf("Small")));
check("on a plan no price is shown", /Part of your plan/.test(rowOf("Chatty")) && !/cents|\$/.test(rowOf("Chatty")));

// --- the language of print -------------------------------------------------------------------- //
const before = run("settings");
const print = (language, now) => run("take")(sample("settings", { language, content_type: "text",
  print: { ...sample("settings").print, ...now } }));
print("de-Latf", {});
check("what is read is said, by its name", /^It reads German in old blackletter/.test($("print-note").textContent), $("print-note").textContent);
print("nv", { knows_language: false });
check("and what can't be", /doesn't know Navajo.*accents/.test($("print-note").textContent) && /doesn't know Navajo/.test($("who-summary").textContent)
  && !/good/.test($("who-summary").className), $("who-summary").textContent);
print("en", { error: "It needs macOS 15." });
equal("or that print can't be read at all", $("print-note").textContent, "It needs macOS 15.");
run("take")(before);

const boxes = [{ value: "txt", checked: false }, { value: "pdf", checked: false }];
const group = { querySelectorAll: () => boxes };
run("saveTicked")(group, "outputs", boxes[0], (kinds) => kinds);
check("the last box can't be unticked", boxes[0].checked && saved.length === 3 && /At least one/.test($("advanced-status").textContent));
page.answer = (method, url, body) => (url === "/api/settings" ? page.refuse(400, "This can't be saved: pdf_dpi") : base(method, url, body));
await run("saveAdvanced")({ pdf_dpi: 1 });
equal("what can't be saved isn't passed over", $("advanced-status").textContent, "Not saved: This can't be saved: pdf_dpi");

// --- places in the cloud, and keys for it ------------------------------------------------------------- //
let opens = true;
page.answer = (method, url, body) => (url !== "/api/cloud/check" ? base(method, url, body)
  : opens ? { scans: 1 } : page.refuse(400, "Amazon S3 doesn't let CursBreaker into letters."));
await run("savePlace")("scans_from", "s3://letters/1862");
equal("a place in the cloud is tried at once", $("advanced-status").textContent, "This place can be opened. There is 1 scan in it.");
opens = false;
await run("savePlace")("results_folder", "s3://letters/done");
check("if it can't be opened, it says so, though it is saved", /^It is saved, but it can't be opened yet\. Amazon S3 doesn't let/.test($("advanced-status").textContent)
  && settings.results_folder === "s3://letters/done", $("advanced-status").textContent);
page.requests.length = 0;
await run("savePlace")("scans_from", "/home/me/Scans");
check("a folder of this computer needs no trying", !page.requests.some((r) => r.url === "/api/cloud/check") && $("advanced-status").textContent === "");
saved.length = 0;
const secret = { value: " hush ", dataset: { secret: "s3_secret" } };
await run("saveSecret")(secret);
check("a key is saved, and is gone from the screen", saved[0].s3_secret === "hush" && secret.value === "", saved);
settings.cloud_keys = { ...settings.cloud_keys, s3_secret: true };
run("take")(structuredClone(settings));
run("showAdvanced")();
check("that there is one is said, but not which", /A key is saved/.test($("s3_secret-state").textContent) && !$("s3_secret-state").textContent.includes("hush"));
await run("forgetSecret")({ target: { dataset: { forget: "s3_secret" } } });
check("it can be removed", saved.at(-1).s3_secret === null);
