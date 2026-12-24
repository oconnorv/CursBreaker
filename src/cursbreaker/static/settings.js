"use strict";
// Who reads the pages (step 1), Advanced settings, and how the page itself looks.
// Everything is saved as soon as it is changed. After a change, whatever is listed in
// `whenSettingsChange` is called.

let settings = {};     // as the server has them; the keys themselves never come back
let services = [];     // the AI services, as providers.py describes them
let keyState = "";     // of the chosen service: "", "checking", "works" or "rejected"
let choosing = false;  // whether step 1 shows the choices, or only what was chosen
const whenSettingsChange = [];

// ---- step 1: who reads ---------------------------------------------------- //

const service = () => services.find((s) => s.id === settings.provider);
const usesService = () => settings.content_type === "handwriting";
const hasKey = () => Boolean(settings.keys && settings.keys[settings.provider].set);
// ChatGPT, on the plan the person has signed in with, not with a key.
const onPlan = () => settings.provider === "openai" && settings.chatgpt_plan;
const isSetUp = () => (onPlan() ? settings.chatgpt.signed_in : hasKey());
const readyToRead = () => !usesService() || (isSetUp() && keyState !== "rejected");
const whatIsMissing = () => (settings.provider === "openai" ? "Sign in to ChatGPT first, or paste a key."
  : `${service().label} needs a key first.`);

let changes = 0;
async function change(values) {
  const mine = ++changes;
  const now = await api("POST", "/api/settings", values);
  if (mine === changes) take(now);  // or else something newer is on its way
}

function take(now) {
  settings = now;
  for (const tell of whenSettingsChange) tell();
}

async function loadSettings() {
  services = (await api("GET", "/api/providers")).providers;
  $("who-choices").querySelector("legend").insertAdjacentHTML("afterend", services.map((s) => `
    <label class="choice"><input type="radio" name="who" value="${escapeHtml(s.id)}" />
      <span><b>${escapeHtml(s.label)} reads them</b>
      <span class="hint">${escapeHtml(s.in_brief)}</span></span></label>`).join(""));
  settings = await api("GET", "/api/settings");
  choosing = !readyToRead();
  $("key-help").open = needsKeyHelp();
  showWho();
  checkKey();
}

// How to get a key is there to read right away, unless there is an easier way.
const needsKeyHelp = () => usesService() && !hasKey() && settings.provider !== "openai";

function showWho() {
  const chosen = usesService() ? settings.provider : settings.content_type;
  for (const radio of document.querySelectorAll("input[name=who]")) {
    radio.checked = radio.value === chosen;
  }
  const ready = readyToRead();
  if (!ready) choosing = true;
  $("who-body").hidden = !choosing;
  $("who-chosen").hidden = choosing;
  $("who-done").hidden = !ready;
  const summary = whoReads();
  $("who-summary").textContent = summary;
  $("who-summary").className = "state " + (keyState === "works" || !usesService() ? "good" : "");

  $("print-note").hidden = settings.content_type !== "text";
  $("print-note").textContent = `It is set to read ${languageNames(settings.tesseract_language)}. `
    + "You can choose other languages in Advanced settings.";
  $("key-part").hidden = !usesService();
  if (usesService()) showKeyPart();
}

// "Google Gemini reads them. The key works."
function whoReads() {
  if (settings.content_type === "text") return "This computer reads them. Only print and typing.";
  if (settings.content_type === "own") return "You type or paste the text yourself.";
  const model = settings.chosen_models[settings.provider];
  return `${service().label} reads them${model ? `, with ${settings.model_label}` : ""}.`
    + (onPlan() ? " Using ChatGPT plan." : keyState === "works" ? " The key works." : "");
}

function showKeyPart() {
  const s = service(), key = settings.keys[settings.provider];
  $("cost-note").textContent = s.cost_note;
  $("plan-part").hidden = s.id !== "openai";
  showPlan();
  const state = $("key-state");
  state.hidden = !key.set || onPlan();
  state.className = "state " + ({ works: "good", rejected: "bad" }[keyState] || "");
  state.textContent = `${s.label} key ending in ${key.hint.replace(/^•+/, "")}`
    + (key.source === "env" ? `, from this computer's ${s.env_vars[0]} setting` : "")
    + ({ checking: ". Checking whether it works…", works: ". It works.", rejected: ". It isn't accepted." }[keyState] || ".");
  $("key-use").hidden = !(onPlan() && key.set);
  $("key-check").hidden = keyState !== "rejected" || onPlan();
  $("key-remove").hidden = key.source !== "config" || onPlan();
  $("key-help-title").textContent = key.set ? "Use another key" : s.id === "openai" ? "Use a key instead" : "How to get a key";
  $("key-steps").innerHTML = s.key_steps.map((step) => `<li>${escapeHtml(step)}</li>`).join("");
  $("key-link").href = s.console_url;
  $("key-link").textContent = `Open the page for ${s.short_label} keys (in a new tab)`;
  $("key-label").textContent = `Your ${s.label} key`;
  $("key-hint").textContent = `It is kept on this computer, and is sent to ${s.company} only.`;
}

async function chooseWho(who) {
  const isService = services.some((s) => s.id === who);
  keyState = "";
  await change(isService ? { provider: who, content_type: "handwriting" } : { content_type: who });
  $("key-help").open = needsKeyHelp();
  showKeyProblem("");
  $("plan-problem").textContent = "";
  showWho();
  await checkKey();
}

function showKeyProblem(message) {
  $("key-problem").textContent = message;
  if (message) $("key-input").setAttribute("aria-invalid", "true");
  else $("key-input").removeAttribute("aria-invalid");
}

async function saveKey() {
  const field = $("key-input"), s = service();
  showKeyProblem("");
  if (!field.value.trim()) {
    showKeyProblem("Paste the key here first.");
    field.focus();
    return;
  }
  try {
    await change({ [s.key_field]: field.value });
    await checkKey();
    if (keyState === "rejected") { field.focus(); return; }
    field.value = "";
    $("key-help").open = false;
    announce(`${s.label} is ready.`);
    finishChoosing();
  } catch (e) {
    showKeyProblem(why(e));
    field.focus();
  }
}

// Ask the service whether it accepts the key. That is free. Without an answer, say
// nothing: the key may well be good.
async function checkKey() {
  if (!usesService() || !isSetUp()) return;
  const asked = settings.provider;
  keyState = "checking";
  showWho();
  let answer = { state: "unknown" };
  try { answer = await api("GET", "/api/key-status"); } catch (e) { /* no answer */ }
  if (asked !== settings.provider || !usesService()) return;  // they have moved on
  keyState = { valid: "works", invalid: "rejected" }[answer.state] || "";
  if (keyState === "rejected" && onPlan()) {
    $("plan-problem").textContent = answer.message;
    settings = await api("GET", "/api/settings");  // the login is gone, if it has ended
  } else if (keyState === "rejected") {
    $("key-help").open = true;
    showKeyProblem(answer.message);
  }
  showWho();
}

// ---- signing in with a ChatGPT plan ------------------------------------------ //

function showPlan() {
  const signedIn = settings.chatgpt.signed_in, using = onPlan() && signedIn;
  $("plan-state").hidden = !using;
  $("plan-state").className = "state " + (keyState === "rejected" ? "bad" : "good");
  $("plan-state").textContent = "Using ChatGPT plan"
    + (settings.chatgpt.account ? `, signed in as ${settings.chatgpt.account}` : "");
  $("plan-sign-in").hidden = $("plan-hint").hidden = signedIn && keyState !== "rejected";
  $("plan-use").hidden = !signedIn || onPlan();
  $("plan-usage").hidden = !using;
  $("plan-sign-out").hidden = !signedIn;
}

// Signing in happens at OpenAI, in this tab. The server sends the person back to
// "#signed-in", or to "#sign-in" if it didn't work. This is called for either.
function backFromSignIn(how) {
  history.replaceState(null, "", "/");
  if (how === "#sign-in") {
    startChoosing();
    $("plan-problem").textContent = settings.chatgpt.problem;
    $("plan-sign-in").focus();
  } else if (onPlan() && readyToRead()) {
    if (kept("cb.plan")) { finishChoosing(); return; }
    keep("cb.plan", "explained");
    openDialog($("plan-dialog"));
    $("plan-title").focus();
    $("plan-dialog").addEventListener("close", finishChoosing, { once: true });
  }
}

async function signOut() {
  const now = await api("DELETE", "/api/settings/chatgpt");
  keyState = "";
  take(now);
  $("plan-problem").textContent = now.ended ? ""
    : "You are signed out on this computer, but OpenAI couldn't be told. You can end it there too: "
      + "in the settings of ChatGPT, under “Security and login”, “Login connections”.";
  announce("You are signed out of ChatGPT.");
  $("plan-sign-in").focus();
}

async function useForChatGPT(plan) {
  keyState = "";
  await change({ chatgpt_plan: plan });
  await checkKey();
  (document.querySelector("#key-part .state:not([hidden]) ~ .actions :is(a, button):not([hidden])") || $("who-done")).focus();
}

async function removeKey() {
  const s = service();
  if (!confirm(`Remove the ${s.label} key from this computer? To use ${s.label} again, you would need to paste it, or a new one.`)) return;
  take(await api("DELETE", `/api/settings/api_key?provider=${s.id}`));
  keyState = "";
  $("key-help").open = true;
  showWho();
  $("key-help-title").focus();
  announce("The key has been removed.");
}

function startChoosing() {
  choosing = true;
  showWho();
  document.querySelector("input[name=who]:checked").focus();
}

// What comes after step 1: step 2, or the batch that has been waiting for this.
let afterChoosing = () => $("files-heading").focus();

function finishChoosing() {
  choosing = false;
  showWho();
  afterChoosing();
}

// ---- Advanced settings ----------------------------------------------------- //
// A field with data-setting holds the setting of that name.

const DOCUMENT_LANGUAGES = ["en", "es", "fr", "de", "it", "pt", "nl", "da", "no", "sv", "fi",
  "is", "ga", "gd", "cy", "pl", "cs", "sk", "hu", "ro", "hr", "sl", "lt", "lv", "et", "ru", "uk",
  "el", "la", "yi", "he", "ar", "hy", "tr", "zh", "ja", "ko", "vi", "tl", "haw", "chr", "nv"];

function languageName(code) {
  try { return new Intl.DisplayNames(["en"], { type: "language" }).of(code) || code; }
  catch (e) { return code; }  // a name of Tesseract's own, such as chi_sim
}
const languageNames = (codes) => list((codes || "eng").split("+").map(languageName));

async function openAdvanced() {
  tellAdvanced("");
  showAdvanced();
  openDialog($("advanced"));
  $("advanced-title").focus();
  await loadLists();
}

async function loadLists() {
  try { await Promise.all([loadModels(), loadPrintLanguages()]); }
  catch (e) { tellAdvanced(why(e)); }
}

function tellAdvanced(message, bad = true) {
  $("advanced-status").textContent = message;
  $("advanced-status").className = bad ? "problem" : "state good";
}

function showAdvanced() {
  const languages = $("language");
  if (!languages.options.length || ![...languages.options].some((o) => o.value === settings.language)) {
    const codes = new Set([...DOCUMENT_LANGUAGES, settings.language]);
    languages.innerHTML = [...codes].map((code) => [languageName(code), code]).sort()
      .map(([name, code]) => `<option value="${escapeHtml(code)}">${escapeHtml(name)}</option>`).join("");
  }
  for (const field of $("advanced").querySelectorAll("[data-setting]")) {
    const value = settings[field.dataset.setting];
    if (field.type === "checkbox") field.checked = value;
    else if (field.type === "radio") field.checked = field.value === value;
    else field.value = value;
  }
  $("results_folder").placeholder = settings.results_root;
  const outputs = settings.outputs;
  for (const box of $("outputs").querySelectorAll("input")) {
    box.checked = !outputs.length || outputs.includes(box.value);
  }
}

async function saveAdvanced(values) {
  tellAdvanced("");
  try { await change(values); }
  catch (e) { tellAdvanced(`Not saved: ${why(e)}`); }
  showAdvanced();
}

function advancedChanged(event) {
  const field = event.target, name = field.dataset.setting;
  if (!name) return;
  if (!field.checkValidity()) {
    field.setAttribute("aria-invalid", "true");
    tellAdvanced(`Not saved: ${field.labels[0].textContent.trim()}. ${field.validationMessage}`);
    return;
  }
  field.removeAttribute("aria-invalid");
  saveAdvanced({
    [name]: field.type === "checkbox" ? field.checked
      : field.type === "number" ? Number(field.value) : field.value,
  });
}

// Save which boxes of a row are ticked. At least one has to be.
function saveTicked(group, name, changed, asSetting) {
  const boxes = [...group.querySelectorAll("input")];
  if (boxes.some((box) => box.checked)) {
    saveAdvanced({ [name]: asSetting(boxes.filter((box) => box.checked).map((box) => box.value), boxes.length) });
    return;
  }
  changed.checked = true;
  tellAdvanced("At least one has to stay ticked.");
}

async function loadModels() {
  const s = service();
  $("model-intro").textContent = usesService()
    ? `These are the models of ${s.label}. To use another service, go to step 1 on the start page.`
    : `Step 1 is set to read without an AI service. If you go back to ${s.label}, it uses this model.`;
  const { models, prices_as_of, pricing_url, on_plan } = await api("GET", `/api/models?provider=${s.id}`);
  const price = (m) => (on_plan || m.input_per_mtok === null ? "" : `: 100 pages of old letters cost about ${money(m.per_hundred_letters)}`);
  const rates = (m) => (on_plan || m.input_per_mtok === null ? "" : ` $${m.input_per_mtok.toFixed(2)} for a million tokens read, $${m.output_per_mtok.toFixed(2)} for a million written.`);
  const chosen = settings.chosen_models[s.id] || models[0].id;
  const other = models.every((m) => m.id !== chosen);
  $("models").innerHTML = `<legend class="sr-only">Model of ${escapeHtml(s.label)}</legend>`
    + models.map((m, i) => `
      <label class="choice"><input type="radio" name="model" value="${i ? escapeHtml(m.id) : ""}" ${m.id === chosen ? "checked" : ""} />
        <span><b>${escapeHtml(m.label)}</b>${i ? "" : " (recommended)"}${price(m)}
        <span class="hint">${escapeHtml(m.purpose)}${rates(m)}</span></span></label>`).join("")
    + `<div class="choice"><input type="radio" name="model" id="model-other" value="other" ${other ? "checked" : ""} />
        <span><label for="model-other"><b>Another model</b></label>
        <span class="field-row"><input type="text" id="model-name" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Name of the other model" aria-describedby="model-name-hint" value="${other ? escapeHtml(chosen) : ""}" />
        <button id="model-use" class="btn" type="button">Use it</button></span>
        <span id="model-name-hint" class="hint">Type its name the way ${escapeHtml(s.company)} writes it for developers. It has to be able to look at pictures. CursBreaker can't say beforehand what it will cost.</span></span></div>`;
  $("model-prices").innerHTML = on_plan ? "On your ChatGPT plan, a stronger model uses up more of your limits." : `Prices as of ${escapeHtml(prices_as_of)}. They can change: see
    <a href="${escapeHtml(pricing_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(s.company)}'s own price list (in a new tab)</a>.`;
}

function chooseModel(event) {
  if (event.target.name !== "model") return;
  if (event.target.value === "other") $("model-name").focus();
  else saveAdvanced({ chosen_models: { [settings.provider]: event.target.value } });
}

async function useOtherModel() {
  const name = $("model-name").value.trim();
  if (!name) { tellAdvanced("Type the name of the model first."); return; }
  $("model-other").checked = true;
  await saveAdvanced({ chosen_models: { [settings.provider]: name } });
  if (settings.chosen_models[settings.provider] === name) tellAdvanced(`${name} is used from now on.`, false);
}

async function loadPrintLanguages() {
  const { available, languages, languages_dir, error } = await api("GET", "/api/tesseract");
  const chosen = settings.tesseract_language.split("+");
  $("print-languages").innerHTML = "<legend>Languages of the print that this computer reads</legend>"
    + [...new Set([...languages, ...chosen])].map((code) => `<label><input type="checkbox" value="${escapeHtml(code)}"
        ${chosen.includes(code) ? "checked" : ""} /> ${escapeHtml(languageName(code))}</label>`).join("");
  $("print-languages-hint").innerHTML = available
    ? `Tick only those that your pages are in. To add a language, put its
       <a href="https://github.com/tesseract-ocr/tessdata_fast" target="_blank" rel="noopener noreferrer">.traineddata file (in a new tab)</a>
       into the folder <span class="path">${escapeHtml(languages_dir)}</span>`
    : `${escapeHtml(error)} Handwriting can be read all the same.`;
}

async function putBack() {
  try { take(await api("POST", "/api/settings/recommended")); }
  catch (e) { tellAdvanced(`Not saved: ${why(e)}`); return; }
  showAdvanced();
  await loadLists();
  tellAdvanced("Everything is back as recommended.", false);
}

// ---- how the page looks ------------------------------------------------------ //
// Kept in this browser. "" is what the computer uses, and the normal size.

const computerIsLight = window.matchMedia("(prefers-color-scheme: light)");
const kept = (name) => { try { return localStorage.getItem(name) || ""; } catch (e) { return ""; } };
function keep(name, value) {
  try { if (value) localStorage.setItem(name, value); else localStorage.removeItem(name); }
  catch (e) { /* only until the page is closed, then */ }
}

function showLook() {
  const look = document.documentElement.dataset;
  look.theme = kept("cb.colors") || (computerIsLight.matches ? "light" : "dark");
  look.text = kept("cb.text");
}

function wireLook() {
  // The one thing to take over from earlier versions: light colors were a choice there.
  if (kept("cb.theme") === "light") keep("cb.colors", "light");
  keep("cb.theme", "");
  for (const [name, key] of [["text", "cb.text"], ["colors", "cb.colors"]]) {
    for (const radio of document.querySelectorAll(`#display input[name=${name}]`)) {
      radio.checked = radio.value === kept(key);
      radio.addEventListener("change", () => { keep(key, radio.value); showLook(); });
    }
  }
  computerIsLight.addEventListener("change", showLook);
  $("display-open").onclick = () => openDialog($("display"));
}

function wireSettings() {
  $("who-choices").addEventListener("change", (e) => chooseWho(e.target.value));
  $("who-change").onclick = startChoosing;
  $("who-done").onclick = finishChoosing;
  $("key-save").onclick = saveKey;
  $("key-input").addEventListener("keydown", (e) => { if (e.key === "Enter") saveKey(); });
  $("key-check").onclick = checkKey;
  $("key-remove").onclick = removeKey;
  $("key-use").onclick = () => useForChatGPT(false);
  $("plan-use").onclick = () => useForChatGPT(true);
  $("plan-sign-out").onclick = signOut;
  whenSettingsChange.push(showWho);

  $("advanced-open").onclick = openAdvanced;
  $("advanced").addEventListener("change", advancedChanged);
  $("models").addEventListener("change", chooseModel);
  $("models").addEventListener("click", (e) => { if (e.target.id === "model-use") useOtherModel(); });
  $("models").addEventListener("keydown", (e) => {
    if (e.target.id === "model-name" && e.key === "Enter") useOtherModel();
  });
  // All kinds are saved as "all", so that one a later version adds is among them.
  $("outputs").addEventListener("change", (e) => saveTicked(
    $("outputs"), "outputs", e.target, (kinds, all) => (kinds.length === all ? [] : kinds)));
  $("print-languages").addEventListener("change", (e) => saveTicked(
    $("print-languages"), "tesseract_language", e.target, (codes) => codes.join("+")));
  $("choose-results-folder").onclick = async () => {
    const folder = await chooseFolder("Choose the folder for finished files", settings.results_root);
    if (folder) await saveAdvanced({ results_folder: folder });
  };
  $("recommended").onclick = putBack;
}
