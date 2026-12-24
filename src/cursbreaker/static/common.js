"use strict";
// What every part of the page uses.

const $ = (id) => document.getElementById(id);

// Tell screen readers what has just happened. Emptied first, because the same words
// a second time would not be read out.
let announcing = null;
function announce(message) {
  const place = $("a11y-status");
  place.textContent = "";
  clearTimeout(announcing);
  announcing = setTimeout(() => { place.textContent = message; }, 60);
}

async function api(method, url, body) {
  const request = { method, headers: {} };
  if (body instanceof FormData) request.body = body;
  else if (body !== undefined) {
    request.headers["Content-Type"] = "application/json";
    request.body = JSON.stringify(body);
  }
  const answer = await fetch(url, request);
  if (!answer.ok) {
    let why = answer.statusText;
    try { why = (await answer.json()).detail || why; } catch (e) { /* no words with it */ }
    throw new Error(why);
  }
  return answer.json();
}

// What went wrong, for the person. fetch reports a server that isn't there as a TypeError.
const why = (error) => error instanceof TypeError
  ? "CursBreaker isn't answering. Is it still running?" : error.message;

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Show a list anew. The focus stays on the same button of it, and nothing is touched if
// nothing has changed.
function redraw(place, html) {
  if (place.drawn === html) return;
  const inIt = () => [...place.querySelectorAll("a, button")];
  const at = inIt().indexOf(document.activeElement);
  place.innerHTML = place.drawn = html;
  if (at >= 0 && inIt()[at]) inIt()[at].focus();
}

// ---- words --------------------------------------------------------------- //

const number = (n) => Number(n || 0).toLocaleString("en-US");
const count = (n, what) => `${number(n)} ${what}${n === 1 ? "" : "s"}`;
const list = (items) => new Intl.ListFormat("en").format(items);  // "1, 2, and 5"

// Small sums are easier to grasp in cents than as "$0.03".
function money(dollars) {
  const cents = dollars * 100;
  if (cents < 1) return "less than 1 cent";
  if (Math.round(cents) < 100) return count(Math.round(cents), "cent");
  return "$" + dollars.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

// "2 to 10 cents", "$1.20 to $4.50"
function moneyRange(low, high) {
  const [from, to] = [money(low), money(high)];
  if (from === to) return from;
  if (from.startsWith("less")) return `up to ${to}`;
  return `${to.endsWith("cents") ? from.replace(/ cents?$/, "") : from} to ${to}`;
}

// "about 3 cents", but not "about less than 1 cent"
const about = (sum) => (/^(less|up)/.test(sum) ? sum : `about ${sum}`);

function formatBytes(n) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${i && n < 10 ? n.toFixed(1) : Math.round(n)} ${units[i]}`;
}

// A moment, from seconds since 1970: "3:05 PM", and with the day unless it is today.
function clock(seconds) {
  const then = new Date(seconds * 1000);
  const time = then.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  return then.toDateString() === new Date().toDateString() ? time : `${day(seconds)}, ${time}`;
}
function day(seconds) {
  const then = new Date(seconds * 1000);
  const year = then.getFullYear() === new Date().getFullYear() ? undefined : "numeric";
  return then.toLocaleDateString("en-US", { month: "long", day: "numeric", year });
}

// ---- windows on the page ------------------------------------------------- //

// Open a <dialog>. Closed with one of its data-close buttons, Escape or a click beside
// it, it puts the focus back where it was: the browser does that by itself.
function openDialog(dialog) {
  if (!dialog.open) dialog.showModal();
}

function wireDialogs() {
  for (const dialog of document.querySelectorAll("dialog.modal")) {
    for (const button of dialog.querySelectorAll("[data-close]")) {
      button.addEventListener("click", () => dialog.close());
    }
    dialog.addEventListener("mousedown", (e) => { if (e.target === dialog) dialog.close(); });
  }
}
