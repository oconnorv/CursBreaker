// What the page says about money: before a batch, after it, and for a single page. Nobody
// should be surprised by a bill, or be kept away by one that won't come.
import { check, equal, openPage, sample } from "./page.mjs";

const page = await openPage();
const { run } = page;

// --- sums in words ----------------------------------------------------------- //
const [money, moneyRange, about] = [run("money"), run("moneyRange"), run("about")];
equal("less than a cent isn't shown as nothing", [money(0), money(0.0099)], ["less than 1 cent", "less than 1 cent"]);
equal("small sums are in whole cents", [money(0.0123), money(0.158), money(0.994)], ["1 cent", "16 cents", "99 cents"]);
equal("what rounds to a dollar is one", money(0.996), "$1.00");
equal("large ones in dollars and cents", [money(1.234), money(1234.5)], ["$1.23", "$1,234.50"]);
equal("a range says its unit once", moneyRange(0.02, 0.1), "2 to 10 cents");
equal("or both, if they differ", moneyRange(0.5, 4.5), "50 cents to $4.50");
equal("ends that look the same are one sum", moneyRange(1.001, 1.004), "$1.00");
equal("from next to nothing", moneyRange(0.001, 0.05), "up to 5 cents");
equal("'about' only where it makes sense", [about("3 cents"), about("less than 1 cent"), about("up to 5 cents")],
  ["about 3 cents", "less than 1 cent", "up to 5 cents"]);

// --- before a batch ------------------------------------------------------------ //
const price = (changes) => run("priceText")(sample("estimate", changes));
check("print and one's own text are free", /^3 pages\. This is free\.$/.test(price({ pages: 3, billable: false })));
let says = price({ pages: 40, free_possible: false, cost_low: 0.36, cost_high: 1.2 });
equal("it says what it will cost, as a range", says, "40 pages. Estimated cost: about 36 cents to $1.20.");
says = price({ pages: 40 });
check("free with a free key, and what it costs otherwise",
  /free with a free Google key\. If you have turned on billing at Google, the estimated cost is/.test(says), says);
says = price({ pages: 1200, free_per_day: 500, cost_low: 2.8, cost_high: 9 });
check("what is free takes longer than a day, if there is much of it",
  /takes about 3 days: Google reads about 500 pages a day for free/.test(says) && /\$2\.80 to \$9\.00/.test(says), says);
says = price({ on_plan: true });
check("on a plan there is nothing to pay", /nothing to pay: it counts toward the limits of your ChatGPT plan/.test(says), says);
says = price({ free_possible: false, cost_low: 0.36, cost_high: null });
check("where nobody knows the upper end, none is made up", /36 cents or more/.test(says), says);
says = price({ cost_low: null, cost_high: null, model_label: "their-new-model" });
check("nor a price for a model it doesn't know", /doesn't know the price of their-new-model/.test(says), says);
says = run("priceBasis")(sample("estimate", { model_label: "<b>" }));
check("it says what that goes by, and where the real prices are",
  /can only be an estimate/.test(says) && /more than one with little/.test(says) && says.includes('href="https://gemini/prices"'), says);
check("names from elsewhere can't put anything into the page", says.includes("&lt;b&gt;") && !says.includes("<b>"), says);

// It is worked out again whenever the files or the settings change, once they rest.
page.answer = (method, url) => (url === "/api/estimate" ? sample("estimate", { pages: 7 }) : undefined);
run("staged.push({ id: 'a', name: 'a.tif' })");
run("showFiles()"); run("showFiles()");
await page.passTime(300);
equal("the price is asked for once", page.requests.map((r) => r.url), ["/api/estimate"]);
check("and shown", page.$("price").textContent.startsWith("7 pages."), page.$("price").textContent);

// --- after it --------------------------------------------------------------------- //
const cost = (changes) => run("costText")({ ...sample("job").tokens, calls: 3, cost: 0.12, ...changes });
equal("nothing asked, nothing to say", cost({ calls: 0 }), "");
equal("what it has cost", cost({}), "Actual cost: about 12 cents.");
equal("while pages are still being read, it is the sum so far",
  run("costText")({ ...sample("job").tokens, calls: 3, cost: 0.12, free_possible: false, on_plan: "" }, true), "Actual cost so far: about 12 cents.");
check("a free key can't be told from a paid one, so it says both",
  /free if you have a free key\. If you pay for it, the actual cost is about 12 cents/.test(cost({ free_possible: true })));
check("on a plan", /part of your ChatGPT plan/.test(cost({ on_plan: "all", cost: 0 })));
check("partly on a plan", /about 12 cents\. The rest was part of your ChatGPT plan/.test(cost({ on_plan: "some" })));
check("no sum is made up", /doesn't know what this has cost/.test(cost({ cost: null })));
says = run("usageText")({ ...sample("job").tokens, calls: 3, input: 9000, output: 1200, thinking: 300, models: ["A", "B"] });
check("for those who want it exactly: models and tokens",
  /^A and B have read 9,000 tokens and written 1,200, 300 more of them for thinking, in 3 answers\./.test(says), says);
says = run("usageText")({ ...sample("job").tokens, calls: 1, input: 9000, output: 1200, models: ["A"] });
check("without any thinking, that isn't mentioned", /^A has read 9,000 tokens and written 1,200, in 1 answer\./.test(says), says);

// --- one page, read again ------------------------------------------------------------ //
const again = (changes) => run("priceOfOne")(sample("again", changes));
says = again({ free_possible: false, cost_low: 0.009, cost_high: 0.068, or_free: "Another" });
check("a stronger model costs, or a free one reads it",
  /^Estimated cost: up to 7 cents, or nothing with a free Google key: then a smaller model reads it\.$/.test(says), says);
check("or is free, with a free key", /free with a free Google key\. Otherwise the estimated cost is/.test(again({})), again({}));
check("on a plan it counts toward its limits", /limits of your ChatGPT plan/.test(again({ on_plan: true })));
