"use strict";
// The page itself. engine.js, loaded before it, does the reading and the maths.

const find = (id) => document.getElementById(id);
const SAMPLE = { old: "top", new: "cheap" };

const core = Uint8Array.from(atob(find("core").textContent), (letter) => letter.charCodeAt(0));
const engine = URL.createObjectURL(
  new Blob([find("engine").textContent], { type: "text/javascript" }),
);

/** Runs one job at a time and drops the last one when a new one comes. */
function runner(onPart, onProblem) {
  let worker = null;
  return (job) => {
    worker?.terminate();
    worker = null;
    if (!job) return;
    const current = new Worker(engine);
    worker = current;
    current.onmessage = ({ data }) => {
      if (current !== worker) return; // Sent just before it was stopped
      if (data.done || data.problem) {
        current.terminate();
        worker = null;
      }
      if (data.problem) onProblem(data.problem);
      else if (!data.done) onPart(data, job);
    };
    current.onerror = () => onProblem("this browser cannot run the page's engine");
    current.postMessage({ wasm: core, job });
  };
}

function element(name, text, attributes = {}) {
  const made = document.createElement(name);
  if (text !== undefined) made.textContent = text;
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
}

function say(id, problem) {
  find(id).textContent = problem ? `${problem[0].toUpperCase()}${problem.slice(1)}.` : "";
  find(id).hidden = !problem;
}

// -- 1. the bar ----------------------------------------------------------------------------------

/** The bar as a share, or null if it cannot be used. */
function readBar() {
  const size = find("size").valueAsNumber;
  const worse = find("direction").value === "-1";
  find("by").textContent = `In 100 questions, the new AI ${worse ? "can get up to" : "must get at least"}`;
  const fine = size >= 0 && size < 100;
  say("bar-problem", fine ? "" : "the limit must be a number from 0 to 99");
  if (!fine) return null;
  return size === 0 ? 0 : (worse ? -size : size) / 100;
}

// -- 2. the scores -------------------------------------------------------------------------------

let table = null;
let start = null;
let barsSeen = new Set(); // Bars that showed a verdict for these scores

function readScores() {
  const text = find("scores").value;
  table = null;
  // The same first question means the same check, perhaps with more questions at the end.
  const first = text.trim().split(/\r?\n/, 2).join("\n");
  if (first && first !== start) [start, barsSeen] = [first, new Set()];
  find("columns").hidden = true;
  say("problem", "");
  showMarks();
  if (text.trim()) {
    try {
      const read = parseTable(text);
      offerColumns(read);
      table = read;
    } catch (error) {
      if (!(error instanceof Problem)) throw error;
      say("problem", error.message);
    }
  }
  showVerdict();
}

function offerColumns(read) {
  if (read.columns.length < 2) {
    throw new Problem("the first line must name at least two columns, separated by commas");
  }
  if (!read.rows.length) throw new Problem("the file has no scores");
  // Without two clean columns, offer them all: the verdict then names the first bad score.
  const clean = [...new Set(scoreColumns(read))].filter((name) => name !== "group");
  const others = [...new Set(read.columns)].filter((name) => name !== "group");
  const names = clean.length >= 2 ? clean : others;
  if (names.length < 2) throw new Problem("the file needs one column of scores for each model");
  const named = names.includes("old") && names.includes("new");
  const chosen = named ? { old: "old", new: "new" } : { old: names[0], new: names[1] };
  for (const [id, first] of Object.entries(chosen)) {
    const kept = names.includes(find(id).value) ? find(id).value : null;
    find(id).replaceChildren(...names.map((name) => element("option", name, { value: name })));
    find(id).value = kept ?? first;
  }
  if (find("old").value === find("new").value) {
    find("old").value = chosen.old;
    find("new").value = chosen.new;
  }
  find("columns").hidden = false;
}

async function readFile(file) {
  if (!file) return;
  find("scores").value = await file.text();
  unsaved = false;
  readScores();
}

// Marking by hand writes the same text as a file would hold, so there is one copy of the results.
const MARKS = "old,new";
let unsaved = false;

/** The marks as lines like "1,0", or null if the text did not come from marking. */
function readMarks() {
  const [first, ...marks] = find("scores").value.trim().split(/\r?\n/);
  if (!first) return [];
  return first === MARKS && marks.every((mark) => /^[01],[01]$/.test(mark)) ? marks : null;
}

function showMarks() {
  const marks = readMarks();
  find("marking").hidden = !marks;
  find("clear").hidden = Boolean(marks);
  find("next").textContent = marks
    ? `Question ${commas(marks.length + 1)}: who got it right?`
    : "Your results";
  if (!marks) find("sheet").open = true;
  find("undo").disabled = find("save").disabled = !marks?.length;
}

function writeMarks(marks) {
  find("scores").value = marks.length ? `${[MARKS, ...marks].join("\n")}\n` : "";
  unsaved = marks.length > 0;
  readScores();
}

function saveMarks() {
  const link = element("a", undefined, { download: "ai-comparison.csv" });
  link.href = URL.createObjectURL(new Blob([find("scores").value], { type: "text/csv" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  unsaved = false;
}

// -- 3. the answer -------------------------------------------------------------------------------

const sample = parseTable(find("sample").textContent);

const judge = runner(showPart, (problem) => {
  showEmpty();
  say("problem", problem);
});

function showVerdict() {
  const bar = readBar();
  const isSample = !find("scores").value.trim();
  judge(null);
  if (bar === null || !(table || isSample)) {
    showEmpty(bar === null ? "Set your limit" : "Check your results");
    return;
  }
  if (table) say("problem", "");
  find("result").classList.add("busy");
  const names = isSample ? SAMPLE : { old: find("old").value, new: find("new").value };
  judge({
    kind: "verdict", bar, table: isSample ? sample : table, old: names.old, fresh: names.new, isSample,
  });
}

/** There is no answer until the reader fixes something. */
function showEmpty(headline = "Check your results") {
  find("result").classList.remove("busy");
  find("body").hidden = true;
  find("exact").hidden = true;
  find("figures-of").textContent = "Your own figures show here once your limit and results can be read.";
  find("sample-note").hidden = true;
  showHeadline("empty", headline, "The answer shows here once that is fixed.");
}

function showHeadline(is, headline, meaning) {
  find("result").dataset.is = is;
  find("headline").textContent = headline;
  find("meaning").textContent = meaning;
}

/** What to call the models: their column names, unless those are only "old" and "new". */
function names({ old, fresh, isSample }) {
  return {
    now: isSample || old === "old" ? "your current AI" : `“${old}”`,
    next: isSample || fresh === "new" ? "the new AI" : `“${fresh}”`,
  };
}

function showPart(part, job) {
  if (part.verdict) {
    const headline = { switch: "Yes, switch", dont_switch: "No, don’t switch" }[part.verdict];
    const unclear = part.heldBack ? "Something looks off" : "Too early to tell";
    showHeadline(part.verdict, headline ?? unclear, meaning(part, job));
    find("sample-note").hidden = !job.isSample;
    find("result").classList.remove("busy");
    find("body").hidden = false;
    find("exact").hidden = false;
    find("figures-of").textContent = job.isSample
      ? "These belong to the example. Mark your first question to see your own."
      : "The statistics behind your answer.";
    find("ahead").hidden = find("even").hidden = part.settled;
    if (!part.settled) showChances(null);
    if (!job.isSample) barsSeen.add(job.bar);
    find("careful").hidden = job.isSample || barsSeen.size < 2;
    find("held").hidden = !part.heldBack;
    find("held").textContent =
      `${capital(names(job).now)} gets fewer than half right. Two AIs that both fail can look ` +
      "equally good, so this is no reason to switch. Check your questions and marks.";
    showScored(part, job);
    showLines(part.lines);
  }
  if (part.history) showHistory(part.history, job);
  if (part.ahead) showChances(part.ahead);
}

function meaning({ verdict, heldBack, questions }, job) {
  const next = capital(names(job).next);
  if (verdict === "switch") return `${next} meets your limit, and this is very unlikely to be luck.`;
  if (verdict === "dont_switch") {
    return `${next} misses your limit, and this is very unlikely to be bad luck.`;
  }
  if (heldBack) return "The results can’t be trusted yet. See why below.";
  const seen = questions === 1 ? "1 question is" : `${commas(questions)} questions are`;
  return `${next} could still meet your limit or miss it. ${seen} not enough to be sure.`;
}

function showScored({ before, after, questions, later, passFail, settled, heldBack }, job) {
  const { now, next } = names(job);
  const [first, second] = [percent(before), percent(after)];
  const scores = passFail
    ? `got ${first} right and ${next} ${second}`
    : `scored ${first} and ${next} ${second}`;
  const ignored = settled && later && !heldBack ? " That settled it, so later ones do not count." : "";
  const size = `${settled ? "the first " : ""}${count(questions, "question")}`;
  find("scored").textContent = `In ${size}, ${now} ${scores}.${ignored}`;
}

function showChances(ahead) {
  find("chances").replaceChildren(
    ...MORE.map((extra, place) => {
      const cell = element("div");
      const chance = ahead ? percent(ahead.chances[place]) : "…";
      cell.append(element("dt", `${commas(extra)} more`), element("dd", chance));
      return cell;
    }),
  );
  if (!ahead) find("even").textContent = "Working out how many more you need.";
  else if (ahead.evenAt === null) {
    find("even").textContent = "Too close to call: even 10,000 more questions may not settle it.";
  } else {
    const more = count(ahead.evenAt, "more question");
    find("even").textContent = `About ${more} would give you a 50:50 chance of a clear answer.`;
  }
}

function showLines(lines) {
  find("lines").replaceChildren(
    ...lines.flatMap(([label, text]) => [element("dt", label), element("dd", capital(text))]),
  );
}

const capital = (text) => text[0].toUpperCase() + text.slice(1);

// -- the range -----------------------------------------------------------------------------------

let drawn = null;

function showHistory(history, { bar }) {
  const [, , atLeast, atMost] = history.at(-1);
  drawn = { bar, last: history.at(-1) };
  find("chart").setAttribute(
    "aria-label",
    `In every 100 questions, the new AI could be from ${gap(atLeast)} to ${gap(atMost)}. Your limit is ${gap(bar)}.`,
  );
  find("history").replaceChildren(
    ...history.map(([size, ...changes]) => {
      const row = element("tr");
      row.append(element("th", commas(size), { scope: "row" }));
      row.append(...changes.map((change) => element("td", points(change))));
      return row;
    }),
  );
  draw();
}

function shape(name, attributes, text) {
  const made = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  if (text !== undefined) made.textContent = text;
  return made;
}

/** A change in whole right answers per 100, in words. */
function gap(change) {
  const size = Math.round(Math.abs(100 * change));
  return size ? `${size} ${change < 0 ? "worse" : "better"}` : "the same";
}

/** One line: the range of the true change, and the limit it must clear. */
function draw() {
  const width = find("chart").getBoundingClientRect().width;
  if (!drawn || !width) return;
  const { bar, last: [, , atLeast, atMost] } = drawn;
  const [low, high] = [Math.min(atLeast, bar), Math.max(atMost, bar)];
  const margin = 64; // Room for the words at both ends
  const x = (share) => margin + ((share - low) / (high - low)) * (width - 2 * margin);
  const y = 44;
  const line = (attributes) => shape("line", attributes);
  const label = (at, down, words, anchor = "middle") =>
    shape("text", { x: at, y: down, "text-anchor": anchor }, words);
  const near = x(atMost) - x(atLeast) < 76; // Then the words go outward, clear of each other
  find("chart").replaceChildren(
    line({ x1: 4, x2: width - 4, y1: y, y2: y, stroke: "var(--line)", "stroke-width": 2 }),
    line({ x1: x(atLeast), x2: x(atMost), y1: y, y2: y, stroke: "var(--tone)", "stroke-width": 12 }),
    line({ x1: x(bar), x2: x(bar), y1: y - 16, y2: y + 16, stroke: "var(--ink)", "stroke-width": 2 }),
    label(x(bar), 16, "Your limit"),
    label(x(atLeast), 82, gap(atLeast), near ? "end" : "middle"),
    label(x(atMost), 82, gap(atMost), near ? "start" : "middle"),
  );
}

// -- the odds ------------------------------------------------------------------------------------

const askOdds = runner(
  ({ bar, chances }) => {
    const row = find("odds").querySelector(`[data-bar="${bar}"]`);
    row.replaceChildren(row.firstChild, ...chances.map((chance) => element("td", percent(chance))));
  },
  (problem) => {
    find("assumed").textContent = `${capital(problem)}.`;
  },
);

function showOdds() {
  const bar = readBar();
  if (bar === null) return;
  const kind = find("kind").value;
  const sideBySide = kind === "side_by_side";
  const bars = [...new Set([...EVEN_MODELS[kind].bars, bar])].sort((a, b) => a - b);
  const head = element("tr");
  head.append(
    element("th", "You would accept", { scope: "col" }),
    ...SIZES.map((size) => element("th", commas(size), { scope: "col" })),
  );
  find("odds").tHead.replaceChildren(head);
  find("odds").tBodies[0].replaceChildren(
    ...bars.map((each) => {
      const row = element("tr", undefined, { "data-bar": each });
      const yours = each === bar ? " (yours)" : "";
      if (yours) row.className = "yours";
      row.append(
        element("th", capital(barText(each, sideBySide)) + yours, { scope: "row" }),
        ...SIZES.map(() => element("td", "…")),
      );
      return row;
    }),
  );
  find("assumed").textContent = sideBySide
    ? "Assumes that one answer is preferred on half of the questions."
    : "Assumes that only one of them is right on 1 question in 8. If that happens more often, it takes longer.";
  askOdds({ kind: "odds", bars, mix: kind });
}

// -- start ---------------------------------------------------------------------------------------

for (const id of ["size", "direction"]) {
  find(id).addEventListener("change", () => {
    showVerdict();
    showOdds();
  });
}
for (const id of ["old", "new"]) find(id).addEventListener("change", showVerdict);
find("kind").addEventListener("change", showOdds);

for (const button of document.querySelectorAll("[data-mark]")) {
  button.addEventListener("click", () => writeMarks([...readMarks(), button.dataset.mark]));
}
find("undo").addEventListener("click", () => writeMarks(readMarks().slice(0, -1)));
find("save").addEventListener("click", saveMarks);
find("clear").addEventListener("click", () => writeMarks([]));
window.addEventListener("beforeunload", (event) => {
  if (unsaved) event.preventDefault();
});

let typing;
find("scores").addEventListener("input", () => {
  clearTimeout(typing);
  typing = setTimeout(readScores, 300);
});
// A file can be dropped anywhere, so that a near miss does not open it in place of the page.
document.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  find("scores").classList.add("over");
});
document.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) find("scores").classList.remove("over");
});
document.addEventListener("drop", (event) => {
  find("scores").classList.remove("over");
  if (!event.dataTransfer.files.length) return; // Dropped text goes in by itself
  event.preventDefault();
  readFile(event.dataTransfer.files[0]);
});
find("choose").addEventListener("click", () => find("file").click());
find("file").addEventListener("change", () => {
  readFile(find("file").files[0]);
  find("file").value = ""; // So that the same file can be read again after a change
});
new ResizeObserver(draw).observe(find("chart"));

/** Shows the page that the address names, and the check itself for any other address. */
function showPage() {
  const pages = [...document.querySelectorAll("[data-page]")];
  const asked = location.hash.slice(1);
  const page = pages.some((each) => each.dataset.page === asked) ? asked : "check";
  for (const each of pages) each.hidden = each.dataset.page !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${page}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", showPage);

showPage();
showOdds();
readScores(); // Shows the example, or the text that some browsers keep when a page is reloaded
