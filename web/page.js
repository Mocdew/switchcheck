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
  find("by").textContent = `The new model ${worse ? "can be up to" : "must be at least"}`;
  const fine = size >= 0 && size < 100;
  say("bar-problem", fine ? "" : "the bar must be a number from 0 to 99");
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
  readScores();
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
    showEmpty(bar === null ? "Set your bar" : "Check your scores");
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
function showEmpty(headline = "Check your scores") {
  find("result").classList.remove("busy");
  find("body").hidden = true;
  find("steps").hidden = true;
  find("sample-note").hidden = true;
  showHeadline("empty", headline, "The answer shows here once that is fixed.");
}

function showHeadline(is, headline, meaning) {
  find("result").dataset.is = is;
  find("headline").textContent = headline;
  find("meaning").textContent = meaning;
}

function showPart(part, job) {
  if (part.verdict) {
    const headline = { switch: "Switch", dont_switch: "Don't switch" }[part.verdict];
    showHeadline(part.verdict, headline ?? "Not enough data yet", meaning(part, job));
    find("sample-note").hidden = !job.isSample;
    find("result").classList.remove("busy");
    find("body").hidden = false;
    find("steps").hidden = false;
    find("ahead").hidden = part.settled;
    if (!part.settled) showChances(MORE.map(() => "…"), "Working it out");
    if (!job.isSample) barsSeen.add(job.bar);
    showLines(part.lines, job);
  }
  if (part.history) showHistory(part.history, job);
  if (part.ahead) showChances(part.ahead.chances.map((chance) => percent(chance)), part.ahead.even);
}

function meaning({ verdict, settled }, { fresh }) {
  const name = fresh === "new" ? "the new model" : fresh;
  if (verdict === "switch") return `These scores rule out that ${name} misses your bar.`;
  if (verdict === "dont_switch") return `These scores rule out that ${name} clears your bar.`;
  if (settled) return "The scores look settled, but they cannot be trusted. See “Held back” below.";
  return `${fresh === "new" ? "The new model" : fresh} may still clear your bar or miss it.`;
}

function showChances(chances, even) {
  find("chances").replaceChildren(
    ...MORE.map((extra, place) => {
      const cell = element("div");
      cell.append(element("dt", `${commas(extra)} more`), element("dd", chances[place]));
      return cell;
    }),
  );
  find("even").textContent = `${capital(even)}. Ask them on new topics.`;
}

function showLines(lines, { isSample }) {
  const shown = [...lines];
  if (!isSample && barsSeen.size > 1) {
    shown.push(["Careful", "you changed the bar after seeing a result, so the 5% limit may not hold"]);
  }
  find("lines").replaceChildren(
    ...shown.flatMap(([label, text]) => [element("dt", label), element("dd", capital(text))]),
  );
}

const capital = (text) => text[0].toUpperCase() + text.slice(1);

// -- the range -----------------------------------------------------------------------------------

let drawn = null;

function showHistory(history, { bar }) {
  const [topics, , atLeast, atMost] = history.at(-1);
  drawn = { bar, last: history.at(-1) };
  find("chart").setAttribute(
    "aria-label",
    `After ${count(topics, "topic")}, the true change is between ${points(atLeast)} and ` +
      `${points(atMost)} points. Your bar is ${points(bar)}.`,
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

/** The lowest and highest change to show, in points, and the step between grid lines. */
/** One line: the range of the true change, the average in it, and the bar it must clear. */
function draw() {
  const width = find("chart").getBoundingClientRect().width;
  if (!drawn || !width) return;
  const { bar, last: [, change, atLeast, atMost] } = drawn;
  const [low, high] = [Math.min(atLeast, bar), Math.max(atMost, bar)];
  const margin = 56; // Room for the numbers at both ends
  const x = (share) => margin + ((share - low) / (high - low)) * (width - 2 * margin);
  const y = 44;
  const line = (attributes) => shape("line", attributes);
  const label = (at, down, words, anchor) =>
    shape("text", { x: at, y: down, "text-anchor": anchor }, words);
  const near = x(atMost) - x(atLeast) < 60; // Then the numbers go outward, clear of each other
  find("chart").replaceChildren(
    line({ x1: 4, x2: width - 4, y1: y, y2: y, stroke: "var(--line)", "stroke-width": 2 }),
    line({ x1: x(atLeast), x2: x(atMost), y1: y, y2: y, stroke: "var(--tone)", "stroke-width": 12 }),
    line({ x1: x(bar), x2: x(bar), y1: y - 16, y2: y + 16, stroke: "var(--ink)", "stroke-width": 2 }),
    shape("circle", {
      cx: x(change), cy: y, r: 3, fill: "var(--paper)",
    }),
    label(x(bar), 16, `Your bar ${points(bar)}`, "middle"),
    label(x(atLeast), 82, points(atLeast), near ? "end" : "middle"),
    label(x(atMost), 82, points(atMost), near ? "start" : "middle"),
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
    element("th", "Bar", { scope: "col" }),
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
    : "Assumes that the models disagree on 1 question in 8. If they disagree more often, it takes longer.";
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
find("example").addEventListener("click", () => {
  find("scores").value = find("sample").textContent;
  readScores();
  find("old").value = SAMPLE.old;
  find("new").value = SAMPLE.new;
  showVerdict();
});

new ResizeObserver(draw).observe(find("chart"));

showOdds();
readScores(); // Shows the example, or the text that some browsers keep when a page is reloaded
