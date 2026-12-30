"use strict";
// Reads a file of scores and explains the verdict, like `switchcheck verdict` in Python. The maths
// is the Rust core, as WebAssembly. tests/test_page.py checks that both give the same text.

const HEADLINES = {
  switch: "SWITCH",
  dont_switch: "DON'T SWITCH",
  not_enough_data: "NOT ENOUGH DATA YET",
};
const VERDICTS = { 1: "switch", "-1": "dont_switch", 0: "not_enough_data" };
const ERROR_RATE = 0.05;
const MORE = [250, 500, 1000, 2000];
const SIZES = [100, 200, 300, 500, 1000];
// Votes for the odds when both models are equally good, as [vote, share]
const EVEN_MODELS = {
  scores: { bars: [-0.1, -0.05, -0.03, -0.02], mix: [[-1, 1 / 16], [0, 7 / 8], [1, 1 / 16]] },
  side_by_side: { bars: [-0.2, -0.15, -0.1, -0.05], mix: [[-1, 1 / 4], [0, 1 / 2], [1, 1 / 4]] },
};

// -- the Rust core -------------------------------------------------------------------------------

async function loadCore(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const rust = instance.exports;

  function call(name, numbers, ...options) {
    const place = rust.input(numbers.length);
    new Float64Array(rust.memory.buffer, place, numbers.length).set(numbers);
    const count = rust[name](...options);
    if (count < 0) {
      const text = new Uint8Array(rust.memory.buffer, rust.problem(), rust.problem_length());
      throw new Problem(new TextDecoder().decode(text));
    }
    return Array.from(new Float64Array(rust.memory.buffer, rust.output(), count));
  }

  return {
    read(bar, votes) {
      const [verdict, settledAt, change, atLeast, atMost] = call("read", votes, bar, ERROR_RATE);
      return { verdict: VERDICTS[verdict], settledAt, change, atLeast, atMost };
    },
    forecast(bar, votes) {
      const numbers = call("forecast", [...MORE, ...votes], bar, ERROR_RATE, MORE.length);
      const evenChanceAt = numbers.pop();
      return { chances: numbers, evenChanceAt: Number.isNaN(evenChanceAt) ? null : evenChanceAt };
    },
    /** The chance of a verdict, of either kind, by each of SIZES. */
    odds(bar, kind) {
      const mix = EVEN_MODELS[kind].mix.flat();
      const numbers = call("odds", [...SIZES, ...mix], bar, ERROR_RATE, SIZES.length);
      return SIZES.map((_, place) => numbers[2 * place] + numbers[2 * place + 1]);
    },
  };
}

/** Something the reader can fix. */
class Problem extends Error {}

// -- the file ------------------------------------------------------------------------------------

/** Read CSV text into columns and rows. */
function parseTable(text) {
  const lines = readCsv(text.replace(/^\uFEFF/, ""));
  const columns = lines.length ? lines[0].cells : [];
  const rows = lines.slice(1).filter((row) => row.cells.length);
  for (const row of rows) {
    if (row.cells.length > columns.length) {
      throw new Problem(`line ${row.line} has more cells than the header`);
    }
  }
  return { columns, rows };
}

function readCsv(text) {
  const rows = [];
  let cells = [];
  let cell = "";
  let started = false; // Something on this line, even an empty quoted cell
  let quoted = false;
  let line = 1;
  const endRow = () => {
    if (started) cells.push(cell);
    rows.push({ line, cells });
    [cells, cell, started] = [[], "", false];
  };
  for (let place = 0; place < text.length; place += 1) {
    const letter = text[place];
    const lineBreak = letter === "\n" || (letter === "\r" && text[place + 1] !== "\n");
    if (quoted) {
      if (letter !== '"') cell += letter;
      else if (text[place + 1] === '"') [cell, place] = [`${cell}"`, place + 1];
      else quoted = false;
    } else if (letter === '"' && cell === "") {
      [quoted, started] = [true, true];
    } else if (letter === ",") {
      cells.push(cell);
      [cell, started] = ["", true];
    } else if (lineBreak) {
      endRow();
    } else if (letter !== "\r") {
      cell += letter;
      started = true;
    }
    if (lineBreak) line += 1;
  }
  if (started) endRow();
  return rows;
}

function toScore(text = "") {
  const number = /^\s*[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?\s*$/i.test(text) ? Number(text) : -1;
  return number >= 0 && number <= 1 ? number : null;
}

/** The columns that hold a score in every row. */
function scoreColumns({ columns, rows }) {
  if (!rows.length) return [];
  return columns.filter(
    (name) => rows.every((row) => toScore(row.cells[columns.lastIndexOf(name)]) !== null),
  );
}

/** Group the rows into topics, each placed where its first row is. */
function toTopics({ columns, rows }, old, fresh) {
  if (old === fresh) {
    throw new Problem(`the old and new scores are the same column, '${old}'`);
  }
  for (const name of [old, fresh]) {
    if (!columns.includes(name)) {
      throw new Problem(`no column '${name}'. The file has: ${columns.join(", ")}`);
    }
  }
  const topics = [];
  const groups = new Map();
  const groupPlace = columns.lastIndexOf("group");
  for (const { line, cells } of rows) {
    const [before, after] = [old, fresh].map((name) => {
      const text = cells[columns.lastIndexOf(name)];
      const number = toScore(text);
      if (number === null) {
        throw new Problem(
          `line ${line}: '${name}' must be a score from 0 to 1 (got '${text ?? ""}')`,
        );
      }
      return number;
    });
    const group = (cells[groupPlace] ?? "").trim();
    let topic = group ? groups.get(group) : undefined;
    if (!topic) {
      topic = { old: [], new: [] };
      topics.push(topic);
      if (group) groups.set(group, topic);
    }
    topic.old.push(before);
    topic.new.push(after);
  }
  if (!topics.length) throw new Problem("the file has no scores");
  return topics;
}

const toVotes = (topics) =>
  topics.map((topic) => mean(topic.new.map((score, place) => score - topic.old[place])));

// -- the report ----------------------------------------------------------------------------------

/** The verdict after the guard, with the reading behind it. */
function decide(core, bar, topics) {
  const reading = core.read(bar, toVotes(topics));
  const counted = topics.slice(0, reading.settledAt || topics.length);
  const before = mean(counted.map((topic) => mean(topic.old)));
  const after = mean(counted.map((topic) => mean(topic.new)));
  // Questions that both models fail look like agreement, and agreement reads as "switch".
  const heldBack = reading.verdict === "switch" && before < 0.5;
  const verdict = heldBack ? "not_enough_data" : reading.verdict;
  return { verdict, reading, heldBack, counted, before, after, topics: topics.length };
}

/** The lines of the report, as [label, text]. Without a forecast, its lines are left out. */
function explain(decision, bar, old, ahead) {
  const { reading, counted, before, after } = decision;
  const pairs = counted.flatMap((topic) => topic.old.map((score, i) => [score, topic.new[i]]));
  const passFail = pairs.flat().every((score) => score === 0 || score === 1);
  const bothFailed = pairs.filter(([a, b]) => a === 0 && b === 0).length;
  const size = `${count(pairs.length, "question")} on ${count(counted.length, "topic")}`;
  const lines = [
    ["Your bar", barText(bar)],
    [
      reading.settledAt ? "Counted" : "So far",
      `${percent(before, 1)} → ${percent(after, 1)} ${passFail ? "passed" : "average score"} ` +
        `(${points(reading.change)} points), ${size}`,
    ],
    ["Both failed", `${commas(bothFailed)} of ${count(pairs.length, "question")}`],
    ["True change", `between ${points(reading.atLeast)} and ${points(reading.atMost)} points`],
  ];
  if (decision.heldBack) {
    lines.push([
      "Held back",
      `the votes say switch, but ${old} scores under 50%. ` +
        "Check the questions and the scoring: more of the same will not help",
    ]);
  }
  if (reading.settledAt) {
    const later = decision.topics - reading.settledAt;
    const ignored = later ? `. The ${count(later, "later topic")} cannot undo it` : "";
    lines.push(["Settled", `after ${count(reading.settledAt, "topic")}${ignored}`]);
  } else if (ahead) {
    const chances = MORE.map((extra, i) =>
      i
        ? `${commas(extra)}: ${percent(ahead.chances[i])}`
        : `${commas(extra)} on new topics: ${percent(ahead.chances[i])} chance of a verdict`,
    );
    lines.push(["More questions", chances.join(" | ")], ["", evenText(ahead.evenChanceAt)]);
  }
  return lines;
}

const evenText = (votes) =>
  votes === null
    ? "even 10,000 would not give an even chance"
    : `about ${commas(rounded(votes))} for an even chance`;

/** The whole report as text, the same as the command prints. */
function reportText(core, bar, text, old, fresh) {
  const topics = toTopics(parseTable(text), old, fresh);
  const decision = decide(core, bar, topics);
  const ahead = decision.reading.settledAt ? null : core.forecast(bar, toVotes(topics));
  const lines = explain(decision, bar, old, ahead);
  const table = lines.map(([label, value]) => `${label.padEnd(15)} ${value}`).join("\n");
  return `${HEADLINES[decision.verdict]}   ${old} → ${fresh}\n\n${table}`;
}

/** What you would have seen on the way, as [topics, change, at least, at most]. */
function history(core, bar, votes, last) {
  // Many different votes make each look slow, so there are fewer of them.
  const looks = Math.min(last, 60, Math.max(8, Math.floor(60_000 / new Set(votes).size)));
  const sizes = Array.from({ length: looks }, (_, i) => Math.round(((i + 1) * last) / looks));
  return sizes.map((size) => {
    const { change, atLeast, atMost } = core.read(bar, votes.slice(0, size));
    return [size, change, atLeast, atMost];
  });
}

// -- numbers as Python writes them ---------------------------------------------------------------

/** Rounds exact halves to the even digit, as Python does. */
function fixed(number, digits = 0) {
  const usual = Math.abs(number).toFixed(digits);
  const exact = Math.abs(number).toFixed(60);
  const point = exact.indexOf(".") + 1;
  let text = usual;
  if (/^50*$/.test(exact.slice(point + digits))) {
    const down = exact.slice(0, point + digits).replace(/\.$/, "");
    text = Number(down.at(-1)) % 2 ? usual : down;
  }
  return number < 0 && Number(text) ? `-${text}` : text;
}

function mean(numbers) {
  let [sum, lost] = [0, 0]; // Keeps the digits that adding would drop
  for (const number of numbers) {
    const next = sum + number;
    lost += Math.abs(sum) >= Math.abs(number) ? sum - next + number : number - next + sum;
    sum = next;
  }
  return (sum + lost) / numbers.length;
}

const percent = (share, digits = 0) => `${fixed(share * 100, digits)}%`;

function points(change) {
  const text = fixed(100 * change, 1);
  return text.startsWith("-") ? text : `+${text}`;
}

const commas = (number) => number.toLocaleString("en-US");

const count = (number, noun) => `${commas(number)} ${noun}${number === 1 ? "" : "s"}`;

function barText(bar, sideBySide = false) {
  if (bar === 0) return sideBySide ? "preferred at least as often" : "at least as good";
  const size = Number(Math.abs(100 * bar).toPrecision(6));
  const many = `${size} ${size === 1 ? "point" : "points"}`;
  if (sideBySide) {
    return bar < 0
      ? `preferred up to ${many} less often is fine`
      : `preferred at least ${many} more often`;
  }
  return bar < 0 ? `up to ${many} worse is fine` : `at least ${many} better`;
}

/** The forecast is simulated, so its last digits mean nothing. */
function rounded(votes) {
  const unit = votes >= 1000 ? 100 : votes >= 100 ? 10 : 1;
  return Number(fixed(votes / unit)) * unit;
}

// -- in a worker, so that the page stays quick -----------------------------------------------------

/** Answers one job in parts, the quick ones first. */
function work(core, job, send) {
  if (job.kind === "odds") {
    for (const bar of job.bars) send({ bar, chances: core.odds(bar, job.mix) });
    return;
  }
  const topics = toTopics(job.table, job.old, job.fresh);
  const votes = toVotes(topics);
  const decision = decide(core, job.bar, topics);
  const { verdict, reading } = decision;
  const settled = Boolean(reading.settledAt);
  const { heldBack, before, after, counted } = decision;
  const pairs = counted.flatMap((topic) => topic.old.map((score, i) => [score, topic.new[i]]));
  send({
    verdict, settled, heldBack, before, after,
    questions: pairs.length,
    later: topics.slice(counted.length).flatMap((topic) => topic.old).length,
    passFail: pairs.flat().every((score) => score === 0 || score === 1),
    lines: explain(decision, job.bar, job.old, null),
  });
  send({ history: history(core, job.bar, votes, reading.settledAt || votes.length) });
  if (!settled) {
    const { chances, evenChanceAt } = core.forecast(job.bar, votes);
    send({ ahead: { chances, evenAt: evenChanceAt === null ? null : rounded(evenChanceAt) } });
  }
}

if (typeof WorkerGlobalScope !== "undefined") {
  self.onmessage = async ({ data }) => {
    try {
      work(await loadCore(data.wasm), data.job, (part) => self.postMessage(part));
      self.postMessage({ done: true });
    } catch (error) {
      const known = error instanceof Problem;
      self.postMessage({ problem: known ? error.message : `something broke: ${error.message}` });
    }
  };
}

if (typeof module !== "undefined") {
  module.exports = {
    EVEN_MODELS, Problem, barText, fixed, loadCore, parseTable, reportText, scoreColumns, work,
  };
}
