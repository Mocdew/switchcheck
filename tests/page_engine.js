// Runs the built page's own engine on the jobs that test_page.py sends, one JSON list on stdin.
"use strict";
const fs = require("node:fs");

const page = fs.readFileSync(process.argv[2], "utf8");
const part = (id) => page.match(new RegExp(`<script[^>]*id="${id}">([^]*?)</script>`))[1];
const loaded = { exports: {} };
new Function("module", part("engine"))(loaded);
const { Problem, barText, fixed, loadCore, parseTable, reportText, work } = loaded.exports;

const kinds = {
  report: (core, { bar, text, old, new: fresh }) => reportText(core, bar, text, old, fresh),
  odds: (core, { bar, mix }) => core.odds(bar, mix),
  bar: (core, { bar, side_by_side: sideBySide }) => barText(bar, sideBySide),
  fixed: (core, { number, digits }) => fixed(number, digits),
  parts: (core, { bar, text, old, new: fresh }) => {
    const parts = [];
    const job = { kind: "verdict", bar, table: parseTable(text), old, fresh };
    work(core, job, (part) => parts.push(part));
    return Object.assign({}, ...parts);
  },
};

(async () => {
  const core = await loadCore(Buffer.from(part("core"), "base64"));
  const results = JSON.parse(fs.readFileSync(0, "utf8")).map((job) => {
    try {
      return kinds[job.kind](core, job);
    } catch (error) {
      if (!(error instanceof Problem)) throw error;
      return `problem: ${error.message}`;
    }
  });
  process.stdout.write(JSON.stringify(results));
})();
