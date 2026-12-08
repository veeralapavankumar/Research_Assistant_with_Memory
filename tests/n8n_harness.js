// Runs one n8n Code-node script (runOnceForEachItem semantics) in a BARE vm context.
// Like the real n8n Code-node sandbox, the context has only the JavaScript built-ins: no `URL`,
// `require`, `process`, `console`, `fetch`... (real n8n failed on `new URL(...)`: ReferenceError).
// stdin:  {"code": "...", "json": {...}, "nodes": {"Node Name": {...}}}
// stdout: the value the script returned (JSON).
const fs = require('fs');
const vm = require('vm');

const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const nodes = input.nodes || {};
const sandbox = vm.createContext({});
const $ = (name) => {
  if (!(name in nodes)) throw new Error(`unknown node: ${name}`);
  const entry = JSON.parse(JSON.stringify(nodes[name]));
  return { first: () => ({ json: entry }), item: { json: entry }, all: () => [{ json: entry }] };
};
const fn = vm.runInContext(`(function ($json, $) {\n${input.code}\n})`, sandbox);
const result = fn(JSON.parse(JSON.stringify(input.json)), $);
process.stdout.write(JSON.stringify(result === undefined ? null : result));
