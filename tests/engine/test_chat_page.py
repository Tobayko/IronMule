"""Chat limits reach the API and can match the initial hardware calibration."""
import json
import re
import shutil
import subprocess

import pytest

from ironmule_product.chat_page import CHAT_PAGE
from ironmule_product.placement_training import covered, workload
from ironmule_product.types import GenerationRequest


def test_chat_offers_limits_for_initial_and_adapted_placement():
    select = CHAT_PAGE.split('<select id="limit"', 1)[1].split('</select>', 1)[0]
    assert 'aria-describedby="limitHint"' in select
    options = re.findall(r'<option value="(\d+)"( selected)?>', select)
    assert [int(limit) for limit, selected in options if selected] == [1024]
    limits = {int(limit) for limit, _ in options}
    assert {4, 8, 64, 128} <= limits
    initial = workload([], 2)
    assert covered(initial, 120, 64, [0, 0])
    assert not covered(initial, 120, 1024, [0, 0])
    for limit in limits - {1024}:
        assert covered(workload([(120, limit)], 2), 120, limit, [0, 0])


def test_chat_submits_selected_limit_and_reports_routing_and_length_stops():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to exercise the chat script")
    # Run the shipped form handler with a minimal DOM and a single final SSE chunk.
    before = r"""
const assert = require("node:assert/strict");
const fields = {}, requests = [];
function element() {
  return {children: [], dataset: {}, textContent: "", getContext: () => ({clearRect() {}}), focus() {}, setAttribute() {},
          appendChild(child) { this.children.push(child); }, append(...args) { this.children.push(...args); },
          addEventListener(name, callback) { this[name] = callback; }};
}
const document = {getElementById(id) { return fields[id] ??= element(); }, createElement: element};
const sessionStorage = {getItem() { return null; }};
const setInterval = () => null;
const placement = {active: true, phase: "qualified", last_decision: {worker: "cpu", reason: "latency_model"}};
async function fetch(path, options) {
  if (path === "/v1/models") return {json: () => ({data: [{id: "gguf/test"}]})};
  if (path === "/health") return {json: () => ({})};
  if (path === "/v1/ironmule/learning") return {ok: true, json: () => ({mode: "active", placement})};
  assert.equal(path, "/v1/chat/completions");
  requests.push(JSON.parse(options.body));
  const choice = {delta: {content: "reply"}, finish_reason: requests.length === 1 ? "stop" : "length"};
  const chunk = {choices: [choice], usage: {completion_tokens: 64}};
  let done = false;
  const value = Buffer.from("data: " + JSON.stringify(chunk) + "\n\ndata: [DONE]\n\n");
  return {ok: true, body: {getReader: () => ({read() {
    if (done) return {done};
    done = true;
    return {done: false, value};
  }})}};
}
"""
    script = CHAT_PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    after = r"""
setImmediate(async () => {
  assert.match(fields.learning.textContent, /Learned routing available.*Last server request.*cpu.*latency model/);
  for (const cap of ["1024", "64"]) {
    fields.limit.value = cap;
    fields.limit.change();
    assert.match(fields.limitHint.textContent, cap === "1024" ? /shortest queue/ : /chat length/);
    fields.input.value = "x".repeat(120);
    await fields.form.submit({preventDefault() {}});
    const stats = fields.log.children.at(-1);
    const stopped = stats.children.some(child => child.textContent?.includes("64-token limit"));
    assert.equal(stopped, cap === "64");
  }
  placement.active = false;
  placement.phase = "withdrawn_after_latency_drift";
  await refresh();
  assert.match(fields.learning.textContent, /Shortest queue.*latency drift/);
  console.log(JSON.stringify(requests));
});
"""
    result = subprocess.run([node, "-"], input=before + script + after, text=True, capture_output=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
    requests = [GenerationRequest.from_payload(body, exact=True) for body in json.loads(result.stdout)]
    assert [request.max_tokens for request in requests] == [1024, 64]
    assert all(request.stream for request in requests)
    short = requests[1]
    assert covered(workload([], 2), sum(len(text) for _, text in short.messages), short.max_tokens, [0, 0])
