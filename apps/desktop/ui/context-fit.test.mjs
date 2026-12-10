// Run: node --test apps/desktop/ui/context-fit.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { contextFor, estimateTokens, fitRequest, overflowMessage, trimNote } from "./context-fit.js";

const user = (n, ch = "u") => ({ role: "user", content: ch.repeat(n) });
const bot = (n, ch = "a") => ({ role: "assistant", content: ch.repeat(n) });
// A chat of `turns` question/answer pairs of `size` bytes each, then one short new question.
const chat = (turns, size) => [...Array.from({ length: turns }, () => [user(size), bot(size)]).flat(), user(12, "q")];

test("the estimate is the gateway's: content bytes / 4, rounded down", () => {
  assert.equal(estimateTokens([{ content: "abcd" }, { content: "abc" }]), 1);
  assert.equal(estimateTokens([{ content: "é".repeat(8) }]), 4); // 2 bytes each
  assert.equal(estimateTokens([{ content: null }, {}]), 0);
});

test("the context is the profile's, capped at what the model supports", () => {
  assert.equal(contextFor({ ctx_per_slot: 4096 }, { contextMax: 262144 }), 4096);
  assert.equal(contextFor({ ctx_per_slot: 8192 }, { contextMax: 2048 }), 2048);
  assert.equal(contextFor({ ctx_per_slot: 8192 }, { contextMax: null }), 8192);
  assert.equal(contextFor({ ctx_per_slot: 8192 }, undefined), 8192);
  assert.equal(contextFor(undefined, { contextMax: 2048 }), null);
});

test("a chat that fits is sent whole, system prompt first", () => {
  const messages = chat(3, 400);
  const r = fitRequest({ system: "be brief", messages, ctx: 8192, maxTokens: 2048 });
  assert.equal(r.dropped, 0);
  assert.equal(r.maxTokens, 2048);
  assert.deepEqual(r.messages, [{ role: "system", content: "be brief" }, ...messages]);
  assert.deepEqual(fitRequest({ messages, ctx: 8192 }).messages, messages);
});

test("the chat from the report: 5,325 tokens against a 4,096 context is trimmed, not refused", () => {
  // 33 messages, about 21 KB, with the Throughput profile and a 2,048-token reply length.
  const messages = chat(16, 660);
  assert.ok(estimateTokens(messages) > 4096);
  const r = fitRequest({ system: "s".repeat(201), messages, ctx: 4096, maxTokens: 2048 });
  assert.ok(r.dropped > 0);
  const sent = estimateTokens(r.messages);
  assert.ok(sent < 4096 - 2048, `prompt ${sent} leaves room for the reply`);
  assert.equal(r.maxTokens, 2048);
  assert.equal(r.messages[0].role, "system");
  assert.equal(r.messages[1].role, "user");
  assert.deepEqual(r.messages.at(-1), messages.at(-1));
  // The newest messages are the ones kept, in order.
  assert.deepEqual(r.messages.slice(1), messages.slice(r.dropped));
});

test("what is sent never opens with an answer whose question was left out", () => {
  const messages = [user(4000), bot(1500), user(40), bot(1500), user(12, "q")];
  const r = fitRequest({ messages, ctx: 1024, maxTokens: 256 });
  assert.equal(r.messages[0].role, "user");
  assert.deepEqual(r.messages, messages.slice(2));
  assert.equal(r.dropped, 2);
});

test("failed turns leave questions in a row; trimming still ends on the new one", () => {
  const messages = [user(9000), bot(9000), user(20), user(20), user(12, "q")];
  const r = fitRequest({ messages, ctx: 4096, maxTokens: 2048 });
  assert.deepEqual(r.messages, messages.slice(2));
});

test("an over-long question that never got an answer does not cut off what came before it", () => {
  // The reply to the pasted message failed, so the next question follows it directly.
  const messages = [user(300), bot(300), user(40000, "p"), user(12, "q")];
  const r = fitRequest({ messages, ctx: 4096, maxTokens: 2048 });
  assert.deepEqual(r.messages, [messages[0], messages[1], messages[3]]);
  assert.equal(r.dropped, 1);
  // An answered turn that does not fit still ends the history there.
  const answered = [user(300), bot(300), user(40000, "p"), bot(300), user(12, "q")];
  assert.deepEqual(fitRequest({ messages: answered, ctx: 4096, maxTokens: 2048 }).messages, answered.slice(4));
});

test("the last message and the system prompt are always sent, even when too long", () => {
  const messages = [user(100), bot(100), user(40000, "q")];
  const r = fitRequest({ system: "sys", messages, ctx: 4096, maxTokens: 2048 });
  assert.deepEqual(r.messages, [{ role: "system", content: "sys" }, messages[2]]);
  assert.equal(r.dropped, 2);
  assert.equal(r.maxTokens, 2048); // nothing fits: the gateway refuses and the app explains
});

test("a reply length above the context is cut to the room that is left", () => {
  const r = fitRequest({ messages: [user(4000)], ctx: 4096, maxTokens: 32768 });
  assert.equal(r.dropped, 0);
  assert.equal(r.maxTokens, 4096 - 1000);
  // Room for the reply is the reply length, but never more than half the context.
  const long = fitRequest({ messages: chat(40, 800), ctx: 4096, maxTokens: 32768 });
  assert.ok(estimateTokens(long.messages) < 2048);
  assert.ok(long.maxTokens >= 2048 && long.maxTokens <= 4096);
  assert.equal(estimateTokens(long.messages) + long.maxTokens, 4096);
});

test("no reply length set: room is still kept, and none is sent", () => {
  const r = fitRequest({ messages: chat(40, 800), ctx: 8192 });
  assert.equal(r.maxTokens, null);
  assert.ok(estimateTokens(r.messages) < 8192 - 1024);
  assert.ok(r.dropped > 0);
});

test("an unknown context changes nothing", () => {
  const messages = chat(40, 800);
  for (const ctx of [null, undefined, 0, NaN]) {
    const r = fitRequest({ system: "s", messages, ctx, maxTokens: 2048 });
    assert.equal(r.dropped, 0);
    assert.equal(r.messages.length, messages.length + 1);
    assert.equal(r.maxTokens, 2048);
  }
});

test("multi-byte text is measured in bytes, as the gateway does", () => {
  const messages = [user(3000, "語"), bot(3000, "語"), user(10, "語")];
  const r = fitRequest({ messages, ctx: 4096, maxTokens: 1024 });
  assert.ok(estimateTokens(messages) > 4096);
  assert.equal(r.dropped, 2);
});

test("the note and the error are plain sentences that name Settings", () => {
  assert.equal(trimNote(0, 4096), null);
  assert.equal(trimNote(undefined, undefined), null);
  assert.equal(trimNote(1, 4096).text, "1 earlier message left out to fit");
  const n = trimNote(12, 4096);
  assert.equal(n.text, "12 earlier messages left out to fit");
  assert.match(n.title, /\(4,096 tokens\)/);
  assert.match(n.title, /Context length in Settings/);
  assert.match(overflowMessage(4096), /\(4,096 tokens\)/);
  assert.match(overflowMessage(4096), /Context length in Settings/);
  assert.doesNotMatch(overflowMessage(4096), /--context/);
  assert.doesNotMatch(overflowMessage(null), /tokens/);
});
