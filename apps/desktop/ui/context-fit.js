// Keep one chat request inside the context the engine gives each request.
//
// The gateway estimates a prompt as its UTF-8 bytes / 4 and refuses one that reaches the
// per-request context (`check_limits` in crates/api/src/validate.rs). The window sends the
// conversation so far with every message, so without this a chat that outgrew the context was
// refused on every later message, however short. `fitRequest` leaves the oldest messages out of
// what is sent instead (the saved chat is not changed) and keeps room for the reply.

const enc = new TextEncoder();
const bytes = (s) => enc.encode(String(s ?? "")).length;

// Room kept for the reply when no reply length is set (the gateway's own default is 512-1024).
const DEFAULT_REPLY_TOKENS = 1024;

/** The gateway's estimate for a list of `{ content }` messages: content bytes / 4, rounded down. */
export function estimateTokens(messages) {
  return Math.floor(messages.reduce((n, m) => n + bytes(m.content), 0) / 4);
}

/**
 * Context tokens one request may use: the profile's per-request context, capped at what the model
 * supports (`planner::effective_profile` does the same for the engine). `null` when unknown.
 */
export function contextFor(profile, model) {
  const ctx = Number(profile?.ctx_per_slot);
  if (!(ctx > 0)) return null;
  const max = Number(model?.contextMax);
  return max > 0 ? Math.min(ctx, max) : ctx;
}

/**
 * Fit a conversation into `ctx` tokens.
 *
 * `messages` are `{ role, content }` in order and end with the message being sent; `system` is
 * the optional system prompt. Returns `{ messages, dropped, maxTokens }`: the messages to send
 * (system prompt first), how many of the oldest were left out, and the reply length to ask for.
 *
 * The system prompt and the last message are always sent. Older messages are added newest first
 * while the estimate stays under `ctx` minus the room kept for the reply, which is the reply
 * length the person set, but never more than half the context. What is sent then starts at a
 * user message, so the model never sees an answer without its question. A question that never got
 * an answer (its reply failed) and is too long to fit is skipped, so that one over-long message
 * does not cut off everything before it for the rest of the chat. If the last message alone is too
 * long it is sent anyway and the gateway refuses it.
 */
export function fitRequest({ system = "", messages, ctx, maxTokens = null }) {
  const head = system ? [{ role: "system", content: system }] : [];
  if (!(ctx > 0) || !messages.length) return { messages: [...head, ...messages], dropped: 0, maxTokens };

  const reserve = Math.min(maxTokens > 0 ? maxTokens : DEFAULT_REPLY_TOKENS, Math.floor(ctx / 2));
  const budget = (ctx - reserve) * 4; // in bytes
  const last = messages.length - 1;
  const kept = [messages[last]];
  let used = bytes(system) + bytes(messages[last].content);
  for (let i = last - 1; i >= 0; i--) {
    const size = bytes(messages[i].content);
    if (used + size < budget) {
      kept.unshift(messages[i]);
      used += size;
    } else if (!(messages[i].role === "user" && messages[i + 1].role === "user")) {
      break; // an answered turn does not fit: nothing older is sent either
    }
  }
  while (kept.length > 1 && kept[0].role !== "user") used -= bytes(kept.shift().content);

  // The gateway refuses a reply length above the context; ask for no more than what is left.
  let reply = maxTokens;
  if (maxTokens > 0) {
    const room = ctx - Math.floor(used / 4);
    reply = room > 0 ? Math.min(maxTokens, room) : Math.min(maxTokens, ctx);
  }
  return { messages: [...head, ...kept], dropped: messages.length - kept.length, maxTokens: reply };
}

const tokens = (ctx) => (ctx > 0 ? ` (${Number(ctx).toLocaleString("en-US")} tokens)` : "");

/** Shown under a reply that was written without the oldest messages: `{ text, title }`. */
export function trimNote(dropped, ctx) {
  const n = Number(dropped);
  if (!(n > 0)) return null;
  return {
    text: `${n.toLocaleString("en-US")} earlier message${n === 1 ? "" : "s"} left out to fit`,
    title:
      `This chat is longer than the model's context${tokens(ctx)}, so the oldest messages were not sent ` +
      `with this one. They are still saved here. To include more, raise Context length in Settings.`,
  };
}

/** What to say when the gateway or the engine refuses a request as too long for the context. */
export function overflowMessage(ctx) {
  return (
    `This message does not fit in the model's context${tokens(ctx)}, even with older messages left out. ` +
    `Shorten it, or raise Context length in Settings.`
  );
}
