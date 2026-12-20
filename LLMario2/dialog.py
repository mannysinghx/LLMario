"""Worker-native prompt sizing and final-answer stream validation."""
import json
from urllib.request import Request
from urllib.error import HTTPError

class PromptTooLong(ValueError):
    """The worker has not started generation. The user may edit this turn."""

def check_budget(endpoint, body, opener, *, reasoning=False):
    context=getattr(endpoint,"context",0)
    if not context or not (reasoning or getattr(endpoint,"can_count",False)):
        return None
    turns=body["messages"]
    # Skip local token counting for short turns. This cheap trigger is
    # advisory. The worker remains authoritative about context overflow.
    size=sum(len(t["content"].encode("utf-8"))+32 for t in turns)
    if not reasoning and size+256<context:
        return None
    url,key=endpoint
    def post(route,value):
        req=Request(url+route,json.dumps(value).encode(),{"Content-Type":"application/json","Authorization":"Bearer "+key})
        with opener.open(req,timeout=30) as response:
            return json.load(response)
    template={k:body[k] for k in ("messages","chat_template_kwargs","reasoning_effort") if k in body}
    # Native chat counting uses the worker template, special tokens and tokenizer
    # together. Only a scalar crosses the process boundary on the return path.
    count=None
    if getattr(endpoint,"native_count",True):
        try:
            response=post("/v1/chat/completions/input_tokens",template)
            if isinstance(response,dict):count=response.get("input_tokens")
        except HTTPError as exc:
            if exc.code not in (404,405,501):raise
        if type(count) is not int or count<=0:
            endpoint.native_count=False
            count=None
    if count is None:
        count=legacy_count(endpoint,post,template)
        if count is None:return None
    reserve=min(128,body.get("max_tokens",128))
    if count+reserve>context:
        raise PromptTooLong(f"Prompt uses about {count:,} of {context:,} tokens. Leave at least {reserve} for the reply. Shorten the document, start a new chat or reopen with a larger context.")
    return count

def worker_error(error):
    """Translate only the native worker's structured budget refusal."""
    try:
        with error:
            data = json.loads(error.read(65536))
        marker, count, context, reserve = data["error"]["message"].split()
        count, context, reserve = int(count), int(context), int(reserve)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise error from None
    if marker != "LLMARIO_BUDGET" or not (0 < reserve <= 128 and count + reserve > context > 0):
        raise error
    raise PromptTooLong(f"Prompt uses about {count:,} of {context:,} tokens. Leave at least {reserve} for the reply. Shorten the document, start a new chat or reopen with a larger context.") from None


def legacy_count(endpoint,post,template):
    try:
        prompt=post("/apply-template",template)["prompt"]
        tokens=post("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
    except HTTPError as exc:
        if exc.code not in (404,405,501):raise
        endpoint.can_count=False
        return None
    return len(tokens)

def visible(delta):
    # Reasoning fields never become an answer or a future user-visible turn.
    value=delta.get("content")
    if isinstance(value,str):return value
    if isinstance(value,list):
        return "".join(x["text"] for x in value if isinstance(x,dict)
                       and x.get("type") in ("text","output_text") and isinstance(x.get("text"),str))
    return ""

def complete(done,finish,answer,reasoning):
    if not done:raise ValueError("Stream interrupted. This turn was not saved.")
    if finish=="length":
        raise ValueError("Token limit reached before completion. This turn was not saved. Shorten the prompt or increase the context.")
    if finish not in (None,"stop"):
        raise ValueError("The model did not finish a text reply. This turn was not saved.")
    if not answer.strip():
        if reasoning:raise ValueError("The model ended before a final answer. Try a larger context or a shorter question.")
        raise ValueError("No complete visible answer. Try a new chat or a larger context.")


def reasoning_options(controls,preference):
    if preference=="default":return {}
    if controls.get("toggle"):
        return {"chat_template_kwargs":{"enable_thinking":preference=="on"}}
    if controls.get("effort"):
        return {"reasoning_effort":"medium" if preference=="on" else "low"}
    return {}


class FinalText:
    """Filter an optional leading thought block, even across SSE boundaries."""
    start="<think>"
    end="</think>"

    def __init__(self,inline):
        self.state="prefix" if inline else "answer"
        self.pending=""
        self.reasoning=False

    def feed(self,text):
        if self.state=="answer":return text
        self.pending+=text
        if self.state=="prefix":
            probe=self.pending.lstrip()
            if not probe:
                self.pending=self.pending[-256:]
                return ""
            if self.start.startswith(probe) and probe!=self.start:return ""
            if not probe.startswith(self.start):
                self.state="answer"
                return self.finish()
            self.pending=probe[len(self.start):]
            self.state="hidden"
            self.reasoning=True
        _,closed,rest=self.pending.partition(self.end)
        if not closed:
            self.pending=self.pending[-(len(self.end)-1):]
            return ""
        self.state="answer"
        self.pending=""
        return rest

    def finish(self):
        text,self.pending=self.pending,""
        return "" if self.state=="hidden" else text

def reserve_answer(endpoint, body, opener):
    """Leave space for final text even when the template decides to think."""
    count = check_budget(endpoint, body, opener, reasoning=True)
    context = endpoint.context
    budget = min(1024, context // 16)
    if count is not None:
        budget = min(budget, context - count - 128)
    body["reasoning_budget_tokens"] = max(0, budget)
