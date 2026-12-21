"""Local exact-answer probes. No model names, network calls or saved ratings."""
from pathlib import Path
import copy
import tempfile
import time

TASKS = [
    ("arithmetic", "What is 17 plus 26? Reply with digits only.", "43"),
    ("followup", "Subtract 9 from your last answer. Reply with digits only.", "34"),
    ("unicode", "Paris = 17, 東京 = 21, Bogotá = 43. What number belongs to 東京? Digits only.", "21"),
    ("extract", "Invoice AC-701 is paid. Invoice AC-907 is pending. Return only the ID of the unpaid invoice.", "AC-907"),
    ("ordering", "Sort these integers from smallest to largest. Use commas without spaces. 13,4,21,2", "2,4,13,21"),
    ("negation", "The folder contains only a photo and a song. Does it contain a spreadsheet? Answer Yes or No only.", "No"),
]

GROUPS = {"numbers": ("arithmetic", "followup", "ordering"),
          "records": ("unicode", "extract"), "instructions": ("negation",)}

def probe(endpoint, cancel=None, progress=None):
    import desktop
    history = []
    passed = {}
    start = time.perf_counter()
    # These short probes must not enter passive session tuning.
    test = desktop.Endpoint(*endpoint, None)
    test.controls = getattr(endpoint,"controls",{})
    test.context = endpoint.context
    test.can_count = endpoint.can_count
    for index, (name, prompt, expected) in enumerate(TASKS, 1):
        if cancel and cancel.is_set():
            raise desktop.Cancelled()
        if progress:
            progress(index)
        if name != "followup":
            history = []
        history = desktop.reply(test, history, prompt, emit=lambda _: None,
                                guard=True, cancel=cancel)
        passed[name] = history[-1]["content"].strip() == expected
    groups = {name: sum(passed[k] for k in keys) for name, keys in GROUPS.items()}
    return dict(exact=sum(passed.values()), passed=passed, groups=groups,
                seconds=round(time.perf_counter()-start, 4))

def guidance(result):
    passed = [name for name in ("numbers","records")
              if result["groups"][name] == len(GROUPS[name])]
    if passed:
        note = "Passed all checks for " + " and ".join(passed) + "."
    else:
        note = "Try another model for calculations or record lookups."
    return f'{result["exact"]}/{len(TASKS)} exact answers. {note} Verify important answers.'

def recommend(rows, goal):
    keys = GROUPS.get(goal)
    def eligible(row):
        if row.get("status") != "tested" or row["reduced"]:
            return False
        if keys:
            return all(row["passed"][k] for k in keys)
        return row["exact"] == len(TASKS)
    candidates = [r for r in rows if eligible(r)]
    if not candidates:
        return None
    return min(candidates, key=lambda r: (-r["exact"], r["estimated_mib"], r["index"]))["index"]

def compare(args, state):
    """Load only explicitly requested models, serially, with disposable state."""
    import desktop
    state.mkdir(mode=0o700, exist_ok=True, parents=True)
    rows = []
    for index, path in enumerate(args.compare, 1):
        row = dict(index=index, file=path.name)
        rows.append(row)
        choice = copy.copy(args)
        choice.model = path
        try:
            with tempfile.TemporaryDirectory(dir=state) as tmp:
                start = time.perf_counter()
                with desktop.session(choice, Path(tmp)) as (ep, _, plan, _, _):
                    row.update(startup_s=round(time.perf_counter()-start,4),
                               route=plan["route"], context=plan["context"],
                               reduced=plan["reduced"], fallback=plan["fallback"],
                               estimated_mib=plan["estimated_bytes"]//(1<<20))
                    row.update(probe(ep))
                    row.update(status="tested", advice=guidance(row))
        except MemoryError:
            row.update(status="memory guard")
        except (OSError, ValueError, RuntimeError) as error:
            row.update(status="unavailable", reason=str(error)[:180])
    return dict(goal=args.goal, recommended_index=recommend(rows,args.goal),
                requested_context=args.context, models=rows)
