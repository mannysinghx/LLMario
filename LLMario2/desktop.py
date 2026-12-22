"""Local, single-user chat. Pass a GGUF path the first time or to switch models."""
import argparse, json, os, socket, subprocess, sys, tempfile, time, tomllib
from urllib.error import HTTPError
from urllib.request import Request,build_opener,ProxyHandler
from pathlib import Path
import personal as pc
import tuning,dialog,devices,backend,direct,portable,calibration,governor,kv
from contextlib import contextmanager, ExitStack

local=build_opener(ProxyHandler({}))
def readiness_events(stack,output,plan):
    """Wake on native worker log writes. Health remains authoritative."""
    if sys.platform!="darwin" or plan.get("profile")!="adaptive" or plan.get("selection")!="guarded":
        return None
    import select
    try:
        queue=select.kqueue()
        stack.callback(queue.close)
        event=select.kevent(output.fileno(),filter=select.KQ_FILTER_VNODE,
                            flags=select.KQ_EV_ADD|select.KQ_EV_CLEAR,fflags=select.KQ_NOTE_WRITE)
        queue.control([event],0,0)
        return queue
    except (OSError,AttributeError,ValueError):
        return None


def stamp(path):
    st=path.stat()
    return [str(path),st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino]

def files(model):
    path=Path(model["path"])
    return [stamp(path if len(model["files"])==1 else path.parent/f["name"]) for f in model["files"]]

def register(work,path,store,verify,entry=None):
    # Reuse selections only when model and registry program signatures match.
    # First-open fast path parses metadata only. A verified selection keeps
    # using the registry if the file changes.
    full=verify
    if store.is_file():
        saved=json.loads(store.read_text())
        old=saved.get("header") or tomllib.loads(saved["registry"])["models"][0]
        if path is None:path=Path(old["path"])
        if saved.get("schema")==38 and not verify and str(path)==old["path"] and files(old)==saved["files"] and stamp(pc.GATEWAY)==saved["gateway"]:
            if "registry" in saved:(work/"registry.toml").write_text(saved["registry"])
            return old,True
        full=full or ("registry" in saved and str(path)==old["path"])
    if path is None:raise ValueError("Select a local chat model by passing its .gguf path")
    if not full:
        try:
            header=(entry.current(path) if entry else None) or portable.metadata(path)
            return header,False
        except (ValueError,OverflowError):
            pass  # Registry can handle split models or more complex geometry.
    model,_=pc.install(path,work)
    return model,False

def remember(work,model,store):
    data=dict(schema=38,files=files(model),gateway=stamp(pc.GATEWAY))
    if (work/"registry.toml").is_file():data["registry"]=(work/"registry.toml").read_text()
    else:data["header"]=model
    with tempfile.NamedTemporaryFile(mode="w",dir=store.parent,delete=False) as f:
        json.dump(data,f)
    os.replace(f.name,store)

class Cancelled(Exception):pass

class Endpoint(tuple):
    def __new__(cls,url,key,meter):
        item=super().__new__(cls,(url,key))
        item.meter=meter
        return item

ANSWER_RULES={"word":"[A-Za-z]{1,64}", "digits":"[0-9]{1,32}"}


def digit_choices(prompt,width=None):
    """Limit identifier extraction to complete ASCII digit runs in this turn."""
    import re
    choices={}
    for match in re.finditer(r"[0-9]+",prompt):
        value=match.group()
        if len(value)<=32 and (width is None or len(value)==width):
            choices[value]=None
            if len(choices)>64:
                raise ValueError("Narrow the record to 64 distinct numeric identifiers or fewer.")
    if not choices:
        raise ValueError("No matching digit sequences in this prompt.")
    return choices


def reply(endpoint,history,prompt,model_defaults=False,emit=None,cancel=None,guard=False,*,guard_limit=512,temperature=None,limit=None):
    url,key=endpoint
    turns=history+[dict(role="user",content=prompt)]
    body=dict(model="local",messages=turns,stream=True)
    if getattr(endpoint,"uncached",False):body["cache_prompt"]=False
    if limit is not None:body["max_tokens"]=limit
    if guard:body["max_tokens"]=guard_limit
    answer_format=getattr(endpoint,"answer_format",None)
    width=getattr(endpoint,"digits_width",None)
    if getattr(endpoint,"avoid_repetition",False):
        if answer_format or model_defaults or not getattr(endpoint,"bundled",False):
            raise ValueError("--avoid-repetition requires ordinary text on a bundled worker with default LLMario sampling.")
        body.update(dry_multiplier=0.8,dry_base=1.75,dry_allowed_length=3,dry_penalty_last_n=512)
    if width is not None and (answer_format not in ("digits","extract-digits") or type(width) is not int or not 1<=width<=32):
        raise ValueError("--digits-width requires --answer-format digits or extract-digits and a width from 1 through 32.")
    if answer_format:
        extracting=answer_format=="extract-digits"
        if extracting:
            choices=digit_choices(prompt,width)
            rule="("+" | ".join(json.dumps(value) for value in choices)+")"
        else:
            rule=ANSWER_RULES[answer_format] if width is None else f"[0-9]{{{width}}}"
        if not getattr(endpoint,"bundled",False) or model_defaults or getattr(endpoint,"thinking","auto")!="auto":
            raise ValueError("Constrained answers require a bundled worker and automatic thinking.")
        # Describe the requested shape before grammar masking starts. Keep the
        # original user turns in history and avoid constraining ordinary chat.
        form="one word using English letters" if answer_format=="word" else "only the digits of the number"
        request=f"Give the final answer as {form}. No explanation or introduction.\n{prompt}\nAnswer:"
        # Allow the chat template to place the assistant boundary for numeric
        # answers. A synthetic answer prefix can be read as part of the problem.
        if answer_format=="digits" or extracting:
            request=prompt
        body["messages"]=history+[dict(role="user",content=request)]
        # Some tokenizers combine a separator with the first answer token.
        # Allow a bounded prefix in the grammar, then validate the payload.
        body["grammar"]=r"root ::= [ \t\n]{0,2} " + rule
        body["max_tokens"]=min(80,body.get("max_tokens",80))
    if not model_defaults:
        body["temperature"]=0
        body.update(dialog.reasoning_options(getattr(endpoint,"controls",{}),getattr(endpoint,"thinking","auto")))
    if temperature is not None:body["temperature"]=temperature
    if (not model_defaults and getattr(endpoint,"thinking","auto") in ("on","default")
            and getattr(endpoint,"bundled",False) and endpoint.controls.get("toggle")):
        dialog.reserve_answer(endpoint,body,local)
        if limit:
            body["reasoning_budget_tokens"]=min(body["reasoning_budget_tokens"],limit//2)
    else:
        dialog.check_budget(endpoint,body,local)
    meter=getattr(endpoint,"meter",None)
    if meter and meter.path:body["stream_options"]={"include_usage":True}
    tuner=getattr(endpoint,"tuner",None)
    if tuner:
        # Moving between chats adds a cache save and restore to the wait.
        previous=getattr(endpoint,"previous",turns)
        tuner.switched=turns[:len(previous)]!=previous
        endpoint.previous=turns
    reasoning=False
    parser=dialog.FinalText(getattr(endpoint,"controls",{}).get("inline",False))
    req=Request(url+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json","Authorization":"Bearer "+key})
    answer=""
    done=False
    start=time.perf_counter()
    first=finish=None
    usage={}
    try:
        response = local.open(req, timeout=240)
    except HTTPError as error:
        if error.code == 400:
            dialog.worker_error(error)
        raise
    with response as stream:
        for line in stream:
            if cancel and cancel.is_set():raise Cancelled()
            if not line.startswith(b"data:"):continue
            if line[5:].strip()==b"[DONE]":
                done=True
                break
            event=json.loads(line[5:])
            if "error" in event:raise ValueError(event["error"])
            usage=event.get("usage") or usage
            for choice in event.get("choices",[]):
                finish=choice.get("finish_reason") or finish
                delta=choice.get("delta") or {}
                reasoning=reasoning or bool(delta.get("reasoning_content") or delta.get("reasoning"))
                text=parser.feed(dialog.visible(delta))
                reasoning=reasoning or parser.reasoning
                if not text:continue
                if first is None and text.strip():first=time.perf_counter()-start
                if not answer_format:
                    if emit:emit(text)
                    else:print(text,end="",flush=True)
                answer+=text
    tail=parser.finish()
    if tail:
        if not answer_format:
            if emit:emit(tail)
            else:print(tail,end="",flush=True)
        answer+=tail
    if guard and finish!="stop":raise ValueError("Worker returned an incomplete test response.")
    if limit and done and finish=="length" and not answer_format:
        if not answer.strip():raise ValueError("No visible answer before the token limit. Increase the reply limit or turn off Thinking.")
        if meter and hasattr(meter,"limited"):meter.limited=True
    else:
        dialog.complete(done,finish,answer,reasoning)
    if answer_format:
        import re
        payload=answer.lstrip(" \t\n")
        if (finish!="stop" or len(answer)-len(payload)>2
                or (payload not in choices if extracting else not re.fullmatch(rule,payload))):
            raise ValueError("The worker did not return a complete answer in the requested format.")
        answer=payload
        if emit:emit(answer)
        else:print(answer,end="")
    if not emit:print()
    if meter and usage:
        if hasattr(meter,"reasoned"):
            meter.reasoned=reasoning or bool((usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        meter.observe(usage.get("prompt_tokens"),(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      usage.get("completion_tokens",0),first,time.perf_counter()-start,finish)
    return turns+[dict(role="assistant",content=answer)]

def ordered_pairs(prompts,job):
    """At most two outstanding requests, with bounded input and ordered delivery."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    pending=iter(enumerate(prompts,1))
    cancel=Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            while True:
                futures=[]
                error=None
                try:
                    for _ in range(2):
                        index,prompt=next(pending)
                        if not isinstance(prompt,str) or not prompt.strip():
                            raise ValueError(f"Prompt {index} must be a non-empty string.")
                        futures.append((index,pool.submit(job,prompt,cancel)))
                except StopIteration:
                    if not futures:return
                except ValueError as exc:
                    # Deliver earlier successful prompts before reporting a
                    # malformed second line, as in the sequential reader.
                    error=exc
                for index,future in futures:
                    try:
                        answer=future.result()
                    except ValueError as exc:
                        raise ValueError(f"Prompt {index}: {exc}") from exc
                    yield index,answer
                if error is not None:raise error
        finally:
            cancel.set()


def independent(endpoint, prompts, model_defaults, output, *, guard=False):
    """One worker, one user, fresh chat per prompt. Write completed replies only."""
    if getattr(endpoint,"slots",1)==2:
        def job(prompt,cancel):
            result=reply(endpoint,[],prompt,model_defaults,emit=lambda _:None,cancel=cancel,guard=guard)
            return result[-1]["content"]
        for index,answer in ordered_pairs(prompts,job):
            print(json.dumps({"index":index,"answer":answer}),file=output,flush=True)
        return
    for index, prompt in enumerate(prompts, 1):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Prompt {index} must be a non-empty string.")
        try:
            answer = reply(endpoint, [], prompt, model_defaults, emit=lambda text: None, guard=guard)
        except ValueError as error:
            raise ValueError(f"Prompt {index}: {error}") from error
        print(json.dumps({"index":index, "answer":answer[-1]["content"]}), file=output, flush=True)


def input_prompts(stream):
    """A line is a JSON string. Read only when the worker is ready for a job."""
    for index, raw in enumerate(stream, 1):
        try:
            yield json.loads(raw)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"Expected a JSON string on line {index}.") from error


def chat(url,once,model_defaults):
    history=[]
    if once is not None:
        reply(url,history,once,model_defaults)
        return
    print("Enter a message. /new clears chat, /quit exits. Ctrl-C stops a reply.")
    while True:
        try:prompt=input("> ").strip()
        except (EOFError,KeyboardInterrupt):break
        if prompt=="/quit":break
        if prompt=="/new":
            history=[]
            continue
        if not prompt:continue
        try:history=reply(url,history,prompt,model_defaults)
        except KeyboardInterrupt:print("\nCancelled.")
        except HTTPError as e:print(e.read().decode(errors="replace"),"Try /new.")
        except (OSError,ValueError) as e:print(e)

class StartupFailure(RuntimeError):
    def __init__(self,message,path=None):
        super().__init__(message)
        self.path=path

@contextmanager
def session(args,state,probe=None):
    engine = getattr(args, "backend", "native")
    # Retry only before a session is handed to the caller. A failed generation
    # must never cause a second copy of a user's prompt to be submitted.
    with ExitStack() as stack:
        try:
            selected=stack.enter_context(_session(args,state,probe))
        except StartupFailure as failure:
            if engine!="native" or args.device!="auto" or probe or args.verify:
                raise
            spare=portable.cpu_worker()
            if spare is None:
                raise
            retry=argparse.Namespace(**vars(args))
            if failure.path is not None:
                retry.model=failure.path
            selected=stack.enter_context(_session(retry,state,None,spare))
            selected[2]["fallback"]=True
        worker=selected[0].worker
        selected[2]["engine"]=("llama.cpp Vulkan" if selected[2].get("backend")=="vulkan" else
                               pc.ENGINES[engine] if pc.bundled(worker) else "External worker")
        yield selected

@contextmanager
def _session(args,state,probe=None,spare=None):
    try:
        worker=spare or pc.engine_worker(getattr(args,"backend","native"))
    except OSError as error:
        raise StartupFailure(str(error)) from error
    external=not pc.bundled(worker)
    header_only=external or not pc.GATEWAY.is_file()
    try:
        opts=portable.capabilities(worker) if external else ""
    except (OSError,ValueError,subprocess.TimeoutExpired) as error:
        raise StartupFailure(str(error)) from error
    preference="cpu" if spare else args.device
    native=backend.detect(not external).target
    inventory=devices.for_launch(worker,opts if external else None,native,preference)
    retry_cpu=False
    cpu_worker=worker
    state.mkdir(exist_ok=True,parents=True,mode=0o700)
    store=state/("portable.json" if header_only else "selection.json")
    with tempfile.TemporaryDirectory(dir=state) as folder:
        work=Path(folder)
        path=args.model.resolve() if args.model else None
        if spare and path is None and not store.exists() and (state/"selection.json").is_file():
            saved=json.loads((state/"selection.json").read_text())
            path=Path((saved.get("header") or tomllib.loads(saved["registry"])["models"][0])["path"])
        if header_only:
            if path is None and store.exists():path=Path(json.loads(store.read_text())["path"])
            if path is None:raise ValueError("Choose a GGUF model")
            if args.verify:raise ValueError("Full registration requires the bundled registry tool.")
            model=portable.metadata(path)
            reuse=False
        else:
            model,reuse=register(work,path,store,args.verify,getattr(args,"entry",None))
        controls=model.get("controls")
        plain_chatml=getattr(args,"plain_chatml",False)
        if controls is None or plain_chatml:
            # Verified registries and custom loaders may lack optional hints.
            try:controls=portable._fields(Path(model["path"])).get("_controls",{})
            except (OSError,ValueError,OverflowError):controls={}
        thinking=getattr(args,"thinking","auto")
        if plain_chatml and (external or args.model_defaults or thinking!="auto" or not controls.get("chatml")):
            raise ValueError("--plain-chatml requires a bundled worker and a non-thinking ChatML template in Auto.")
        if thinking!="auto" and args.model_defaults:
            raise ValueError("Choose either model defaults or an explicit thinking preference.")
        if thinking=="on" and not (controls.get("toggle") or controls.get("effort")):
            raise ValueError("No supported thinking switch found. Use Auto to keep the model default.")
        mode=direct.select(args.mode,args.model_defaults,external,opts,model,args.context)
        for attempt in range(2):
            worker=cpu_worker
            with socket.socket() as s:
                s.bind(("127.0.0.1",0))
                port=s.getsockname()[1]
            url=f"http://127.0.0.1:{port}"
            instance=work/str(attempt)
            instance.mkdir()
            mapped = (not external and preference=="cpu" and getattr(args,"low_memory",False)
                      and mode=="auto" and not args.model_defaults and args.power in ("auto","eco"))
            budget_model = pc.mapped_cpu_model(model) if mapped else model
            cmd,key,plan=direct.prepare(instance,budget_model,port,args.context,mode=mode,worker=worker)
            if budget_model is not model:
                plan["weight_bytes"]=model["size_bytes"]
                cmd.extend(["--no-op-offload","--no-kv-offload"])
            if plain_chatml:
                cmd.extend(["--chat-template","chatml"])
                plan["plain_chatml"]=True
            meter=None
            compatible=not external or {"--poll","--poll-batch"}.issubset(opts.replace(","," ").split())
            enabled=mode=="auto" and not args.model_defaults
            options=opts if external else None
            if enabled and compatible:
                if args.power=="learn":
                    choice=devices.choose(inventory,"cpu" if retry_cpu else preference,plan["estimated_bytes"])
                    placement=(choice.id,choice.name) if isinstance(choice,devices.Device) else choice or native
                    calibration_worker=Path(inventory.vulkan_worker) if inventory.vulkan_worker and isinstance(choice,devices.Device) else worker
                    meter=calibration.Session(state,calibration_worker,model,plan["context"],direct.threads(),"auto",placement)
                    direct.apply_profile(cmd,plan,meter.profile,options)
                else:direct.personal_profile(cmd,plan,args.power,options)
            route=devices.apply(cmd,plan,inventory,"cpu" if retry_cpu else preference,native)
            gpu=plan.get("backend")=="vulkan"
            if gpu:
                worker=Path(cmd[0])
            direct.finalize_loading(cmd,plan,getattr(args,"low_memory",False))
            plan["fallback"]=retry_cpu or (not spare and devices.lost_accelerator(native,route,args.device,inventory))
            if args.power == "auto" and (enabled or retry_cpu):
                direct.desktop_limits(cmd, plan, model, recovery=bool(spare or retry_cpu))
            if budget_model is not model:
                plan["profile"]="cpu-mmap"
            if probe and not compatible:raise ValueError("Worker lacks required control flags.")
            receipt=None
            if enabled and compatible and args.power not in ("learn","fixed"):
                receipt=kv.configure(cmd,plan,model,state,options,args.kv,probe)
            paired=(getattr(args,"paired",False) and enabled and compatible and args.power=="auto"
                    and not (gpu or probe or spare or retry_cpu or attempt or getattr(args,"low_memory",False))
                    and direct.paired_prompts(cmd,plan,model,inventory))
            if not paired and enabled and compatible and args.power=="auto" and not probe and not retry_cpu and not spare:
                if not external and getattr(args,"foreground",False):
                    direct.foreground(cmd,plan)
                if not external:
                    direct.document_window(cmd,plan,model)
                independent_jobs = getattr(args, "batch", False) or len(getattr(args, "ask", None) or []) > 1
                if not (independent_jobs and not external and direct.independent_prompts(cmd,plan,model)):
                    meter=tuning.configure(cmd,plan,state,model,options)
            if (not paired and enabled and compatible and args.power=="auto" and not probe and not retry_cpu and not spare):
                if external:
                    flags=set(opts.replace(","," ").split())
                    plan["worker_threads"]={"--threads","--threads-batch"}.issubset(flags)
                elif plan.get("backend")=="metal":
                    plan["packed_capable"]=True
                    plan["row_capable"]=True
                    if worker == pc.WORKER:
                        plan["pair_load_capable"]=(worker==pc.BIN/"runtime" and not getattr(args,"batch",False)
                                                   and "--spec-type" not in cmd)
                        plan["lanes_capable"]=plan["pair_load_capable"]
                        plan["growing_capable"]=plan["pair_load_capable"]
                        plan["q6_capable"]=plan["pair_load_capable"]
                        plan["vector_capable"]=True
                        if plan.get("short_tail") and not getattr(args,"batch",False):
                            plan["joined_prefill"]=True
                import decode_policy
                trial=getattr(args,"decode_trial",None)
                decode_policy.configure(cmd,plan,model,worker,state,trial)
                # Timed trials compare plain decoding. One-shot and batch jobs
                # never revisit a chat.
                if not external and trial is None and not independent_jobs and not getattr(args,"ask",None):
                    direct.interactive(cmd,plan,model,worker)
                    if meter and plan.get("gated_draft"):meter.drafted=True
            if budget_model is not model:
                # Match the eight-token working set charged by the GGUF reader.
                cmd[cmd.index("--ubatch-size")+1]="8"
            if getattr(args,"cpu_threads",None):
                if route!="cpu":raise ValueError("Use --device cpu with --cpu-threads.")
                for flag in ("--threads","--threads-batch"):
                    cmd[cmd.index(flag)+1]=str(args.cpu_threads)
            plan["decode_threads"]=int(cmd[cmd.index("--threads")+1])
            plan["prompt_threads"]=int(cmd[cmd.index("--threads-batch")+1])
            plan["prompt_batch"]=int(cmd[cmd.index("--ubatch-size")+1])
            plan["advised_bytes"]=direct.advise_startup(model,plan)
            log=instance/"startup.log"
            with log.open("w") as output, ExitStack() as signals:
                events=readiness_events(signals,output,plan)
                spawn_start=time.monotonic()
                try:
                    child=subprocess.Popen(cmd,env=backend.environment(pc.gguf_env(instance),plan),stdout=output,stderr=output,start_new_session=os.name=="posix",creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                except OSError as error:
                    if gpu and not attempt:
                        retry_cpu=True
                        continue
                    raise StartupFailure(str(error),Path(model["path"])) from error
                watch=None
                try:
                    if enabled and args.power in ("auto","eco"):watch=governor.Governor(child,
                        sensor=governor.metal_sensor(child.pid,plan),
                        power=governor.power_monitor(plan) if args.power=="auto" else None).start()
                    started=time.monotonic()
                    deadline=started+240
                    while time.monotonic()<deadline and child.poll() is None:
                        try:
                            local.open(url+"/health",timeout=1).close()
                            break
                        except OSError:
                            if events is not None:
                                try:
                                    events.control(None,1,.05)
                                    continue
                                except (OSError,ValueError):
                                    events=None
                            # A short readiness window for quick desktop loads.
                            elapsed=time.monotonic()-started
                            time.sleep(.008 if .1<elapsed<1.5 and plan.get("profile")=="adaptive" else .02)
                    else:
                        if gpu and not attempt:
                            retry_cpu=True
                            continue
                        if native=="cpu-x64" and child.returncode in (0xC000001D, -1073741795):
                            raise StartupFailure("Unsupported CPU instruction. This Windows build requires AVX2.", Path(model["path"]))
                        if probe:raise RuntimeError("Cache test worker failed to start. Keeping the default cache.")
                        if receipt and plan.get("kv")=="q8_0":receipt.unlink(missing_ok=True)
                        if paired:
                            # Retry the original placement with one slot before CPU recovery.
                            continue
                        if not attempt and preference=="auto" and route!="cpu" and (inventory.selector or inventory.layers):
                            retry_cpu=True
                            mode="conservative"
                            continue
                        if not attempt and mode!="conservative":
                            mode="conservative"
                            continue
                        raise StartupFailure(log.read_text(errors="replace")[-600:]+"\nModel startup failed. Try a smaller context or model.",Path(model["path"]))
                    if gpu:
                        plan["gpu_layers"]=devices.offloaded_layers(log.read_text(errors="replace"))
                        if not plan["gpu_layers"]:
                            if attempt:raise StartupFailure("No model layers could be offloaded.",Path(model["path"]))
                            retry_cpu=True
                            continue
                    plan["open_seconds"]=time.monotonic()-spawn_start
                    if (isinstance(meter,tuning.Prefill) and plan.get("execution")=="metal-staged"
                            and 0<plan["open_seconds"]<600):
                        meter.samples["open"]=[plan["open_seconds"]]
                    if header_only:
                        store.write_text(json.dumps(dict(path=str(path))))
                    elif not reuse:remember(work,model,store)
                    try:
                        endpoint=Endpoint(url,key,meter)
                        plan["controls"]=controls
                        endpoint.controls=controls
                        endpoint.avoid_repetition=getattr(args,"avoid_repetition",False)
                        endpoint.digits_width=getattr(args,"digits_width",None)
                        endpoint.answer_format=getattr(args,"answer_format",None)
                        endpoint.thinking=thinking
                        endpoint.bundled=not external
                        endpoint.tuner=meter if plan.get("cache_mib") else None
                        endpoint.worker=worker
                        signals.close()
                        endpoint.pid=child.pid
                        endpoint.slots=2 if paired else 1
                        endpoint.context=plan["context"]
                        endpoint.can_count=not external and not plan.get("inline_budget")
                        yield endpoint,model,plan,mode,reuse
                    finally:
                        if meter and not (watch and watch.changes):meter.save()
                    return
                finally:
                    if watch:
                        watch.close()
                        plan["schedule_events"] = [
                            dict(after_s=round(at-spawn_start,3), cause=cause)
                            for at,cause in watch.changes]
                        plan["cpu_busy_gpu_bound"] = getattr(watch.sensor,"light",0)
                    if child.poll() is None:child.terminate()
                    try:child.wait(15)
                    except subprocess.TimeoutExpired:child.kill();child.wait()

def run(args,state):
    if getattr(args,"digits_width",None) is not None and getattr(args,"answer_format",None) not in ("digits","extract-digits"):
        raise ValueError("Use --digits-width with --answer-format digits or extract-digits.")
    if getattr(args,"answer_format",None) and not (args.ask or args.batch):
        raise ValueError("Use --answer-format with --ask or --batch.")
    if getattr(args,"paired",False) and not (args.batch or len(args.ask or [])>=2):
        raise ValueError("--paired requires repeated --ask prompts or --batch input.")
    if hasattr(args,"hf_download"):
        import hub_models
        if hub_models.cli(args,state):return
    if getattr(args,"tune_generation",False):
        import decode_policy
        print(json.dumps(decode_policy.qualify(args,state),indent=2))
        return
    if getattr(args,"compare",None):
        if args.model or args.model_defaults:
            raise ValueError("Use only the paths after --compare and leave sampling at the default.")
        import suitability
        print(json.dumps(suitability.compare(args,state),indent=2))
        return
    if args.discover:
        import library
        info,entries=library.scan(args.discover,args.context,args.power)
        print(json.dumps(dict(device=info,models=[dict(x.summary(),path=str(x.path)) for x in entries]),indent=2))
        return
    if getattr(args,"validate_device",False):
        import readiness
        print(json.dumps(readiness.validate_device(args,state),indent=2))
        return
    if args.self_test:
        import readiness
        print(json.dumps(readiness.exercise(args,state),indent=2))
        return
    if args.doctor:
        import readiness
        print(json.dumps(readiness.inspect(state,args.model,args.context,args.power,args.device,args.low_memory,args.foreground,args.backend,
                                           chat=args.mode in (None,"auto") and not args.model_defaults),indent=2))
        return
    if args.check_kv:
        print(json.dumps(kv.qualify(args,state)))
        return
    with session(args,state) as (endpoint,model,plan,mode,reuse):
        print(f'{plan.get("engine","llama.cpp")} · {plan["route"]} · {"CPU fallback" if plan["fallback"] else "selected"} · {model["architecture"]} · {plan["context"]} tokens · {plan.get("profile",mode)} · KV {plan.get("kv","default")}{tuning.status(plan)} · '+("saved selection" if reuse else "registered"),file=sys.stderr)
        if plan["reduced"]:print("Context reduced for available memory or model limit.",file=sys.stderr)
        if getattr(args,"paired",False):
            print("Two independent slots" if endpoint.slots==2 else "Using one slot under current settings or memory limits.",file=sys.stderr)
        if args.batch:
            independent(endpoint, input_prompts(sys.stdin.buffer), args.model_defaults, sys.stdout)
        elif args.ask and len(args.ask) > 1:
            independent(endpoint, args.ask, args.model_defaults, sys.stdout)
        else:
            chat(endpoint,args.ask[0] if args.ask else None,args.model_defaults)

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-threads",type=int,choices=range(1,257),metavar="N",help="Set CPU prompt and generation threads together.")
    p.add_argument("--backend", choices=tuple(pc.ENGINES), default="native")
    p.add_argument("model",type=Path,nargs="?")
    p.add_argument("--plain-chatml",action="store_true",help="render only supplied roles on non-thinking ChatML models, omitting implicit template instructions")
    p.add_argument("--avoid-repetition",action="store_true",help="penalize repeated sequences in unconstrained writing on a bundled worker")
    p.add_argument("--digits-width",type=int,choices=range(1,33),metavar="N",help="require exactly N digits (1 to 32) with --answer-format digits or extract-digits")
    p.add_argument("--answer-format",choices=(*ANSWER_RULES,"extract-digits"),help="require one word, unsigned digits, or an exact digit sequence copied from this prompt")
    p.add_argument("--paired",action="store_true",help="try two independent writing jobs together with repeated --ask or --batch")
    p.add_argument("--foreground",action="store_true",help="Allow four decode threads on an eligible four-core bundled ARM CPU outside Eco mode")
    checks=p.add_mutually_exclusive_group()
    import hub_models
    hub_models.arguments(p,checks)
    checks.add_argument("--tune-generation",action="store_true",help="Test two local generation settings in four launches with synthetic prompts")
    checks.add_argument("--compare",type=Path,nargs="+",metavar="GGUF",help="open each named model in turn and test six exact answers locally")
    p.add_argument("--goal",choices=("all","numbers","records"),default="all",help="required checks for --compare")
    checks.add_argument("--discover",type=Path,metavar="FOLDER",help="inspect local GGUF headers and estimate memory without opening a model")
    checks.add_argument("--validate-device",action="store_true",help="check placement, startup and four replies over two independent launches")
    checks.add_argument("--self-test",action="store_true",help="check two streamed replies with a temporary selection")
    checks.add_argument("--doctor",action="store_true",help="check the installation and optional single-file GGUF without starting a server")
    p.add_argument("--low-memory",action="store_true",help="skip bundled CPU weight repacking, which can slow replies and change output")
    p.add_argument("--device",default="auto",help="auto, cpu, or a device ID from --doctor")
    p.add_argument("--verify",action="store_true",help="repeat registration on bundled platforms")
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--power",choices=["auto","eco","fixed","learn"],default="auto",help="live scheduling, economy, fixed baseline or four-session learning")
    checks.add_argument("--check-kv",action="store_true",help="compare two cache formats using twelve local requests and exit")
    p.add_argument("--kv",choices=["auto","default"],default="auto",help="use qualified compression when useful, or keep worker default")
    checks.add_argument("--ask",action="append",help="stream one reply, or repeat for independent JSON Lines replies on one worker")
    checks.add_argument("--batch",action="store_true",help="read one JSON string per line from stdin, with fresh history and one JSON result per prompt")
    p.add_argument("--mode",choices=("auto","draft","conservative"),default=None)
    p.add_argument("--thinking",choices=("auto","on","default"),default="auto",
                   help="Auto requests direct replies when supported. On requests thinking. Default keeps the template choice. Bundled toggle models use a reasoning limit in On and Default.")
    p.add_argument("--model-defaults",action="store_true",help="leave sampling and reasoning settings to the engine")
    return p
def main(state,argv=None):
    p=arguments()
    try:run(p.parse_args(argv),state)
    except KeyboardInterrupt:raise SystemExit(130)
    except subprocess.CalledProcessError as e:p.error(e.stderr.decode(errors="replace"))
    except (ValueError,MemoryError,RuntimeError,OSError) as e:p.error(str(e))

if __name__=="__main__":main(pc.ROOT/"home/desktop")
