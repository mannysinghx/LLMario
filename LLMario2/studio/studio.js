"use strict";
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};
const btn = (text, action, cls = "btn") => {
  const node = el("button", cls, text);
  node.type = "button";
  node.onclick = action;
  return node;
};
const bytes = n => n >= 1e12 ? (n/1e12).toFixed(2)+" TB" : n >= 1e9 ? (n/1e9).toFixed(1)+" GB" : Math.round(n/1e6)+" MB";
const ram = n => (n/2**30).toFixed(1)+" GiB";
const dialog = $("#download");
const requests = new Map(), local = new Map(), chats = new Map();
const options = {backend:"native", context:8192, power:"auto", device:"auto", thinking:"auto"};
const labels = {chat:"Chat",reasoning:"Reasoning",coding:"Coding",agents:"Agents",multilingual:"Multilingual","long-context":"Long context",small:"Small & fast"};
let seq=0, catalog=[], folder, previousFolder, storageVolume, available, monitorOpen=false, activeTask, transfer, chat, loaded, busy, pending;
let openSettingsAfterCheck=false, setup, session="", stats="", controls={}, attachment, latestRequest=0;

const windowsHost = !window.webkit?.messageHandlers?.studio;
const windowsRequests = [];
function native(op, data={}) {
  return new Promise((resolve,reject) => {
    const id = ++seq;
    requests.set(id,{resolve,reject});
    if(windowsHost){windowsRequests.push([id,op,data]);return;}
    window.webkit.messageHandlers.studio.postMessage(JSON.stringify([id,op,data]));
  });
}
function receive(events) {
  for (const [event,value] of events) {
    if (event === "result") {
      const [id,data,error] = value;
      const job = requests.get(id);
      requests.delete(id);
      if (error) job.reject(new Error(error));
      else job.resolve(data);
    } else if (event === "moveProgress") {
      const [index,total,name]=value;
      $("#move-progress").textContent="Moving "+index+" of "+total+" · "+name;
    } else if (event === "defaultFolder") {
      previousFolder=folder;
      folder=value;
      if(!$("#tab-installed").hidden) showStorage(folder);
    } else if (event === "progressBytes") {
      const [n,total] = value;
      const bar = $("#transfer progress");
      if (total) bar.value = n/total;
      $("#transfer-label").textContent = transfer+" · "+bytes(n)+(total ? " of "+bytes(total)+" ("+Math.floor(n*100/total)+"%)" : "");
    } else handleEngine(event,value);
  }
}
function notice(text) {
  const t=el("div","toast",text);
  (dialog.open ? $("#download-body") : $("#toasts")).append(t);
  setTimeout(()=>t.remove(),6000);
}
window.onunhandledrejection = e => notice(e.reason.message);
function modal(title,...nodes) {
  $("#download-title").textContent=title;
  const body=el("div");
  body.append(...nodes);
  $("#download-body").replaceChildren(body);
  if (!dialog.open) dialog.showModal();
  return body;
}
function navigate(tab) {
  $("#models-panel").hidden=tab==="chat";
  $(".main").hidden=tab!=="chat";
  all("[data-tab]").forEach(b=>b.classList.toggle("active", b.dataset.tab===tab));
  all(".tab-panel").forEach(p=>p.hidden=p.id!=="tab-"+tab);
  $("#models-panel").scrollTop=0;
  showMonitor();
  if (tab==="chat") $("#input").focus();
  if (tab==="installed") refreshMemory();
  if (tab==="engines" && !setup && !busy) runTest("doctor");
}
function field(label, input) {
  const node=el("label","field",label);
  node.append(input);
  return node;
}
function heading(c) {
  const head=el("div","model-heading");
  const title=el("div");
  title.append(el("strong",null,c.name),el("div","muted small",c.publisher));
  head.append(publisherMark(c.publisher),title);
  return head;
}
function card(c) {
  const item=el("article","model-card");
  const details=btn("",()=>review(c),"card-info");
  details.append(heading(c),el("p",null,summary(c)));
  const tags=el("div","tags");
  for(const t of c.tasks.slice(0,3)) tags.append(el("span",t,labels[t]||t));
  const foot=el("div","card-foot");
  const size=el("span","size",bytes(c.approxBytes));
  size.prepend(icon("disk"));
  const saved=c.saved;
  const fit=el("span",c.fits?"good":"caution",saved?"On disk":c.fits?"Likely fits":"Low memory");
  fit.title="Initial estimate. Select the model to check memory for the chosen version.";
  const action=saved?loadButton(saved):btn("Download",()=>review(c),"btn small");
  if (!saved && transfer===c.name) {
    action.disabled=true;
    action.textContent="Downloading…";
  } else if (!saved) action.prepend(icon("download"));
  action.setAttribute("aria-label",action.textContent+" "+c.name);
  foot.append(size,fit,action);
  item.append(details,tags,foot);
  return item;
}
function discover() {
  const filters={query:$("#lib-search").value,task:activeTask,fits:$("#fits").checked,order:$("#order").value};
  // Derivatives may reuse the base model's exact filenames and byte counts.
  const installed=[...local.values()].filter(m=>m.size&&!/abliterated/i.test(m.path));
  const cards=catalog.map(c=>{
    const saved=installed.find(m=>m.name===c.file.split("/").pop() && m.size===c.approxBytes)
      || (c.localPrefix && installed.filter(m=>m.name.startsWith(c.localPrefix) && m.architecture===c.architecture)
          .sort((a,b)=>b.context-a.context || b.size-a.size)[0]);
    return saved?{...c, saved, fits:!!saved.context||loaded===saved.path, approxBytes:saved.size}:c;
  });
  const rows=matches(cards,filters,labels);
  $("#catalog-list").replaceChildren(...rows.map(card));
  $("#lib-count").textContent=rows.length+(rows.length===1?" model":" models");
  if (!rows.length) {
    const empty=el("div","empty-lib","No matches in the curated catalog. ");
    empty.append(btn("Search Hugging Face",()=>browseHub()));
    $("#catalog-list").append(empty);
  }
}
function destination() {
  const section=el("fieldset","destination");
  const legend=el("legend",null,"Where should this model be saved?");
  const useDefault=btn("",()=>select(folder),"storage-option");
  const choose=btn("",async()=>{
    const path=await native("folder");
    if(path)select(path);
  },"storage-option");
  const selectedPath=el("span","path");
  const target=el("small","muted");
  useDefault.append(icon("folder"),el("strong",null,"Use default folder"),el("span","path",folder));
  choose.append(icon("folder"),el("strong",null,"Choose another folder…"),selectedPath);
  const remember=el("input");
  remember.type="checkbox";
  const preference=el("label","check");
  preference.append(remember,"Use this folder by default for future downloads");
  section.append(legend,useDefault,choose,preference,target);
  function select(path){
    section.dataset.folder=path;
    const custom=path!==folder;
    useDefault.setAttribute("aria-pressed",String(!custom));
    choose.setAttribute("aria-pressed",String(custom));
    preference.hidden=!custom;
    if(!custom)remember.checked=false;
    selectedPath.textContent=custom?path:(storageVolume?"Choose a folder on "+storageVolume:"Choose a local folder");
    showTarget(path);
    section.dispatchEvent(new Event("change"));
  }
  function showTarget(path){
    target.hidden=path===section.dataset.folder;
    target.textContent=target.hidden?"":"Model subfolder: "+path;
  }
  select(folder);
  return {section,showTarget,get path(){return section.dataset.folder;},
    get makeDefault(){return remember.checked && !preference.hidden;}};

}
async function review(c, storage=destination()) {
  const initial=storage.path;
  const body=modal("Download model",heading(c),el("p","muted",c.family?summary(c):c.repo));
  const message=el("p","muted","Checking available versions and memory…");
  body.append(message);
  try {
    const rows=await native("list",{destination:initial,repo:c.repo,context:options.context,revision:c.revision,file:c.linkedFile});
    if (!body.isConnected || !dialog.open) return;
    const select=el("select");
    const choices=rows.filter(v=>v.available_ram_bytes<=v.available);
    const installed=rows.filter(v=>v.local && v.available_ram_bytes<=v.available);
    const pick=installed.at(-1) || choices.find(v=>v.file===c.file) || choices.find(v=>v.quant==="Q4_K_M") || choices.filter(v=>v.quant.startsWith("UD-")).at(-1) || choices[0] || rows[0];
    for (const i of rows.keys()) select.add(new Option("",i));
    select.value=String(rows.indexOf(pick));
    const detail=el("details");
    detail.append(el("summary",null,"Technical details"),el("p",null,c.description),el("p",null,[c.repo,c.license].filter(Boolean).join(" · ")));
    const file=el("code");
    detail.append(file);
    const go=btn("",()=>{},"btn primary");
    let revision=0;
    const update=async()=>{
      const id=++revision;
      const v=rows[select.selectedIndex];
      go.disabled=true;
      const destination=storage.path;
      const args={key:v.key,destination};
      storage.showTarget(destination);
      for(const [i,option] of [...select.options].entries()){
        const label=rows[i].quant+" · "+bytes(rows[i].download_bytes);
        option.textContent=label+(initial===destination && rows[i].local?" · On disk":rows[i]===pick && choices.length?" · Suggested":"")+" · "+rows[i].file;
      }
      let local;
      try {
        local=await native("localVariant",{...args,context:options.context});
      } catch(e) {
        if(id===revision)message.textContent=e.message;
        return;
      }
      if(id!==revision)return;
      go.disabled=false;
      storage.showTarget(local.folder);
      if(local?.required!=null) {
        message.className=local.required<=local.available?"muted":"caution";
        message.textContent="Found in this folder. We’ll verify the files before use. About "+ram(local.required)+" of "+ram(local.available)+" available memory needed.";
        file.textContent=v.file+" · "+v.parts+" file(s)";
        go.textContent="Verify and use";
        go.onclick=()=>download(c.name,{...args,makeDefault:storage.makeDefault},true);
        return;
      }
      const fits=v.available_ram_bytes<=v.available;
      message.className=fits?"muted":"caution";
      message.textContent=(fits?"":"May be too large. ")+(v.minimum_only?"At least ":"About ")+ram(v.available_ram_bytes)+" of "+ram(v.available)+" available memory needed. "+
        (v.checksums?"SHA-256 verification included.":"No published checksum for one or more files.");
      file.textContent=v.file+" · "+v.parts+" file(s) · "+v.context.toLocaleString()+" context tokens";
      go.textContent=(fits?"Download":"Download anyway")+" · "+bytes(v.download_bytes);
      go.onclick=()=>download(c.name,{...args,makeDefault:storage.makeDefault});
    };
    select.onchange=update;
    storage.section.onchange=e=>{if(e.target===storage.section)update();};
    update();
    const actions=el("div","settings-actions");
    actions.append(btn("Cancel",()=>dialog.close(),"btn ghost"),go);
    body.append(field("Version",select),message,detail,storage.section,actions);
  } catch(e) {
    message.textContent=e.message;
    if(e.message.includes("No complete GGUF")&&!c.revision&&!/gguf$/i.test(c.repo)){
      message.textContent="This repository has no complete GGUF models. Check for a GGUF edition from the same publisher.";
      body.append(btn("Check "+c.repo+"-GGUF",()=>openHubModel({repo:c.repo+"-GGUF"},storage),"btn repo"));
    }
  }
}
function openHubModel({repo,revision,file},storage){
  if(repo.toLowerCase()==="tongyi-mai/z-image-turbo"&&!file&&(!revision||revision==="main"))return zImageDetails();
  return review({repo,revision,linkedFile:file,name:repo.split("/").pop(),publisher:repo.split("/")[0]},storage);
}
async function browseHub(abliterated=false) {
  const query=el("input");
  query.type="search";
  query.placeholder=abliterated?"Model name, e.g. Qwen4, or paste a link":"Model name, publisher/repo or link";
  query.setAttribute("aria-label","Search Hugging Face or paste a link");
  query.value=$("#lib-search").value;
  const results=el("div","rows");
  results.setAttribute("aria-live","polite");
  const search=async()=>{
    const id=++latestRequest, term=query.value.trim();
    try {
      const link=modelLink(term);
      if(link)return link.url?direct(link.url):openHubModel(link);
      results.textContent="Searching public GGUF models…";
      const repos=await native("search",{term,abliterated});
      if(id!==latestRequest)return;
      results.replaceChildren(...repos.map(repo=>btn(repo,()=>openHubModel({repo}),"btn repo")));
      if(!repos.length)results.textContent="No matches. Try a shorter name or paste a model link.";
    } catch(e) { if(id===latestRequest)results.textContent=e.message; }
  };
  const tools=el("div","tools");
  tools.append(query,btn("Search",search,"btn primary"));
  query.onkeydown=e=>{if(e.key==="Enter")search();};
  const intro=el("p","muted",abliterated?
    "These community models are modified to reduce refusals. Results match “abliterated” in the repository name. Behavior and quality vary. Check the publisher and license.":
    "Search public GGUF models on Hugging Face.");
  modal(abliterated?"Abliterated models":"Hugging Face",intro,tools,
    btn("Download from a link",()=>direct(),"btn small ghost"),results);
  query.focus();
  await search();
}
function direct(value="") {
  const url=el("input"),hash=el("input");
  const storage=destination();
  url.placeholder="https://…/model.gguf";
  url.value=value;
  const go=btn("Continue",()=>{
    const text=url.value.trim(),digest=hash.value.trim();
    try {
      const link=modelLink(text);
      if(!link)throw new Error("Enter a public HTTPS link or publisher/repository.");
      if(link.repo){
        if(digest){
          if(!link.file)throw new Error("A manual checksum requires a link to a single GGUF file.");
          const fileURL=new URL(text);
          fileURL.pathname=fileURL.pathname.replace("/blob/","/resolve/");
          return download("Direct download",{url:fileURL.href,digest,destination:storage.path,makeDefault:storage.makeDefault});
        }
        return openHubModel(link,storage);
      }
      return download("Direct download",{url:link.url,digest,destination:storage.path,makeDefault:storage.makeDefault});
    } catch(e){notice(e.message);}
  },"btn primary");
  const actions=el("div","settings-actions");
  actions.append(btn("Cancel",()=>dialog.close(),"btn ghost"),go);
  modal("Download from a link",el("p","muted","Hugging Face links open version review. Direct files and links with a manual checksum start downloading when you continue."),
    field("Hugging Face repository or HTTPS file link",url),field("SHA-256 for direct files (optional)",hash),storage.section,actions);
  url.focus();
}
async function download(name,args,verify=false) {
  if (transfer) return notice("Finish or cancel the current download first.");
  dialog.close();
  const oldFolder=folder;
  transfer=verify?"Verifying "+name:name;
  discover();
  $("#transfer-label").textContent="Starting "+name+"…";
  $("#transfer progress").removeAttribute("value");
  $("#transfer").hidden=false;
  try {
    const [entry]=await native("download",{...options,...args});
    addModels([entry]);
    $("#local-search").value="";
    renderLocal();
    if(!busy && $(".main").hidden) {
      navigate("installed");
      const actions=el("div","settings-actions");
      actions.append(btn("Later",()=>dialog.close(),"btn ghost"),loadButton(entry));
      const body=modal(verify?"Files verified":"Download complete",el("strong",null,entry.title),el("p","muted",entry.path),el("p",null,entry.detail));
      if(args.makeDefault && folder===args.destination && oldFolder!==folder) {
        body.append(el("p",null,"Default folder updated. Move existing models from "+oldFolder+"?"),
                    btn("Review models to move…",reviewMove));
      }
      body.append(actions);
    } else notice(name+" is ready in My models."+(args.makeDefault && oldFolder!==folder?" You can move existing models in Settings.":""));
  } catch(e) { notice(e.message); }
  finally { transfer=null; $("#transfer").hidden=true; discover(); }
}
function showMemory(memory) {
  available=memory;
  $("#hw-line").textContent=$("#ram-free").textContent=ram(memory)+" RAM available";
  for(const c of catalog) c.fits=c.minimum<=memory;
}
async function showStorage(path) {
  const disk=await native("storage");
  if(path!==folder)return;
  $("#disk-free").textContent=disk?disk.volume+" · "+bytes(disk.free)+" free on disk":"Storage unavailable";
  $("#disk-free").title=path;
}
async function refreshMemory() {
  if(folder) showStorage(folder);
  const result=await native("resources",options);
  showMemory(result.memory);
  addModels(result.models);
}
function unload() {
  native("unload");
  loaded=null;session=stats="";
  setBusy(null);renderLocal();discover();navigate("installed");
}
async function checkRoom(path) {
  if(busy)return notice("Wait for the current operation to finish or stop it first.");
  if(dialog.open)dialog.close();
  const release=!!loaded;
  if(release)unload();
  await refreshMemory();
  // The engine needs a moment to exit before its memory is free.
  for(let i=0;release && i<12 && !busy && !loaded && !local.get(path)?.context;i++){
    await new Promise(done=>setTimeout(done,500));
    await refreshMemory();
  }
  if(busy||loaded)return;
  const current=local.get(path);
  notice(current?.context?"There’s enough RAM now. Choose a load option to start.":current?.detail||"Check that the model disk is connected.");
}
function loadButton(m) {
  if(!m.context && m.path!==loaded){
    // The loaded model counts as used memory even while it is idle.
    if(m.status==="No room")return btn(loaded?"Unload & check":"Check RAM",()=>checkRoom(m.path),"btn small");
    return btn("Details",()=>modal(m.title,el("p",null,m.detail),el("p","muted",m.path)),"btn small");
  }
  const label=loaded===m.path?"Chat":m.mapped?"Load via disk":"Load & chat";
  return btn(label,()=>start(m.path),"btn small primary");
}
function addModels(entries) {
  for(const m of entries) local.set(m.path,m);
  renderLocal();
  discover();
}
async function scan(action) {
  const items=await native(action,options);
  addModels(items);
  if(action==="file" && items.length && items[0].context) start(items[0].path);
  if(action==="common" && !items.length) notice("No GGUF models found in common locations.");
}
function renderLocal() {
  const list=$("#installed-list"), select=$("#model-select");
  $("#owned").textContent=local.size;
  list.replaceChildren();
  select.replaceChildren(new Option("Choose a model…",""));
  for (const m of local.values()) {
    if (m.context || m.path===loaded) select.add(new Option(m.title,m.path));
    if (!m.path.toLowerCase().includes($("#local-search").value.toLowerCase())) continue;
    const row=el("article","row"), info=el("div","info");
    const name=el("div","name",m.title);
    if (m.path===loaded) name.append(el("span","badge ok","Loaded"));
    const detail=loaded===m.path?"Ready to chat":m.detail;
    info.append(name,el("div","meta",m.size?bytes(m.size)+" on disk · "+detail:detail),el("div","meta",m.path));
    row.append(info, loadButton(m));
    list.append(row);
  }
  select.value=loaded||"";
  if(!list.children.length) list.append(el("p","muted","No matching models. Add a folder or find a model in Discover."));
}

function newChat(path) {
  return {id:++seq,path,messages:[],title:"New chat"};
}
function start(path, previous) {
  if (busy) return notice("Wait for the current operation to finish or stop it first.");
  dialog.close();
  chat=previous||newChat(path);
  resetImages();
  attachment=null;
  $("#input").value="";
  $("#attach").textContent="Attach";
  navigate("chat");
  renderChat();
  if (path!==loaded) {
    session=stats="";
    loaded=null;
    setBusy("open");
    const placement=local.get(path)?.mapped?{device:"cpu-mmap",power:"auto"}:{};
    native("open",{...options,...placement,path}).catch(e=>handleEngine("error",e.message));
  } else setBusy(null);
}
function setBusy(op) {
  busy=op;
  $("#advanced").disabled=!!busy||!loaded;
  if(!loaded)profileIndicator(false);
  showWebMode();
  showImages();
  const status=({open:"Loading…",ask:"Generating…",check:"Checking cache…",assess:"Testing…",doctor:"Checking setup…"})[op] || (loaded?"Ready":"Unloaded");
  $("#model-status").textContent=$("#mon-state").textContent=status;
  $("#model-status").className="pill "+(busy?"loading":loaded?"ready":"");
  $("#model-select").disabled=!!busy;
  $("#model-select").value=chat?.path||"";
  $("#unload").hidden=!loaded || !!busy;
  $("#cancel-test").hidden=!["assess","check"].includes(op);
  $("#attach").disabled=!!busy;
  $("#send").classList.toggle("stop",op==="ask");
  $("#send").setAttribute("aria-label",op==="ask"?"Stop":"Send");
  $("#doctor").disabled=!!busy;
  $("#assess").disabled=!!busy||!loaded;
  $("#check").disabled=!!busy||!loaded;
  updateComposer();
  monitor();
}
function renderChats() {
  const list=$("#chat-list");
  list.replaceChildren();
  for(const c of [...chats.values()].reverse()) {
    const item=btn("",()=>{if(c===chat&&(loaded||busy))navigate("chat");else start(c.path,c);},"chat-item"+(c===chat?" active":""));
    const remove=el("span","del","✕");
    remove.title="Delete chat";
    remove.onclick=e=>{
      e.stopPropagation();
      if(busy)return;
      chats.delete(c.id);
      native("forget",{id:c.id});
      if(c===chat && loaded) start(loaded);
      else if(c===chat){chat=null;navigate("installed");}
      renderChats();
    };
    item.append(el("span","title",c.title),remove);
    list.append(item);
  }
  if (!chats.size) list.textContent="No chats yet";
}
function renderChat() {
  renderChats();
  const transcript=$("#transcript");
  const thread=el("div","thread");
  transcript.replaceChildren(thread);
  if(!chat.messages.length) {
    const welcome=el("div","welcome");
    const mark=$(".landscape .vista").cloneNode(true);
    mark.setAttribute("viewBox","317 0 200 200");
    welcome.append(mark,el("h1",null,"What can I help with?"),el("p",null,"Choose Local for private chat or Web Search for answers with sources."));
    const ideas=el("div","suggestions");
    for(const [shape,title,text] of [["book","Explain an idea","Explain how solar panels work in simple terms."],["spark","Brainstorm","Suggest three ideas for a weekend project."],["lines","Write a draft","Draft a friendly invitation to a team lunch."],["code","Help with code","Write a Python function that removes duplicates."]]){
      const b=btn("",()=>{$("#input").value=text;updateComposer();$("#input").focus();},"suggestion");
      b.append(el("strong",null,title),el("span",null,text));
      b.firstChild.prepend(icon(shape));
      ideas.append(b);
    }
    welcome.append(ideas);
    thread.append(welcome);
  }
  for (const m of chat.messages) {
    const user=el("div","msg user");
    user.append(el("div","bubble",m.question));
    if(m.photos?.length){
      const strip=el("div","input-photos");
      for(const p of m.photos)strip.append(picture(p));
      user.append(strip);
    }
    const reply=el("div","msg assistant"),mark=el("img","avatar"),body=el("div","body");
    mark.src="mark.svg";mark.alt="";
    const answer=el("div","answer");
    answer.innerHTML=renderMarkdown(m.text);
    body.append(answer);
    if (m===pending) {
      answer.classList.add("cursor");
      m.answer=answer;
      m.activity=el("div","web-activity",m.activityText||"");
      m.activity.hidden=!m.activityText;
      body.prepend(m.activity);
    } else {
      gallery(m,body);
      addSources(m,body,answer);
      const meta=el("div","stats",[m.stats?.includes("Qwen3-VL")||m.gallery?.length?"":m.sources?.length?"Web":m.mode==="auto"&&!m.failed?"Auto · Local":"",m.stats].filter(Boolean).join(" · "));
      if(m.text) meta.append(btn("Copy",()=>copy(m.text+(m.sources?.length?"\n\n"+m.sources.map((s,i)=>"["+(i+1)+"] "+s.url).join("\n"):"")),"btn small ghost"));
      body.append(meta);
    }
    reply.append(mark,body);
    thread.append(user,reply);
  }
  transcript.scrollTop=transcript.scrollHeight;
}
function updateComposer(){
  const input=$("#input");
  input.style.height="auto";
  input.style.height=Math.min(input.scrollHeight,220)+"px";
  $("#send").disabled=busy!=="ask" && (!!busy||!loaded||!input.value.trim());
}
function send(){
  if (busy==="ask")return native("stop");
  const input=$("#input"), text=input.value.trim();
  if (!text||!loaded||busy)return;
  if(!chat.messages.length)chat.title=text.slice(0,46);
  chats.set(chat.id,chat);
  pending={mode:chat.mode||"local",started:Date.now(),question:(attachment?attachment.name+"\n":"")+text,text:"",draft:text,attachment};
  chat.messages.push(pending);
  const media=imageConfig.enabled?{tool:imageTool,explicitShape:imageTool!=="auto",ids:photos.map(p=>p.id),...artwork}:null;
  pending.photos=photos;pending.tool=imageTool;resetImages();
  const prompt=attachment?attachment.text+"\n\n"+text:text;
  attachment=null;
  $("#attach").textContent="Attach";
  input.value="";
  setBusy("ask");
  renderChat();
  native("ask",{prompt,media,question:text,mode:pending.mode,thinking:options.thinking,id:chat.id}).catch(e=>handleEngine("error",e.message));
}
function finish(error){
  if(error) {
    pending.failed=true;
    pending.stats=error;
    if(!$("#input").value && error!=="Stopped."){
      $("#input").value=pending.draft;
      attachment=pending.attachment;
      photos=pending.photos||[];imageTool=pending.tool||"auto";
      if(attachment)$("#attach").textContent="Remove "+attachment.name.slice(0,15);
    }
  }
  delete pending.activity;
  delete pending.answer;
  delete pending.attachment;
  pending=null;
  setBusy(null);
  renderChat();
}
function handleEngine(event,value){
  switch(event){
    case "thinking":
      controls=value;
      if(!controls.toggle&&!controls.effort&&options.thinking==="on")options.thinking="auto";
      break;
    case "customProfile":profileIndicator(value);break;
    case "path":loaded=value;break;
    case "ready":
      session=value;
      if (busy==="check") $("#diagnostic").textContent+=" Model reloaded.";
      setBusy(null);
      renderLocal();
      discover();
      if(!$(".main").hidden)$("#input").focus();
      break;
    case "gallery":if(pending)pending.gallery=value;break;
    case "mediaRestored":session=value;break;
    case "mediaUnloaded":loaded=null;session="";renderLocal();notice(value);break;
    case "sources":if(pending)pending.sources=value;break;
    case "webProgress":
      if(pending){
        pending.activityText=value;
        pending.activity.textContent=value;
        pending.activity.hidden=false;
        $("#mon-state").textContent=value;
      }
      break;
    case "text":{
      pending.activity.hidden=true;
      const box=$("#transcript"),follow=box.scrollHeight-box.scrollTop-box.clientHeight<100;
      pending.text+=value;
      pending.answer.textContent=pending.text;
      if(follow)box.scrollTop=box.scrollHeight;
      break;
    }
    case "turns":
      // Include model unloading and restoration in the user-visible elapsed time.
      const elapsed=((Date.now()-pending.started)/1000).toFixed(1)+"s total";
      if(pending.gallery)value=value.replace(/\d+\.\d+s total$/,elapsed);
      else if(pending.sources?.length)value=elapsed+" · "+value;
      stats=pending.stats=value;
      break;
    case "done":finish();break;
    case "cancel":case "error":case "overflow":
      if(pending)finish(value);
      else{
        if(busy==="doctor" && openSettingsAfterCheck){openSettingsAfterCheck=false;settings();}
        if(busy==="open"||busy==="check")loaded=null;
        $("#diagnostic").textContent=value;
        notice(value);
        setBusy(null);
        renderLocal();
      }
      break;
    case "setup":
      setup=value;
      if(openSettingsAfterCheck){openSettingsAfterCheck=false;settings();}
      $("#diagnostic").textContent="Setup checked. "+ram(value.available_MiB*2**20)+" RAM available.";
      setBusy(null);
      break;
    case "progress":case "notice":case "assessed":
      $("#diagnostic").textContent=value;
      if(event==="assessed")setBusy(null);
      break;
  }
}
function monitor(){
  const vulkan=windowsHost && loaded && session.includes("llama.cpp Vulkan");
  const rows=[
    ["Inference engine",vulkan?"llama.cpp Vulkan":options.backend==="native"?"LLMario2 Native":"llama.cpp"],
    ["Runtime",vulkan?"Bundled · Vulkan":setup?(setup.bundled?"LLMario 2 · bundled":"External worker")+" · "+setup.worker:"LLMario 2"],
    ["Hardware",setup?setup.hardware.devices.map(d=>d.name+" · "+d.free_mib+" MiB free").join(", ")||(windowsHost?setup.cpu+" · "+setup.hardware.status:setup.cpu):"Run Check setup for device details."],
    ["Loaded model",loaded||"No model loaded"],
    ["Session",session||"Load a model to see device and context."],
    ["Last reply",stats||"Send a message to see speed and time to first text."]
  ];
  if(pending)rows.push(["Generating",Math.floor((Date.now()-pending.started)/1000)+" seconds"]);
  for(const selector of ["#engine-info","#mon-body"]){
    const box=$(selector);
    box.replaceChildren();
    for(const [key,value] of rows){
      const row=el("div","engine-row");
      row.append(el("strong",null,key),el("div","muted",value));
      box.append(row);
    }
  }
}
function runTest(op) {
  if(busy)return;
  const run=()=>{
    dialog.close();
    setBusy(op);
    $("#diagnostic").textContent="Checking…";
    native(op);
  };
  if(op==="doctor")return run();
  modal(op==="check"?"Check cache precision":"Test model answers",
    el("p",null,op==="check"?"Run 12 local tests and reload the model? This can take several minutes.":"Run six built-in prompts? Your conversation stays separate."),
    btn("Start",run,"btn primary"));
}
async function reviewMove(){
  if(busy || transfer)return notice("Finish the current task first.");
  const status=el("p","muted","Checking model files and which ones are in use…");
  const body=modal("Move existing models?",status);
  let plan;
  try {
    plan=await native("previewMove");
  } catch(error) {
    status.textContent=error.message;
    return;
  }
  if(!body.isConnected || !dialog.open)return;
  const count=plan.models.length;
  const size=plan.models.reduce((sum,m)=>sum+m.size,0);
  status.textContent="Your new default is saved. Only the listed GGUF chat models will move. Subfolders and split files stay together.";
  const paths=el("div","move-paths");
  for(const [label,path] of [["From",plan.source],["To",plan.destination]]) {
    paths.append(el("strong",null,label),el("span","path",path));
  }
  body.append(paths);
  const list=el("div","move-list");
  for(const m of plan.models){
    const row=el("div");
    row.append(el("span",null,m.name),el("small","muted",bytes(m.size)+(m.parts>1?" · "+m.parts+" parts":"")));
    list.append(row);
  }
  const label=count===1?"1 model":count+" models";
  if(count)body.append(el("strong",null,label+" · "+bytes(size)),list);
  else body.append(el("p",null,"No eligible chat models to move."));
  if(plan.skipped.length){
    const skipped=el("details","move-skipped");
    skipped.append(el("summary",null,"Staying in place ("+plan.skipped.length+")"));
    for(const item of plan.skipped)skipped.append(el("p","muted",item));
    body.append(skipped);
  }
  const actions=el("div","settings-actions");
  actions.append(btn(count?"Keep in place":"Done",()=>dialog.close(),"btn ghost"));
  if(count)actions.append(btn("Move "+label,()=>moveModels(plan.token),"btn primary"));
  body.append(actions);
}

async function moveModels(token){
  const progress=el("p",null,"Preparing files…");
  progress.id="move-progress";
  const stop=btn("Stop moving",async()=>{
    stop.disabled=true;
    await native("cancelDownload");
  });
  const body=modal("Moving models",progress,stop);
  const preventClose=e=>e.preventDefault();
  dialog.addEventListener("cancel",preventClose);
  $("#dismiss").hidden=true;
  try {
    const {moved,errors}=await native("moveModels",{token});
    for(const old of Object.keys(moved))local.delete(old);
    for(const c of new Set([...chats.values(),chat]))if(c && moved[c.path])c.path=moved[c.path];
    await scan("scan");
    if(!$("#tab-installed").hidden)showStorage(folder);
    const count=Object.keys(moved).length;
    $("#download-title").textContent=errors.length?"Move report":"Move complete";
    body.replaceChildren(el("p",null,(count===1?"1 model moved to ":count+" models moved to ")+folder));
    for(const message of errors)body.append(el("p","caution",message));
  } catch(error) {
    $("#download-title").textContent="Move interrupted";
    body.replaceChildren(el("p","caution",error.message));
  } finally {
    dialog.removeEventListener("cancel",preventClose);
    $("#dismiss").hidden=false;
    body.append(btn("Done",()=>dialog.close(),"btn primary"));
  }
}

function settings(){
  const body=modal("Settings",el("p","muted",windowsHost && setup?.bundled?"Automatic uses llama.cpp Vulkan on a compatible NVIDIA, AMD or Intel GPU. If GPU loading fails, the selected CPU engine takes over. Changing devices reloads your model.":"Changing engines or devices reloads the current model. For Kimi Linear on a memory-limited Mac, choose CPU (memory mapped)."));
  const downloads=el("div","download-preference");
  const path=el("div","path",folder);
  let selectedFolder;
  const hint=el("small","muted");
  const review=btn("Move models from previous folder…",reviewMove,"btn small");
  function updateHint(){
    const changed=selectedFolder && selectedFolder!==folder;
    hint.textContent=(storageVolume?"Downloads stay on "+storageVolume+". ":"")+
      (changed?"After saving, you can review and move existing models.":"Changing folders leaves files in place unless you choose to move them.");
    review.hidden=!!changed || !previousFolder;
  }
  updateHint();
  const change=btn("Change folder…",async()=>{
    const choice=await native("folder");
    if(!choice)return;
    selectedFolder=choice;
    path.textContent=choice;
    updateHint();
  },"btn small");
  change.prepend(icon("folder"));
  downloads.append(el("strong",null,"Default model download folder"),change,path);
  downloads.append(hint,review);
  body.append(downloads);
  const devices=["auto","cpu","cpu-mmap",...(setup?.hardware.devices||[]).map(d=>d.id)];
  const inputs={};
  for(const [name,title,choices] of [
    ["backend",windowsHost && setup?.bundled?"CPU engine":"Inference engine",["native","llamacpp"]],
    ["device","Device",[...new Set([...devices,options.device])]],
    ["power","Performance",["auto","eco","fixed","learn"]],
    ["context","Context length (tokens)",[2048,4096,8192,12288,16384,24576,32768,65536]],
    ["thinking","Thinking",controls.toggle||controls.effort?["auto","on","default"]:["auto","default"]]
  ]) {
    const input=inputs[name]=el("select");
    choices.forEach(v=>{
      const gpu=name==="device" && setup?.hardware.devices.find(d=>d.id===v);
      const label=gpu?gpu.name+" · "+gpu.id+" · "+gpu.free_mib+" MiB free":
        ({auto:"Automatic",cpu:"CPU","cpu-mmap":"CPU (memory mapped)",native:"LLMario2 Native",llamacpp:"llama.cpp"})[v]||v;
      input.add(new Option(label,v));
    });
    input.value=choices.includes(options[name])?options[name]:"auto";
    body.append(field(title,input));
  }
  inputs.device.onchange=()=>{
    inputs.power.disabled=inputs.device.value==="cpu-mmap";
    if(inputs.power.disabled) inputs.power.value="auto";
  };
  inputs.device.onchange();
  const readImages=imageSettings(body);
  body.append(btn("Save settings",async()=>{
    if(busy)return notice("Finish the current task first.");
    await applyImages(readImages());
    const next={...options};
    for(const [key,input] of Object.entries(inputs))next[key]=key==="context"?Number(input.value):input.value;
    const reload=(next.backend!==options.backend || next.device!==options.device) && loaded;
    const oldFolder=folder;
    folder=await native("settings",selectedFolder?{...next,destination:selectedFolder}:next);
    if(oldFolder!==folder)previousFolder=oldFolder;
    if(!$("#tab-installed").hidden)showStorage(folder);
    if(next.backend!==options.backend)setup=null;
    Object.assign(options,next);
    dialog.close();
    if(reload){
      loaded=null;
      session=stats="";
      setBusy("open");
      native("open",{...options,path:reload}).catch(e=>handleEngine("error",e.message));
    }
    await scan("scan");
    if(oldFolder!==folder){
      if(!busy && !transfer && !dialog.open)await reviewMove();
      else notice("Default updated. Review existing models to move in Settings.");
    }
  },"btn primary"));
}
async function copy(text) {await native("copy",{text});notice("Copied");}
function toggleMonitor(){
  monitorOpen=!monitorOpen;
  showMonitor();
}
function showMonitor(){
  const panel=$("#monitor-panel");
  panel.hidden=!monitorOpen||$(".main").hidden;
  $(".app").classList.toggle("monitor-on",!panel.hidden);
  $("#toggle-monitor").setAttribute("aria-pressed", !panel.hidden);
  monitor();
}

async function init(){
  all("[data-icon]").forEach(b=>b.prepend(icon(b.dataset.icon)));
  all("[data-tab]").forEach(b=>b.onclick=()=>navigate(b.dataset.tab));
  $("#advanced").onclick=advancedControls;
  $("#dismiss").onclick=()=>dialog.close();
  $("#new-chat").onclick=()=>{
    if (loaded) return start(loaded);
    if (chat?.path && local.has(chat.path)) return start(chat.path);
    navigate(local.size?"installed":"library");
  };
  $("#lib-search").oninput=discover;
  $("#order").onchange=$("#fits").onchange=discover;
  for(const [key,label] of [[null,"All"],...Object.entries(labels)]){
    const b=btn(label,()=>{
      activeTask=key;
      all(".chip-btn").forEach(t=>{
        t.classList.toggle("active",t===b);
        t.setAttribute("aria-pressed",t===b);
      });
      discover();
    },"chip-btn"+(key?"":" active"));
    b.setAttribute("aria-pressed",!key);
    $("#lib-tasks").append(b);
  }
  $("#hub").onclick=()=>browseHub();
  $("#abliterated").onclick=()=>browseHub(true);
  $("#refresh-ram").onclick=refreshMemory;
  $("#open-file").onclick=()=>scan("file");
  $("#scan").onclick=()=>scan("add");
  $("#common").onclick=()=>scan("common");
  $("#direct").onclick=()=>direct();
  $("#local-search").oninput=renderLocal;
  $("#stop-download").onclick=()=>native("cancelDownload");
  $("#open-settings").onclick=()=>{
    if (!setup && !busy) {
      openSettingsAfterCheck=true;
      runTest("doctor");
    } else settings();
  };
  $("#model-select").onchange=e=>e.target.value?start(e.target.value):navigate("installed");
  $("#unload").onclick=unload;
  $("#attach").onclick=async()=>{
    attachment=attachment?null:await native("attach");
    $("#attach").textContent=attachment?"Remove "+attachment.name.slice(0,15):"Attach";
  };
  $("#composer").onsubmit=e=>{e.preventDefault();send();};
  $("#input").oninput=updateComposer;
  $("#input").onkeydown=e=>{
    if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!busy)send();}
  };
  $("#transcript").onclick=e=>{
    const button=e.target.closest(".md-copy");
    if(button)copy(button.closest(".md-code").querySelector("code").textContent);
  };
  $("#toggle-monitor").onclick=$("#mon-close").onclick=toggleMonitor;
  for(const op of ["doctor","check","assess"])$("#"+op).onclick=()=>runTest(op);
  $("#cancel-test").onclick=()=>native("stop");
  document.onkeydown=e=>{
    if(dialog.open || $("#appearance").open)return;
    if(e.metaKey) {
      if(e.key==="n")$("#new-chat").click();
      if(e.key==="o")$("#open-file").click();
      if(e.key===",")$("#open-settings").click();
      if(e.shiftKey&&e.key.toLowerCase()==="m"&&!$(".main").hidden)toggleMonitor();
      return;
    }
    if(e.target.matches("input,textarea,select"))return;
    if(e.key==="/"&&!$("#tab-library").hidden&&!$("#models-panel").hidden){
      e.preventDefault();$("#lib-search").focus();
    }

  };
  navigate("library");
  renderChats();
  const info=await native("init");
  document.title="LLMario2 "+info.version;
  $(".brand-sub").textContent=info.version;
  setupAppearance(info.settings.appearance);
  configureWeb(info);
  setupImages();
  if(info.settings.media?.enabled)try{await applyImages(info.settings.media);}catch(e){notice(e.message);}
  available=info.memory;
  folder=info.folder;
  previousFolder=info.settings.previousFolder;
  storageVolume=info.volume;
  for(const k of Object.keys(options))options[k]=info.settings[k]??options[k];
  catalog=info.models.map(c=>({...c,fits:c.minimum<=available}));
  showMemory(available);
  discover();
  setBusy(null);
  setInterval(()=>{if(pending&&!$("#monitor-panel").hidden)monitor();},1000);
  await scan("scan");
}
init();
