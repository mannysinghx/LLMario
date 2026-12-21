let webConfig={provider:"SearXNG",cache:true,allow:[],block:[]};
function showWebMode(){
  const mode=chat?.mode||"local";
  for(const b of all("[data-mode]")){
    b.setAttribute("aria-pressed",String(b.dataset.mode===mode));
    b.disabled=!!busy;
  }
  $("#web-settings").disabled=!!busy;
  $(".composer-hint").textContent=mode==="local"?"Offline chat · Enter to send, Shift+Enter for a new line":
    (mode==="auto"?"Auto may send":"Web Search sends")+" this question to "+webConfig.provider+" or opens your links. Attachments stay local.";
  $("#input").placeholder=mode==="local"?"Message a local model…":mode==="web"?"Search the web or paste public HTTPS links…":"Ask a question or paste a link…";
}
function webSettings(){
  const provider=el("select"), key=el("input"),allow=el("input"),block=el("input"),cache=el("input");
  for(const name of ["SearXNG","Brave","Tavily"])provider.add(new Option(name==="SearXNG"?"SearXNG · on this computer":name,name));
  provider.value=webConfig.provider;
  key.type="password";key.autocomplete="off";key.placeholder="Only kept until you quit";
  allow.placeholder="All public sites";block.placeholder="example.com, example.org";
  for(const [k,input] of [["allow",allow],["block",block]])input.value=webConfig[k].join(", ");
  cache.type="checkbox";cache.checked=webConfig.cache;
  const secret=field("API key for this session",key);
  provider.onchange=()=>{key.value="";secret.hidden=provider.value==="SearXNG";};
  provider.onchange();
  const note=el("label","check web-cache-choice");
  note.append(cache,"Reuse web results for 15 minutes");
  const clear=btn("Clear cache",async()=>{
    await native("clearWeb");notice("Web cache cleared.");
  },"btn ghost small");
  const save=btn("Save",async()=>{
    webConfig=await native("webSettings",{provider:provider.value,key:key.value,allow:allow.value,block:block.value,cache:cache.checked});
    key.value="";
    dialog.close();showWebMode();notice("Web settings saved.");
  },"btn primary");
  const actions=el("div","settings-actions");
  actions.append(clear,el("div","spacer"),btn("Cancel",()=>dialog.close(),"btn ghost"),save);
  modal("Web settings",el("p","muted","Local mode stays offline. Web Search and Auto may share your current question with search providers and contact public sites. SearXNG forwards searches to external search engines. Your model, attachments and chat history stay on this computer."),
    field("Search provider",provider),secret,
    field("Only read these domains (optional)",allow),field("Never read these domains",block),
    el("p","muted small","Separate domains with commas. Filters apply to results and pages, including subdomains. Blocks take priority."),
    note,el("p","muted small","Cached search results and page text are stored locally. Clear the cache to refresh them immediately."),actions);
}
function openSource(s){
  return native("source",{id:s.id}).catch(e=>notice(e.message));
}
function addSources(m,body,answer){
  if(!m.sources?.length)return;
  const section=el("div","references");
  section.append(el("strong","reference-label","Sources · "+m.sources.length));
  for(const [i,s] of m.sources.entries()){
    const item=btn("",()=>openSource(s),"reference");
    item.title=s.url;
    const detail=el("span","ref-detail");
    detail.append(el("strong",null,s.title||s.domain),
      el("small",null,[s.domain,s.asOf||(s.date?"Published "+s.date:"Publication date unavailable"),s.kind!=="Page"&&s.kind,s.cached&&"Cached"].filter(Boolean).join(" · ")));
    item.append(el("span","ref-num",String(i+1)),detail,el("span",null,"↗"));
    section.append(item);
  }
  body.append(section);
  const walker=document.createTreeWalker(answer,NodeFilter.SHOW_TEXT);
  const nodes=[];
  while(walker.nextNode())if(!walker.currentNode.parentElement.closest("pre,code"))nodes.push(walker.currentNode);
  for(const n of nodes){
    const pieces=n.data.split(/(\[\d{1,3}\])/g);
    if(pieces.length===1)continue;
    n.replaceWith(...pieces.map((v,i)=>{
      if(i%2===0)return v;
      const s=m.sources[Number(v.slice(1,-1))-1];
      if(!s)return " [unverified reference]";
      const link=btn(v,()=>openSource(s),"citation");
      link.title=s.url;link.setAttribute("aria-label","Open source "+v+" "+s.domain);
      return link;
    }));
  }
}
function configureWeb(info){
  webConfig=info.web||webConfig;
  $("#web-settings").onclick=webSettings;
  for(const b of all("[data-mode]"))b.onclick=()=>{
    if(!chat||busy)return;
    chat.mode=b.dataset.mode;
    showWebMode();showImages();
    $("#input").focus();
  };
  showWebMode();
}
