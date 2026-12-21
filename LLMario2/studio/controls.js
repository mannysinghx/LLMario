"use strict";
function profileIndicator(custom){
  const button=$("#advanced");
  button.classList.toggle("custom-profile",custom);
  button.title=custom?"Custom settings active for this model":"Adjust settings for this model";
}
async function advancedControls(){
  const path=loaded;
  const p=await native("modelControls",{path});
  if(path!==loaded||busy)return;
  const intro=el("p","muted","Saved on this computer for "+(local.get(path)?.title||path.split("/").pop())+". Changes apply to the next request.");
  const list=el("div","control-list"), actions=el("div","settings-actions");
  const inputs={};
  function section(label,help){
    const group=el("details");
    group.append(el("summary",null,label),el("p","muted",help));
    list.append(group);
    return group;
  }
  function add(group,key,label,node){
    inputs[key]=node;
    node.value=p[key]??"";
    group.append(field(label,node));
    return node;
  }
  function choice(group,key,label,choices){
    const node=el("select");
    for(const [value,text] of Object.entries(choices))node.add(new Option(text,value));
    return add(group,key,label,node);
  }
  function number(group,key,label,min,max,step=1){
    const node=el("input");
    Object.assign(node,{type:"number",min,max,step,placeholder:"Automatic",required:key==="steps"||key==="zSteps"});
    return add(group,key,label,node);
  }
  function instructions(group,key,label,maxLength){
    const node=el("textarea");
    Object.assign(node,{rows:3,maxLength});
    return add(group,key,label,node);
  }
  function reveal(select,node,value){
    select.onchange=()=>{node.parentNode.hidden=select.value!==value;};
    select.onchange();
  }
  const chatGroup=section("Chat & creativity","Model defaults use the worker’s sampling and thinking settings. Explicit temperature and length still apply. Training can affect what a model will answer.");
  chatGroup.open=true;
  const mode=choice(chatGroup,"chat","Chat mode",{optimized:"LLMario optimized",native:"Model defaults"});
  reveal(mode,instructions(chatGroup,"instructions","System instructions for chat and web answers",4000),"optimized");
  number(chatGroup,"temperature","Temperature · 0 for consistency, up to 2 for variety",0,2,"any");
  number(chatGroup,"limit","Maximum reply tokens · includes thinking",1,131072);
  const web=section("Web answers","Filtering depends on the search provider. Tavily requires Provider default. Source cards stay available in both citation modes.");
  const levels={strict:"Strict",moderate:"Moderate",off:"Off"};
  choice(web,"webFilter","Web SafeSearch",{default:"Provider default",...levels});
  choice(web,"evidence","Answer using",{sources:"Sources only",background:"Sources and separately labeled background"});
  choice(web,"citations","Citations",{inline:"Inline numbers and source cards",cards:"Source cards only"});
  const images=section("Image search","Applies to SearXNG image searches. Engines may enforce their own limits. Enable Image tools separately in Settings.");
  choice(images,"imageFilter","Image SafeSearch",levels);
  const vision=section("Vision","Choose how the vision model describes images. Text inside pictures is always treated as untrusted.");
  const describe=choice(vision,"vision","Description guidance",{visible:"Visible details only",native:"Model defaults",custom:"My instructions"});
  reveal(describe,instructions(vision,"visionText","Vision instructions",2000),"custom");
  const gen=section("Image generation","Z-Image Turbo uses your prompt directly for standalone creations. Research & create uses a local design brief unless you select Exact. Leave the seed blank for variety.");
  const render=choice(gen,"generation","Prompt",{styled:"Use selected style",exact:"Exact · use my words",custom:"Add my own style"});
  reveal(render,instructions(gen,"generationText","Style to append",1000),"custom");
  number(gen,"steps","FLUX.2 Klein steps · 1 to 8",1,8);
  number(gen,"zSteps","Z-Image Turbo steps · 1 to 16",1,16);
  number(gen,"seed","Seed · 0 to 2147483647",0,2147483647);
  async function save(reset){
    const profile={};
    if(!reset)for(const [key,node] of Object.entries(inputs)){
      if(!node.validity.valid){
        node.closest("details").open=true;
        node.reportValidity();
        return;
      }
      profile[key]=node.type==="number"?(node.value===""?null:node.valueAsNumber):node.value;
    }
    await native("modelControls",{path,profile});
    profileIndicator(!reset && await native("profileActive",{path}));
    dialog.close();
    notice(reset?"LLMario defaults restored":"Model controls saved");
  }
  actions.append(btn("Restore defaults",()=>save(true),"btn ghost"),el("div","spacer"),btn("Save changes",()=>save(false),"btn primary"));
  modal("Advanced controls",intro,list,actions);
}
