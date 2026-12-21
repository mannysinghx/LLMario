let imageConfig={enabled:false}, imageCaps={}, photos=[], imageTool="auto";
const imageLabels={auto:"Automatic",find:"Find photos",vision:"Describe / OCR",create:"Create",edit:"Edit",cutout:"Remove background",combine:"Research & create"};
const artwork={style:"Natural",shape:"Square",quality:"Fast"};
async function zImageDetails(){
  if(windowsHost)return notice("Z-Image Turbo requires Apple silicon.");
  const {installed,folder}=await native("zImageStatus");
  const body=modal("Z-Image Turbo",el("strong",null,"Tongyi-MAI · Local text to image"),
    el("p",null,"Create an image from your description. Direct mode uses your words without a chat rewrite, style additions or an app content filter."),
    el("p","muted",installed?"Installed · 8-bit MLX":"Optional · 33 GB download and about 11 GB for the MLX copy"),
    el("p","path",folder));
  if(!installed){
    body.append(el("p",null,"On Apple silicon, run this command in the extracted Mac package and reopen LLMario2."),
      el("code",null,"python3.13 setup-images.py --z-image"));
  }else if(!imageConfig.enabled||!imageConfig.create){
    body.append(el("p","muted","Enable Image tools and Create & edit, then select Z-Image Turbo in chat."),
      btn("Open settings",settings,"btn primary"));
  }else{
    body.append(btn("Use Z-Image Turbo",async()=>{
      imageConfig=await native("mediaGenerator",{generator:"zimage"});
      imageCaps.zimage=true;
      dialog.close();showImages();
      if(loaded&&chat)navigate("chat");
      else navigate("installed");
      notice(loaded?"Z-Image Turbo selected":"Load a chat model, then choose Create.");
    },"btn primary"));
  }
}
function imageSettings(body){
  const group=el("div","image-options");
  body.classList.add("preferences");
  const checks={};
  for(let [k,title,desc] of [
    ["enabled","Image tools","Optional · Off by default. Models run only when needed."],
    ["find","Online image search","Uses SearXNG and public image hosts in Auto or Web Search."],
    ["vision","Vision & OCR","Describe screenshots and compare photos locally with Qwen3-VL."],
    ["create","Create & edit","Choose a local generator in chat. Edits use FLUX.2 Klein."]]){
    const input=checks[k]=el("input");input.type="checkbox";
    if(windowsHost && ["vision","create"].includes(k)){
      input.disabled=true;desc="Available on Apple silicon only.";
    }else input.checked=k==="enabled"?imageConfig.enabled:imageConfig[k]!==false;
    const row=el("label","radio-card"),copy=el("div");
    copy.append(el("strong",null,title),el("small",null,desc));
    row.append(input,copy);group.append(row);
  }
  const toggle=()=>{for(const n of [...group.children].slice(1))n.hidden=!checks.enabled.checked;};
  checks.enabled.onchange=toggle;toggle();
  body.append(group);
  return ()=>({generator:imageConfig.generator,...Object.fromEntries(Object.entries(checks).map(([k,n])=>[k,n.checked]))});
}
async function applyImages(config){
  if(!config.enabled&&!imageConfig.enabled)return;
  const {config:next,caps}=await native("mediaConfig",config);
  imageConfig=next;imageCaps=caps;
  if(next.enabled&&["vision","create"].some(k=>config[k]&&!next[k]))
    notice("Some models are missing. Run setup-images.py from the Mac package to install local image tools.");
  if(!next.enabled){
    for(const c of chats.values())for(const m of c.messages){delete m.gallery;delete m.photos;}
    if(chat)renderChat();
  }
  resetImages();
}
function resetImages(){photos=[];imageTool="auto";showImages();}
function showImages(){
  const bar=$("#images-bar");bar.replaceChildren();bar.hidden=!imageConfig.enabled;
  if(bar.hidden)return;
  const add=btn("＋ Photo",()=>$("#photo-file").click(),"btn small ghost");
  add.disabled=!!busy||photos.length>=3||!(imageConfig.create||imageConfig.vision);
  bar.append(add);
  const tools=el("select");tools.setAttribute("aria-label","Image tool");
  for(const [k,title] of Object.entries(imageLabels)){
    const allowed={auto:true,find:imageConfig.find,vision:imageConfig.vision,create:imageConfig.create,
      edit:imageConfig.create&&imageCaps.edit,cutout:imageConfig.create&&imageCaps.cutout,
      combine:imageConfig.find&&imageConfig.vision&&imageConfig.create}[k];
    if(allowed)tools.add(new Option(title,k));
  }
  tools.value=imageTool;tools.disabled=!!busy;
  tools.onchange=()=>{imageTool=tools.value;showImages();$("#input").focus();};
  bar.append(tools);
  const direct=imageConfig.generator==="zimage" && imageTool!=="edit";
  if(imageConfig.create&&["auto","create","combine"].includes(imageTool)&&!photos.length){
    const picker=el("select");
    picker.setAttribute("aria-label","Image generator");
    for(const [key,label] of [["flux","FLUX.2 Klein"],["zimage","Z-Image Turbo · Direct"]]){
      const option=new Option(label+(imageCaps[key]?"":" · Not installed"),key);
      option.disabled=!imageCaps[key];picker.add(option);
    }
    picker.value=imageConfig.generator||"flux";
    picker.title=direct?"Local text to image. Create sends your words unchanged.":"Local image generation with optional styles.";
    picker.disabled=!!busy;
    picker.onchange=async()=>{
      picker.disabled=true;
      try {imageConfig=await native("mediaGenerator",{generator:picker.value});}
      catch(e){notice(e.message);}
      finally {showImages();}
    };
    bar.append(picker);
  }
  if(imageTool==="edit")bar.append(el("small","muted","FLUX.2 Klein"));
  if(["create","edit","combine"].includes(imageTool)){
    for(const [k,values] of Object.entries({style:["Natural","Photo","Watercolor","Illustration","3D"],shape:["Square","Landscape","Portrait"],quality:["Fast","Detailed"]})){
      if(direct&&k==="style")continue;
      const input=el("select");input.setAttribute("aria-label","Image "+k);
      for(const v of values)input.add(new Option(v,v));
      input.value=artwork[k];input.disabled=!!busy;input.onchange=()=>artwork[k]=input.value;bar.append(input);
    }
  }
  for(const p of photos){
    const b=btn("",()=>{photos=photos.filter(x=>x!==p);showImages();},"photo-chip");
    b.disabled=!!busy;b.title="Remove photo";b.setAttribute("aria-label","Remove photo");
    b.append(picture(p),el("span",null,"×"));bar.append(b);
  }
  if(direct&&imageTool==="create")bar.append(el("small","muted","Your prompt goes straight to the local model."));
  if(direct&&imageTool==="combine")bar.append(el("small","muted","Use Create for a direct, offline prompt."));
  if(!photos.length&&imageTool==="auto")bar.append(el("small","muted",[
    (imageConfig.vision||imageConfig.create)&&"Drop or paste a photo",
    imageConfig.find&&"Auto can search online via SearXNG"].filter(Boolean).join(" · ")));
  if(["find","combine"].includes(imageTool)&&(!chat?.mode||chat.mode==="local"))
    bar.append(el("small","muted","Choose Auto or Web Search to go online."));
}
function picture(p){
  const img=el("img");img.src=p.preview;img.alt=p.title;return img;
}
function reusePhoto(p,tool){
  if(busy||!imageConfig.enabled)return;
  if(photos.length>=3&&!photos.includes(p))return notice("Up to three photos per message.");
  if(!photos.includes(p))photos.push(p);
  imageTool=tool;showImages();$("#input").focus();
}
async function importPhotos(files){
  if(!imageConfig.enabled||busy)return;
  for(const f of files){
    if(photos.length>=3)return notice("Up to three photos per message.");
    if(!["image/png","image/jpeg","image/webp"].includes(f.type)||f.size>16000000)return notice("Use JPEG, PNG or WebP under 16 MB.");
    const encoded=await new Promise((resolve,reject)=>{
      const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(",")[1]);reader.onerror=reject;reader.readAsDataURL(f);
    });
    const p=await native("mediaImport",{encoded});
    if(!busy)reusePhoto(p,["find","create","combine"].includes(imageTool)?"auto":imageTool);
  }
}
function setupImages(){
  const file=$("#photo-file");
  file.onchange=()=>{const items=[...file.files];file.value="";importPhotos(items);};
  const area=$(".main");
  area.ondragover=e=>{if(e.dataTransfer.types.includes("Files"))e.preventDefault();};
  area.ondrop=e=>{e.preventDefault();if(imageConfig.enabled)importPhotos(e.dataTransfer.files);else notice("Enable Image tools in Settings first.");};
  $("#input").onpaste=e=>{if(e.clipboardData.files.length&&imageConfig.enabled){e.preventDefault();importPhotos(e.clipboardData.files);}};
}
function gallery(m,body){
  if(m.stats?.includes("Qwen3-VL"))body.append(el("small","muted","Check names, locations and transcribed text against the original."));
  if(!m.gallery?.length)return;
  const grid=el("div","image-grid");
  for(const p of m.gallery){
    const tile=el("div","image-tile"+(p.saved?" created":""));
    const zoom=btn("",()=>modal(p.title,picture(p),btn("Close",()=>dialog.close(),"btn")),"image-zoom");
    zoom.append(picture(p));zoom.title=p.title;
    const actions=el("div","image-actions");
    if(p.saved)actions.append(btn("Show in Finder",()=>native("mediaReveal",{id:p.id}),"btn small ghost"));
    if(p.sourceId)actions.append(btn(new URL(p.url).hostname.replace(/^www\./,"")+" ↗",()=>openSource({id:p.sourceId}),"btn small ghost"));
    if(imageConfig.vision)actions.append(btn("Describe",()=>reusePhoto(p,"vision"),"btn small ghost"));
    if(imageConfig.create&&imageCaps.edit)actions.append(btn("Edit",()=>reusePhoto(p,"edit"),"btn small ghost"));
    if(p.caption){
      tile.classList.add("reference-photo");
      tile.append(el("strong","photo-caption",p.caption));
    }
    if(p.saved&&m.gallery.length>1)tile.append(el("strong","photo-caption","Generated concept · "+p.generator));
    tile.append(zoom,actions);grid.append(tile);
  }
  body.append(grid);
}
