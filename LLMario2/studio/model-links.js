"use strict";
// Keep pasted URLs out of the public search query. Resolve Hub links via
// repository metadata so checksums and complete shard sets remain available.
function modelLink(text){
  if(/^[\w.-]+\/[\w.-]+$/.test(text))return {repo:text};
  if(!/^[a-z][\w+.-]*:|^\/\//i.test(text))return null;
  const url=new URL(text);
  if(url.protocol!=="https:"||url.username||url.password||url.hash)
    throw new Error("Use a public HTTPS link without credentials or a fragment.");
  if(!["huggingface.co","www.huggingface.co","hf.co"].includes(url.host))
    return {url:text};
  const [owner,name,kind,revision,...path]=url.pathname.slice(1).replace(/\/$/,"").split("/");
  const repo=owner+"/"+name;
  if(owner&&name&&!kind)return {repo};
  if(owner&&name&&/^(main|[a-f0-9]{40,64})$/.test(revision||"")){
    if(kind==="tree"&&!path.length)return {repo,revision};
    if(["resolve","blob"].includes(kind)&&path.length){
      const file=decodeURIComponent(path.join("/"));
      if(/\.gguf$/i.test(file))return {repo,revision,file};
    }
  }
  throw new Error("Paste a public Hugging Face repository or GGUF file link on main or a specific commit.");
}
