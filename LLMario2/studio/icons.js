const paths = {
  code: "M7 6l-6 6 6 6m10-12 6 6-6 6M14 4l-4 16",
  spark: "M10 3Q9 12 2 13q7 1 8 9 1-8 8-9-7-1-8-10ZM19 2v6m-3-3h6",
  lines: "M4 5h16M4 10h16M4 15h16M4 20h10",
  book: "M12 6Q8 3 2 4v15q6-1 10 2 4-3 10-2V4q-6-1-10 2v15",
  palette: "M12 22a10 10 0 1 1 10-10c0 3-2 4-4 4h-3a2 2 0 0 0-1.7 3A2 2 0 0 1 12 22ZM7 12h.1M10 7.5h.1M15 8h.1M18 12h.1",
  plus: "M5 12h14M12 5v14",
  compass: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM16 8l-2.5 5.5L8 16l2.5-5.5Z",
  box: "M3 7l9-5 9 5v10l-9 5-9-5ZM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5",
  cpu: "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  laptop: "M4 16V5h16v11M2 17h20l-1 2H3Z",
  search: "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
  sliders: "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0ZM17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  disk: "M2 14l3-9h14l3 9v5H2ZM2 14h20m-4 2.5h.1m-4 0h.1",
  chat: "M21 11.5a9 9 0 0 1-13 8L3 21l1.5-5A9 9 0 1 1 21 11.5Z",
  folder: "M2 6V4h7l3 3h10v13H2Z",
};

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = `<path d="${paths[name]}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
  return svg;
}

const marks = {
  Google: '<path fill="#4285f4" d="M22 12.2q0-1-.2-2H12v4h5.7q-.5 2-2.1 3l3.3 2.6Q22 17 22 12.2"/> <path fill="#34a853" d="M19 19.8A10.3 10.3 0 0 1 2.7 16.6L6 14a6.3 6.3 0 0 0 9.6 3.2Z"/><path fill="#fbbc05" d="M2.7 16.6a10.3 10.3 0 0 1 0-9.2L6 10a6 6 0 0 0 0 4Z"/><path fill="#ea4335" d="M2.7 7.4A10.3 10.3 0 0 1 19 4.3l-3 3A6.4 6.4 0 0 0 6 10Z"/>',
  Alibaba: [0,120,240].map(a => `<path transform="rotate(${a} 12 12)" fill="#6956ed" d="M12 0l4 7h5l-2 3h-5l-2-4-3 5H5Z"/>`).join(""),
  Meta: '<path stroke="#087afa" stroke-width="2.6" fill="none" d="M12 10C7 2 2 6 2 15c0 5 4 5 7 0l5-8C19 2 22 12 22 15c0 5-4 5-7 0Z"/>',
  Microsoft: ["#f35325","#81bc06","#05a6f0","#ffba08"].map((color,i) => `<rect fill="${color}" x="${2+i%2*10.5}" y="${i<2?2:12.5}" width="9.5" height="9.5"/>`).join(""),
  OpenAI: Array.from({length:6}, (_,i) => `<path transform="rotate(${i*60} 12 12)" fill="none" stroke="currentColor" stroke-width="1.45" d="M9 13.8V7.5l6-3.4Q10-1 6 5.8"/>`).join(""),
  Mistral: '<path fill="#fa6715" d="M2 4h4v4h4v4h4V8h4V4h4v16h-4v-7h-4v4h-4v-4H6v7H2Z"/>',
};

function publisherMark(publisher = "") {
  const mark = document.createElement("span");
  mark.className = "publisher";
  const shape = marks[(publisher || "").split(" ")[0]];
  if (shape) mark.innerHTML = `<svg aria-hidden="true" viewBox="0 0 24 24">${shape}</svg>`;
  else mark.textContent = publisher?.[0] || "AI";
  return mark;
}
