// Pinned CSV sources are linked below the chart. Pairs are tokens/s and request ms.
(() => {
const samples = {
  "Qwen3.5-9B-Q4_K_M": {"host": "AMD EPYC 7452", "threads": 10, "gpu": [[140.8184, 1050.228], [141.5597, 1012.269], [142.2847, 1006.992], [140.1514, 1050.777], [142.6667, 1003.93], [142.6078, 999.112]], "cpu": [[11.8884, 11598.231], [11.9357, 11719.308], [12.2271, 11304.281], [11.8575, 11641.472], [11.8157, 11876.13], [11.8773, 11628.038]], "layers": 33},
  "Qwen3.5-0.8B-Q4_0": {"host": "AMD EPYC 7B13", "threads": 12, "gpu": [[533.6025, 277.556], [546.1559, 272.352], [540.3517, 273.654], [539.3157, 274.81], [552.4806, 267.236], [552.1701, 266.83]], "cpu": [[84.0275, 1610.967], [81.9536, 1655.355], [83.6311, 1618.523], [87.7802, 1548.079], [84.8518, 1604.744], [84.6843, 1601.339]], "layers": 25},
  "Qwen3.5-27B-Q4_K_M": {"host": "AMD Ryzen Threadripper PRO 3955WX", "threads": 6, "gpu": [[50.8658, 2699.738], [50.8802, 2664.792], [50.8211, 2662.819], [50.4645, 2721.705], [50.8787, 2663.806], [50.3921, 2684.806]], "cpu": [[3.0559, 45530.784], [3.1606, 44143.004], [2.9317, 47618.962], [3.2644, 42840.752], [3.0381, 45890.087], [3.2802, 42583.235]], "layers": 65},
  "Qwen3.5-35B-A3B-Q4_K_M": {"host": "AMD Ryzen Threadripper PRO 3955WX", "threads": 6, "gpu": [[193.9769, 772.745], [194.1739, 727.59], [194.7975, 726.893], [193.4417, 773.439], [194.7645, 728.085], [195.6126, 722.302]], "cpu": [[18.0297, 7738.725], [17.9562, 7776.104], [18.0341, 7716.744], [17.5388, 7949.776], [17.8326, 7821.935], [18.1277, 7675.1]], "layers": 41},
  "Qwen4-35B-A3B": {"host": "Xeon Platinum 8452Y", "threads": 12, "gpu": [[156.04123, 17480.745], [156.87774, 959.031], [156.37675, 952.412]], "cpu": [[17.38008, 8546.693], [18.31472, 8060.255], [18.46881, 7791.601]], "layers": 42},
  "GLM-4.5-Air": {"host": "Xeon Platinum 8452Y", "threads": 12, "gpu": [[113.13167, 1267.532], [113.00193, 32269.087], [111.91364, 1235.515]], "cpu": [[6.45526, 21586.09], [6.61461, 21310.747], [7.06789, 19484.717]], "layers": 48},
  "DeepSeek-R1-Distill-Llama-70B": {"host": "Xeon Platinum 8452Y", "threads": 12, "gpu": [[30.07297, 4368.009], [30.1558, 48988.811], [29.97256, 4376.22]], "cpu": [[1.56246, 84193.044], [1.84752, 71377.381], [1.41538, 92789.347]], "layers": 81},
  "Kimi-K2-Instruct": {"host": "Xeon Platinum 8470", "threads": 12, "gpu": [[61.09543, 2313.539], [61.06104, 2322.602], [60.82289, 2333.564]], "cpu": [], "layers": 62},
};

const families = {
  rtx: [
    ["Qwen3.5-0.8B-Q4_0", "Qwen3.5 0.8B", "Q4_0"],
    ["Qwen3.5-9B-Q4_K_M", "Qwen3.5 9B", "Q4_K_M"],
    ["Qwen3.5-27B-Q4_K_M", "Qwen3.5 27B", "Q4_K_M"],
    ["Qwen3.5-35B-A3B-Q4_K_M", "Qwen3.5 35B-A3B", "Q4_K_M"]
  ],
  h100: [
    ["Qwen4-35B-A3B", "Qwen4 35B-A3B", "UD-Q4_K_M"],
    ["GLM-4.5-Air", "GLM 4.5 Air", "Q4_K_M"],
    ["DeepSeek-R1-Distill-Llama-70B", "DeepSeek R1 Distill Llama 70B", "Q4_K_M"],
    ["Kimi-K2-Instruct", "Kimi K2 Instruct", "UD-TQ1_0"]
  ]
};

const board = document.querySelector(".bench-board");
let family = "rtx";
let metric = "rate";

function median(values) {
  const sorted = [...values].sort((a,b) => a-b);
  const i = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[i] : (sorted[i-1] + sorted[i]) / 2;
}

function renderBenchmarks() {
  const chart = board.querySelector(".bench-chart");
  const expanded = new Set([...chart.querySelectorAll("details[open]")].map(row => row.id));
  const speed = metric === "rate";
  const rtx = family === "rtx";
  const unit = speed ? "tokens/s" : "seconds";
  const format = value => value.toFixed(speed ? 2 : 3);
  const rows = families[family].map(([id, label, quant]) => {
    const data = samples[id];
    const series = values => values.map(pair => speed ? pair[0] : pair[1] / 1000);
    const gpu = series(data.gpu), cpu = series(data.cpu);
    const g = median(gpu), c = cpu.length ? median(cpu) : null;
    const ratio = c === null ? null : speed ? g / c : c / g;
    const card = rtx ? "RTX 4090" : id === "Kimi-K2-Instruct" ? "3 × H100 SXM" : "H100 NVL";
    return {id,label,quant,data,gpu,cpu,g,c,ratio,card};
  });
  const step = speed ? 50 : 5;
  const max = Math.ceil(Math.max(...rows.flatMap(row => [row.g, row.c])) / (step*4)) * step*4;
  const title = speed ? "Median decode speed" : "Median time for 128 tokens";
  board.querySelector(".bench-intro").innerHTML = `
    <h3>${title}</h3><span>${unit} · ${speed ? "Higher" : "Lower"} is better</span>
    <span class="bench-key"><b class="gpu-label">GPU</b><b class="cpu-label">CPU</b></span>`;
  board.querySelector(".bench-scale").innerHTML = [0,1,2,3,4].map(i => `<span>${i*max/4}</span>`).join("");
  chart.innerHTML = rows.map(({id,label,quant,data,gpu,cpu,g,c,ratio,card}) => {
    const bar = (v,y,color) => `<rect x="0" y="${y}" width="${100*v/max}%" height="10" rx="3" fill="${color}"/>`;
    return `<details id="test-${id}" ${expanded.has("test-"+id) ? "open" : ""}>
      <summary>
        <span class="bench-model">${label}<small>${quant} · ${card}</small></span>
        <svg width="100%" height="26" aria-hidden="true">
          ${bar(g,1,"#62e5cd")}${c === null ? "" : bar(c,15,"#ffbd7c")}
        </svg>
        <span class="bench-value gpu-label"><span>GPU </span>${format(g)}</span>
        <span class="bench-value cpu-label"><span>CPU </span>${c === null ? "N/A" : format(c)}</span>
        <span class="bench-ratio">${ratio === null ? "GPU only" : ratio.toFixed(2)+"×<span> speedup</span>"}</span>
      </summary>
      <div class="bench-data">
        <div>${data.host} · ${data.threads} threads · ${data.layers} layers on GPU</div>
        <table><caption>Individual requests in ${unit}</caption>
        <thead><tr><th scope="col">Request</th><th scope="col">GPU</th><th scope="col">CPU</th></tr></thead>
        <tbody>${gpu.map((v,i) => `<tr><th scope="row">${i+1}</th><td>${format(v)}</td><td>${cpu.length ? format(cpu[i]) : "N/A"}</td></tr>`).join("")}</tbody></table>
        ${cpu.length ? "" : "The CPU worker failed to start. Kimi used a heavily compressed 243.6 GB model."}
      </div>
    </details>`;
  }).join("");
  board.querySelector(".bench-context").textContent = rtx
    ? "Six streamed replies per device and model. The CPU varies by host. Select a row for hardware and timings."
    : "Three requests per device, including reasoning tokens. GPU request times peaked at 17.48 s for Qwen4, 32.27 s for GLM and 48.99 s for DeepSeek. Kimi’s CPU test failed to start.";
}

board.querySelectorAll("button").forEach(button => {
  button.addEventListener("click", () => {
    if (button.dataset.gpu) family = button.dataset.gpu;
    else metric = button.dataset.metric;
    button.parentElement.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === button));
    renderBenchmarks();
  });
});
renderBenchmarks();
board.hidden = false;
})();
