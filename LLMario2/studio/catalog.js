// Short task examples for the built-in catalog. Keep the publisher's full notes in Details.
const summaries = {
  "qwen4-35b-a3b": "Plan a complex project, review code or work through a problem in several steps.",
  "qwen3.8-27b": "Compare research notes, review code and break a big task into smaller steps.",
  "qwen3.8-flash-next": "An experimental model for trying questions about long passages of text.",
  "qwen3.6-35b-a3b": "A larger assistant for detailed questions, programming and multi-step plans.",
  "qwen3.6-27b": "Draft longer pieces of writing and get help with code or detailed questions.",
  "qwen3.5-2b": "Rewrite messages, sort text into categories and handle short conversations.",
  "qwen3.5-0.8b": "A tiny download for testing simple prompts on computers with little memory.",
  "qwen3-1.7b": "A good first model for trying local chat and getting short answers quickly.",
  "gemma-4-31b": "Polish detailed writing, reason through a problem or explain code in different languages.",
  "gemma-4-26b-a4b": "Compare long texts and ask follow-up questions about specific details.",
  "gpt-oss-120b": "Tackle complex math and programming questions on computers with lots of memory.",
  "glm-4.7-flash": "Get step-by-step explanations of math problems and scientific concepts.",
  "nemotron-3.5-lightning-30b-a3b": "Find details in lengthy reports and summarize long conversations.",
  "mistral-small-3.2-24b": "Follow detailed instructions, organize notes or draft a response in a specific format.",
  "llama3.2-1b": "A very small assistant for quick edits and simple questions.",
  "granite-4.2-8b": "Answer questions about supplied text and turn business notes into structured reports.",
  "granite-4.2-3b": "Extract fields from text and organize short records into lists or tables.",
  "lfm2.5-8b-a1b": "A fast laptop assistant for planning tasks and following multi-step instructions.",
  "lfm2.5-2.6b": "Follow short instructions and turn plain text into organized information.",
  "lfm2.5-1.2b": "Get short replies quickly with a small download and low memory use.",
  "ornith-1.5-9b": "Practice problem solving and ask for explanations of individual steps.",
  "ornith-1.5-35b-a3b": "Work through harder problems and plan tasks with several dependent steps.",
  "olmo-3-7b": "Explore how AI responds with a model whose training data and code are public.",
  "smollm3-3b": "A small assistant for thinking through questions about longer passages.",
  "gemma-4-e4b": "Draft emails, summarize notes and get clear answers to everyday questions.",
  "gemma-4-e2b": "A compact helper for quick questions and short messages on smaller computers.",
  "gemma-4-12b": "Turn long notes into a summary, polish a draft or explain a tricky topic.",
  "qwen3.5-4b": "A lightweight assistant for writing, translating text and solving simple coding problems.",
  "qwen3.5-9b": "Write and debug code, work through math problems or translate between languages.",
  "qwen3-8b": "Switch between everyday conversation and step-by-step help with math or code.",
  "llama3.2-3b": "Get quick answers, rewrite short passages and brainstorm ideas with a small download.",
  "llama3.1-8b": "Brainstorm ideas, draft messages and summarize documents in several languages.",
  "gpt-oss-20b": "Break complex questions into steps, compare options and check your reasoning.",
  "phi-4-mini": "A small model for practicing math, learning to code and answering questions.",
  "phi-4": "Work through math and science questions or get help with programming.",
  "ministral-3-14b": "Write in different languages, follow detailed instructions and get help with code.",
};

function summary(c) {
  if (summaries[c.family]) return summaries[c.family];
  if (/coder|devstral/.test(c.family)) return "Explain unfamiliar code, track down bugs and suggest changes across a project.";
  if (c.tasks.includes("small")) return "A compact model for quick questions, short summaries and everyday writing.";
  if (c.tasks.includes("agents")) return "Plan multi-step tasks, analyze information and get help writing and reviewing code.";
  if (c.tasks.includes("reasoning")) return "Work through complex questions, explain a solution and compare possible answers.";
  if (c.tasks.includes("multilingual")) return "Translate passages, rewrite messages and chat in different languages.";
  return "Ask questions, summarize text and turn rough notes into a clear first draft.";
}

const starters = ["gemma-4-e4b", "qwen3.5-4b", "llama3.2-3b", "gpt-oss-20b", "phi-4-mini", "ministral-3-14b"];
function rank(c) {
  const i = starters.indexOf(c.family);
  return (c.fits ? 0 : 100) + (i < 0 ? starters.length : i);
}

function matches(catalog, filters, labels) {
  const words = filters.query.toLowerCase().trim().split(/\s+/);
  return catalog.filter(c => {
    if (filters.task && !c.tasks.includes(filters.task)) return false;
    if (filters.fits && !c.fits) return false;
    const hay = [c.name, c.family, c.publisher, c.description, summary(c), c.released,
      ...c.tasks, ...c.tasks.map(t => labels[t]), c.repo, c.file].join(" ").toLowerCase();
    return words.every(w => hay.includes(w));
  }).sort((a,b) => {
    switch (filters.order) {
      case "size": return a.approxBytes - b.approxBytes;
      case "name": return a.name.localeCompare(b.name);
      case "date": return (b.released || "").localeCompare(a.released || "");
      default: return rank(a) - rank(b) || a.approxBytes - b.approxBytes;
    }
  });
}
