// 📚 Models sidebar tab: quick links to LoRA Manager's model pages (checkpoints, LoRAs, embeddings, stats).
// Part of comfyui-ollama-prompter. Pages open in a new browser tab (same server, same login).
import { app } from "../../scripts/app.js";

const PAGES = [
  { path: "/checkpoints", icon: "🎨", title: "Checkpoints", text: "Every base model, with notes on what it's for and its best settings." },
  { path: "/loras", icon: "🧩", title: "LoRAs", text: "Characters, styles and concepts: previews, trigger words, notes." },
  { path: "/embeddings", icon: "🔤", title: "Embeddings", text: "lazypos, lazyneg, lazyhand and other text embeddings." },
  { path: "/statistics", icon: "📊", title: "Statistics", text: "How much each model is used, and disk space." },
];

function render(el) {
  el.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.style.cssText = "padding:12px;display:flex;flex-direction:column;gap:10px;font-family:inherit;";
  const h = document.createElement("div");
  h.innerHTML = "<b style='font-size:15px'>📚 My models</b><div style='opacity:.7;font-size:12px;margin-top:4px'>" +
    "Opens LoRA Manager in a new tab. Click a model there to read or edit its <b>Notes</b>.</div>";
  wrap.appendChild(h);
  for (const p of PAGES) {
    const a = document.createElement("a");
    a.href = p.path;
    a.target = "_blank";
    a.rel = "noopener";
    a.style.cssText = "display:flex;gap:10px;align-items:flex-start;padding:10px 12px;border-radius:8px;" +
      "text-decoration:none;color:inherit;background:var(--comfy-input-bg,#222);" +
      "border:1px solid var(--border-color,#444);border-top:2px solid #ff4fa3;";
    a.onmouseenter = () => (a.style.borderColor = "#ff4fa3");
    a.onmouseleave = () => { a.style.borderColor = "var(--border-color,#444)"; a.style.borderTopColor = "#ff4fa3"; };
    a.innerHTML = `<span style="font-size:22px;line-height:1">${p.icon}</span>` +
      `<span><b>${p.title}</b><br><span style="opacity:.75;font-size:12px">${p.text}</span></span>`;
    wrap.appendChild(a);
  }
  el.appendChild(wrap);
}

app.registerExtension({
  name: "ollama-prompter.modelLinks",
  async setup() {
    const em = app.extensionManager;
    if (em && typeof em.registerSidebarTab === "function") {
      em.registerSidebarTab({
        id: "my-model-library",
        icon: "pi pi-images",
        title: "Models",
        tooltip: "My models (LoRA Manager): checkpoints, LoRAs, embeddings",
        type: "custom",
        render,
      });
    }
  },
});
