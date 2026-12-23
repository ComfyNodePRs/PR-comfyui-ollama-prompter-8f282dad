// 🧩 LoRA tools (2026-12-14), part of comfyui-ollama-prompter:
//  - 🤖 AI LoRA Picker node buttons: "🎲 New LoRAs, same prompt", "✨ Surprise LoRAs", "🧩 LoRA guide"
//  - after a run with a picker finishes, a small bar (bottom right) offers the same re-rolls for that exact run
//  - sidebar tab "LoRAs": every LoRA you own with its trigger words (copy), what it does, Civitai link,
//    and "💡 Ask AI" which suggests LoRAs + trigger words + a prompt for an idea.
// Re-roll = re-queue the finished run (from /history) with only the picker's seed/mode changed, so the prompt
// and the image seed stay the same and you see what the LoRAs change.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PICKER = "OllamaLoraPicker";
const MODES = { same: null, surprise: "surprise me (random)" };
const PINK = "#ff4fa3";

function toast(msg, ok = true) {
  const t = document.createElement("div");
  t.textContent = msg;
  t.style.cssText = `position:fixed;left:50%;top:18px;transform:translateX(-50%);z-index:10001;padding:8px 14px;
    border-radius:8px;background:${ok ? "#1f2a1f" : "#3a1f1f"};color:#fff;border:1px solid ${ok ? "#4caf50" : "#e57373"};
    font:13px sans-serif;box-shadow:0 4px 16px #0008`;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}

async function historyEntry(promptId) {
  if (promptId) {
    const r = await (await api.fetchApi(`/history/${promptId}`)).json();
    return r[promptId];
  }
  const h = await (await api.fetchApi("/history?max_items=40")).json();
  const wfId = app.graph?.id;
  const ents = Object.values(h).filter((e) => Object.values(e.prompt[2]).some((n) => n.class_type === PICKER));
  ents.sort((a, b) => b.prompt[0] - a.prompt[0]);
  return ents.find((e) => e.prompt[3]?.extra_pnginfo?.workflow?.id === wfId) || ents[0];
}

async function reroll(kind, promptId) {
  try {
    const e = await historyEntry(promptId);
    if (!e) return toast("Run the workflow once first, then re-roll.", false);
    const prompt = structuredClone(e.prompt[2]);
    let n = 0;
    for (const node of Object.values(prompt)) {
      if (node.class_type !== PICKER) continue;
      node.inputs.enabled = true;
      node.inputs.seed = Math.floor(Math.random() * 2 ** 31);
      if (MODES[kind]) node.inputs.mode = MODES[kind];
      n++;
    }
    if (!n) return toast("That run has no 🤖 AI LoRA Picker.", false);
    const body = { prompt, client_id: api.clientId, extra_data: e.prompt[3] || {} };
    const r = await api.fetchApi("/prompt", { method: "POST", body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.text()).slice(0, 200));
    toast(kind === "surprise" ? "✨ Queued: same prompt, random LoRAs" : "🎲 Queued: same prompt, new LoRA picks");
  } catch (err) {
    toast("Re-roll failed: " + err.message, false);
  }
}

function openGuide() {
  const em = app.extensionManager;
  try { em?.sidebarTab?.toggleSidebarTab?.("lora-guide"); } catch { /* older frontends */ }
}

// ---------- floating bar after a picker run finishes ----------
let bar;
function showBar(promptId) {
  bar?.remove();
  bar = document.createElement("div");
  bar.style.cssText = `position:fixed;right:18px;bottom:18px;z-index:10000;display:flex;gap:6px;align-items:center;
    padding:8px 10px;border-radius:10px;background:var(--comfy-menu-bg,#222);border:1px solid ${PINK};
    box-shadow:0 4px 18px #0009;font:13px sans-serif;color:var(--fg-color,#eee)`;
  const b = (label, fn, title) => {
    const x = document.createElement("button");
    x.textContent = label; x.title = title || "";
    x.style.cssText = `cursor:pointer;padding:5px 9px;border-radius:7px;border:1px solid #555;
      background:var(--comfy-input-bg,#333);color:inherit;font:inherit`;
    x.onclick = fn; bar.appendChild(x); return x;
  };
  const lab = document.createElement("span"); lab.textContent = "Image done ·"; lab.style.opacity = ".7";
  bar.appendChild(lab);
  b("🎲 New LoRAs", () => reroll("same", promptId), "Same prompt and image seed, the AI picks LoRAs again");
  b("✨ Surprise LoRAs", () => reroll("surprise", promptId), "Same prompt, random LoRAs from your library");
  b("🧩 Guide", openGuide, "See all your LoRAs and trigger words");
  b("✕", () => bar.remove(), "Hide");
  document.body.appendChild(bar);
  clearTimeout(showBar.t);
  showBar.t = setTimeout(() => bar?.remove(), 180000);
}

api.addEventListener("execution_success", async (ev) => {
  const id = ev.detail?.prompt_id;
  if (!id) return;
  try {
    const e = await historyEntry(id);
    const hasPicker = e && Object.values(e.prompt[2]).some((n) => n.class_type === PICKER && n.inputs.enabled !== false);
    const hasImage = e && Object.values(e.outputs || {}).some((o) => (o.images || []).some((i) => i.type === "output"));
    if (hasPicker && hasImage) showBar(id);
  } catch { /* ignore */ }
});

// ---------- ➕ Add a LoRA to the open workflow ----------
function allNodes() {
  const out = [...(app.graph?.nodes || [])];
  const subs = app.graph?.subgraphs;
  if (subs) for (const sg of subs.values ? subs.values() : Object.values(subs)) out.push(...(sg.nodes || []));
  return out;
}
const wget = (n, name) => (n.widgets || []).find((w) => w.name === name);
const BASE_KEYS = { "Krea 2": "krea", "Illustrious / NoobAI (anime SDXL)": "illustrious", "Pony": "pony",
  "SDXL (realism etc.)": "sdxl", "SD 1.5": "sd 1.5", "MiniMax H3 (video)": "minimax" };

function addLora(x, strength, triggers) {
  const nodes = allNodes();
  const str = Number(strength ?? (x.kind === "style" ? 0.6 : x.kind === "slider" ? 1.0 : 0.8));
  const trig = triggers ?? (x.use_triggers || x.triggers || []).slice(0, 1);
  // 1) 🤖 AI LoRA Picker -> its "my_loras" box (prefer a picker set to this LoRA's base)
  const pickers = nodes.filter((n) => (n.comfyClass || n.type) === PICKER && wget(n, "my_loras") && n.mode !== 4 && n.mode !== 2);
  if (pickers.length) {
    const p = pickers.find((n) => wget(n, "lora_base")?.value === x.base) || pickers[0];
    const w = wget(p, "my_loras");
    const lines = (w.value || "").split("\n").filter((l) => l.trim() && !l.trim().startsWith(x.file + " "));
    lines.push(`${x.file} @ ${str}` + (trig.length ? ` [${trig.join("; ")}]` : ""));
    w.value = lines.join("\n");
    w.callback?.(w.value);
    const en = wget(p, "enabled"); if (en && !en.value) en.value = true;
    p.setDirtyCanvas?.(true, true);
    return `➕ ${x.name} → AI LoRA Picker (my_loras)`;
  }
  // 2) rgthree Power Lora Loader -> new row
  const pl = nodes.find((n) => (n.comfyClass || n.type) === "Power Lora Loader (rgthree)" && n.addNewLoraWidget);
  if (pl) {
    const w = pl.addNewLoraWidget(x.file);
    w.value = { ...w.value, on: true, lora: x.file, strength: str };
    pl.setSize?.([pl.size[0], pl.computeSize()[1]]);
    pl.setDirtyCanvas?.(true, true);
    return `➕ ${x.name} → Power Lora Loader` + (trig.length ? ` (add to your prompt: ${trig.join(", ")})` : "");
  }
  // 3) LoRA Manager loader -> <lora:name:strength> in its text box
  const lm = nodes.find((n) => (n.comfyClass || n.type) === "Lora Loader (LoraManager)");
  if (lm) {
    const w = (lm.widgets || []).find((w) => typeof w.value === "string");
    const tag = `<lora:${x.file.split("/").pop().replace(/\.safetensors$/, "")}:${str}>`;
    if (w) { w.value = ((w.value || "").trim() + " " + tag).trim(); w.callback?.(w.value); }
    lm.setDirtyCanvas?.(true, true);
    return `➕ ${x.name} → LoRA Manager loader` + (trig.length ? ` (add to your prompt: ${trig.join(", ")})` : "");
  }
  throw new Error("This workflow has no AI LoRA Picker or LoRA loader to add to.");
}

function addBtn(x, strength, triggers) {
  const b = document.createElement("button");
  b.textContent = "➕ Add";
  b.title = "Add to the open workflow (AI LoRA Picker's my_loras, or a LoRA loader)";
  b.style.cssText = `cursor:pointer;font-size:12px;padding:2px 9px;border-radius:6px;border:1px solid ${PINK};background:#2a1a24;color:#fff`;
  b.onclick = (e) => {
    e.stopPropagation();
    try { toast(addLora(x, strength, triggers)); b.textContent = "✓ Added"; }
    catch (err) { toast(err.message, false); }
  };
  return b;
}

// ---------- sidebar: LoRA guide ----------
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const KIND = { style: "🎨 style", character: "🧍 character", slider: "🎚 slider", concept: "✨ concept" };

function copyBtn(text, label = "copy") {
  const b = document.createElement("button");
  b.textContent = label;
  b.style.cssText = "cursor:pointer;font-size:11px;padding:1px 6px;border-radius:5px;border:1px solid #555;background:#333;color:#eee;margin-left:4px";
  b.onclick = async (e) => { e.stopPropagation(); await navigator.clipboard.writeText(text); b.textContent = "copied"; setTimeout(() => (b.textContent = label), 1200); };
  return b;
}

function card(x, extra) {
  const c = document.createElement("div");
  c.style.cssText = `padding:8px 10px;border-radius:8px;background:var(--comfy-input-bg,#222);border:1px solid var(--border-color,#444);border-left:3px solid ${PINK}`;
  c.innerHTML = `<div style="display:flex;justify-content:space-between;gap:6px"><b>${esc(x.name)}</b>
      <span style="opacity:.7;font-size:11px;white-space:nowrap">${KIND[x.kind] || ""}${x.explicit ? " · 🔞" : ""}</span></div>
    <div style="opacity:.6;font-size:11px;word-break:break-all">${esc(x.base)} · ${esc(x.file)}</div>` +
    (extra ? `<div style="margin-top:4px;font-size:12px">${extra}</div>` : "") +
    (x.about ? `<div style="opacity:.8;font-size:12px;margin-top:4px;max-height:3.6em;overflow:hidden">${esc(x.about)}</div>` : "");
  const tr = document.createElement("div");
  tr.style.cssText = "margin-top:5px;font-size:12px";
  const trig = x.use_triggers || x.triggers || [];
  if (trig.length) {
    tr.innerHTML = "<span style='opacity:.7'>Trigger words:</span> ";
    for (const t of trig) {
      const s = document.createElement("div");
      s.style.cssText = "margin:2px 0;font-family:monospace;font-size:11px;background:#111;padding:2px 5px;border-radius:4px";
      s.textContent = t; s.appendChild(copyBtn(t)); tr.appendChild(s);
    }
  } else tr.innerHTML = "<span style='opacity:.7'>No trigger word needed: it works as soon as it's loaded.</span>";
  c.appendChild(tr);
  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:8px;align-items:center;margin-top:6px";
  row.appendChild(addBtn(x, x.strength, x.use_triggers));
  c.appendChild(row);
  if (x.url) {
    const a = document.createElement("a");
    a.href = x.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = "Civitai page ↗";
    a.style.cssText = `font-size:11px;color:${PINK}`; row.appendChild(a);
  }
  return c;
}

async function renderGuide(el) {
  el.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.style.cssText = "padding:10px;display:flex;flex-direction:column;gap:8px;font-family:inherit;height:100%;overflow:auto;box-sizing:border-box";
  wrap.innerHTML = `<b style="font-size:15px">🧩 My LoRAs</b>
    <div style="opacity:.7;font-size:12px">Trigger words, what each one does, and AI help choosing.
    On the 🤖 AI LoRA Picker: <b>mode</b> = match / surprise, and 🎲 buttons re-roll after an image.</div>`;
  el.appendChild(wrap);
  let data;
  try { data = await (await api.fetchApi("/ollama_prompter/lora_guide")).json(); }
  catch (e) { wrap.append("Couldn't load the list: " + e.message); return; }
  const loras = data.loras;
  const bases = [...new Set(loras.map((x) => x.base))].sort();

  const sel = document.createElement("select");
  sel.innerHTML = `<option value="">All bases (${loras.length})</option>` +
    bases.map((b) => `<option>${esc(b)}</option>`).join("");
  const q = document.createElement("input");
  q.placeholder = "Search name, trigger, tag…";
  for (const x of [sel, q]) x.style.cssText = "padding:6px;border-radius:6px;border:1px solid #555;background:#1b1b1b;color:#eee;width:100%;box-sizing:border-box";

  // 💡 Ask AI
  const ask = document.createElement("div");
  ask.style.cssText = `padding:8px;border-radius:8px;border:1px dashed ${PINK};display:flex;flex-direction:column;gap:6px`;
  ask.innerHTML = `<b>💡 Ask AI which LoRAs</b><span style="opacity:.7;font-size:12px">Describe the image; uses the base picked above.</span>`;
  const idea = document.createElement("textarea");
  idea.rows = 3; idea.placeholder = "e.g. moody street photo of a woman in a red raincoat at night";
  idea.style.cssText = "padding:6px;border-radius:6px;border:1px solid #555;background:#1b1b1b;color:#eee;resize:vertical";
  const go = document.createElement("button");
  go.textContent = "Suggest LoRAs";
  go.style.cssText = `cursor:pointer;padding:6px;border-radius:6px;border:1px solid ${PINK};background:#2a1a24;color:#fff`;
  const res = document.createElement("div");
  res.style.cssText = "display:flex;flex-direction:column;gap:6px";
  go.onclick = async () => {
    go.disabled = true; go.textContent = "Thinking… (~15 s)"; res.innerHTML = "";
    try {
      const r = await (await api.fetchApi("/ollama_prompter/lora_suggest", { method: "POST",
        body: JSON.stringify({ idea: idea.value, base: sel.value }) })).json();
      if (r.error) res.textContent = r.error;
      else {
        if (!r.loras.length) res.textContent = "The AI found nothing that fits; try another base or idea.";
        if (r.loras.length) {
          const all = document.createElement("button");
          all.textContent = `➕ Add all ${r.loras.length}`;
          all.style.cssText = `cursor:pointer;padding:6px;border-radius:6px;border:1px solid ${PINK};background:${PINK};color:#000;font-weight:bold`;
          all.onclick = () => {
            try { for (const x of r.loras) addLora(x, x.strength, x.use_triggers); toast(`➕ Added ${r.loras.length} LoRAs`); all.textContent = "✓ Added all"; }
            catch (err) { toast(err.message, false); }
          };
          res.appendChild(all);
        }
        for (const x of r.loras) res.appendChild(card(x, `<b>@ ${x.strength}</b> — ${esc(x.why)}`));
        if (r.prompt) {
          const p = document.createElement("div");
          p.style.cssText = "font-size:12px;background:#111;padding:6px;border-radius:6px";
          p.innerHTML = "<b>Prompt idea:</b> " + esc(r.prompt);
          p.appendChild(copyBtn(r.prompt, "copy prompt")); res.appendChild(p);
        }
      }
    } catch (e) { res.textContent = "Failed: " + e.message; }
    go.disabled = false; go.textContent = "Suggest LoRAs";
  };
  ask.append(idea, go, res);

  const list = document.createElement("div");
  list.style.cssText = "display:flex;flex-direction:column;gap:6px";
  const draw = () => {
    list.innerHTML = "";
    const t = q.value.toLowerCase();
    const shown = loras.filter((x) => (!sel.value || x.base === sel.value) &&
      (!t || [x.name, x.file, x.about, ...(x.triggers || []), ...(x.tags || [])].join(" ").toLowerCase().includes(t)));
    const n = document.createElement("div"); n.style.cssText = "opacity:.7;font-size:12px"; n.textContent = `${shown.length} LoRAs`;
    list.appendChild(n);
    for (const x of shown) list.appendChild(card(x));
  };
  sel.onchange = draw; q.oninput = draw;
  wrap.append(sel, ask, q, list);
  draw();
}

// 📋 Recipe → picker: when you queue, the LoRAs in each "📋 Recipe LoRAs" (LoRA Manager) node are handed to the
// 🤖 AI LoRA Picker as recipe_loras (the recipe node itself never runs; the picker loads them and sets weights).
const RECIPE = "📋 Recipe LoRAs";
function recipeLines(node) {
  let v = node.inputs?.loras;
  if (v && !Array.isArray(v)) v = v.__value__;
  const lines = [];
  for (const l of Array.isArray(v) ? v : []) {
    if (!l || l.active === false || !l.name) continue;
    lines.push(`${l.name} @ ${Number(l.strength ?? 1)}`);
  }
  if (!lines.length && typeof node.inputs?.text === "string") {
    for (const m of node.inputs.text.matchAll(/<lora:([^:>]+):?([-\d.]*)[^>]*>/g)) lines.push(`${m[1]} @ ${m[2] || 1}`);
  }
  return lines;
}
function feedRecipes(output) {
  const nodes = Object.values(output || {});
  const recipes = nodes.filter((n) => n.class_type === "Lora Loader (LoraManager)" && (n._meta?.title || "").startsWith(RECIPE));
  if (!recipes.length) return;
  for (const p of nodes.filter((n) => n.class_type === PICKER)) {
    const pt = (p._meta?.title || "").split("·").pop().trim();
    const r = recipes.length === 1 ? recipes[0] : recipes.find((x) => (x._meta?.title || "").includes(pt)) || recipes[0];
    const lines = recipeLines(r);
    if (lines.length && typeof p.inputs.recipe_loras !== "object") p.inputs.recipe_loras = lines.join("\n");
  }
}

app.registerExtension({
  name: "ollama-prompter.loraTools",
  async setup() {
    const orig = app.graphToPrompt;
    app.graphToPrompt = async function (...args) {
      const res = await orig.apply(this, args);
      try { feedRecipes(res?.output); } catch (e) { console.warn("[lora tools] recipe feed failed", e); }
      return res;
    };
    const em = app.extensionManager;
    if (em && typeof em.registerSidebarTab === "function") {
      em.registerSidebarTab({ id: "lora-guide", icon: "pi pi-th-large", title: "LoRAs",
        tooltip: "My LoRAs: trigger words, what they do, AI suggestions", type: "custom", render: renderGuide });
    }
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== PICKER) return;
    const orig = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = orig?.apply(this, arguments);
      for (const [label, fn] of [["🎲 New LoRAs, same prompt", () => reroll("same")],
                                 ["✨ Surprise LoRAs, same prompt", () => reroll("surprise")],
                                 ["🧩 LoRA guide (trigger words)", openGuide]]) {
        const w = this.addWidget("button", label, null, fn);
        w.serialize = false;  // buttons are not saved into the workflow
        w.options = { ...(w.options || {}), serialize: false };  // ...nor sent with the job
      }
      return r;
    };
  },
});
