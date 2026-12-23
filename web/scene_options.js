// 🎛️ NSFW Scene Options picker (Claude, 2026-12-18), part of comfyui-ollama-prompter.
// Draws the options from /data/user/scene_options/options.json (served at /ollama_prompter/scene_options):
//   style "swatch" = color dots, "segment" = button row, "pills" = wrapping tags (choices may have a "group").
// Looks bar = /data/user/scene_options/looks.json (click = apply, "+ save look" = save current, right-click = delete).
// The picks are stored as JSON in the node's hidden "selection" widget; Python turns them into writer text.
// To add an option: edit options.json and refresh the page. No code change needed.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "NSFWSceneOptions";
const PINK = "#ff4fa3";
const CSS = `
.so-root{font:12px sans-serif;color:#ddd;padding:6px 4px 4px;box-sizing:border-box;width:100%}
.so-row{display:flex;align-items:flex-start;gap:8px;padding:6px 0;border-top:1px solid #ffffff14}
.so-row.dim{opacity:.35}
.so-lb{width:78px;flex-shrink:0;color:#aaa;padding-top:3px}
.so-ch{display:flex;flex-wrap:wrap;gap:5px;align-items:center;flex:1}
.so-sw{width:20px;height:20px;border-radius:50%;border:1px solid #ffffff40;cursor:pointer;box-sizing:border-box}
.so-sw.on{outline:2px solid ${PINK};outline-offset:2px}
.so-pl{padding:3px 9px;border-radius:6px;background:#ffffff12;color:#bbb;cursor:pointer;user-select:none}
.so-pl:hover,.so-sg span:hover{background:#ffffff22}
.so-pl.on{background:${PINK}33;color:#ffd0e6;box-shadow:inset 0 0 0 1px ${PINK}}
.so-au{padding:2px 7px;border-radius:6px;border:1px dashed #ffffff40;color:#888;cursor:pointer;font-size:11px}
.so-au.on{border-color:${PINK};color:${PINK}}
.so-sg{display:inline-flex;border:1px solid #ffffff30;border-radius:6px;overflow:hidden}
.so-sg span{padding:3px 10px;cursor:pointer;color:#bbb;user-select:none}
.so-sg span+span{border-left:1px solid #ffffff20}
.so-sg span.on{background:${PINK}40;color:#ffe0ef}
.so-row.dim .so-row{opacity:1}
.so-gp{width:100%;color:#777;font-size:11px;margin-top:2px}
.so-hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.so-hd b{color:${PINK};font-size:13px}
.so-looks{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:6px}
.so-pv{margin-top:6px;padding:6px 8px;border-radius:6px;background:#00000040;color:#999;font-size:11px;white-space:pre-wrap;max-height:90px;overflow:auto}
`;

function css() {
  if (document.getElementById("so-css")) return;
  const s = document.createElement("style");
  s.id = "so-css";
  s.textContent = CSS;
  document.head.appendChild(s);
}

let CACHE = null;
// cap for a multi-select option = the 'men' of the chosen choice of its max_from option (one act per cock)
function maxPicks(o, sel, cfg) {
  const src = cfg.options.find((x) => x.id === o.max_from);
  const c = src && src.choices.find((x) => x.id === sel[o.max_from]);
  return Number((c && c.men) || o.default_max || 1);
}
const asList = (v) => (Array.isArray(v) ? v : v ? [v] : []);
async function loadData(force) {
  if (!CACHE || force) CACHE = await (await api.fetchApi("/ollama_prompter/scene_options")).json();
  return CACHE;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function setup(node) {
  css();
  const selW = node.widgets.find((w) => w.name === "selection");
  const ideaW = node.widgets.find((w) => w.name === "idea");
  if (!selW) return;
  selW.hidden = true;
  selW.computeSize = () => [0, -4];
  const root = el("div", "so-root");
  const getSel = () => { try { return JSON.parse(selW.value || "{}") || {}; } catch { return {}; } };
  // "_random": true = 🎲 random each run (Python re-rolls every option left on auto, per queued run)
  const keepRnd = (s) => { if (getSel()._random) s._random = true; return s; };
  const picksOnly = (s) => { const c = { ...s }; delete c._random; return c; };
  let pvTimer = null;

  const setSel = (s) => {
    for (const o of CACHE?.config?.options || []) if (o.multi && s[o.id] != null) s[o.id] = asList(s[o.id]).slice(0, maxPicks(o, s, CACHE.config));
    for (const k of Object.keys(s)) if (!s[k] || s[k] === "auto" || (Array.isArray(s[k]) && !s[k].length)) delete s[k];
    selW.value = JSON.stringify(s);
    render();
    app.graph?.setDirtyCanvas(true, true);
  };

  async function preview(pv) {
    clearTimeout(pvTimer);
    pvTimer = setTimeout(async () => {
      try {
        const r = await (await api.fetchApi("/ollama_prompter/scene_preview", {
          method: "POST", body: JSON.stringify({ idea: ideaW?.value || "", selection: getSel() }),
        })).json();
        pv.textContent = (getSel()._random ? "🎲 Random each run: every option left on auto gets a new random pick per queued run (your picks stay).\n\n" : "") +
          (r.text ? "Writer gets:\n" + r.text : "All auto: the writer uses its tuned default.");
      } catch { pv.textContent = ""; }
    }, 250);
  }

  async function render() {
    let data;
    try { data = await loadData(); } catch (e) { root.textContent = "Scene options: could not load options.json"; return; }
    if (data.error) { root.textContent = "options.json error: " + data.error; return; }
    const cfg = data.config, looks = data.looks || [], sel = getSel();
    root.replaceChildren();

    const hd = el("div", "so-hd");
    hd.append(el("b", null, "Scene options"));
    const hr = el("div", "so-ch"); hr.style.cssText = "flex:0 0 auto;flex-wrap:nowrap";
    const surprise = el("span", "so-pl", "🎲 surprise");
    surprise.onclick = () => {
      const s = {};
      for (const o of cfg.options) if (Math.random() < 0.75) s[o.id] = o.choices[Math.floor(Math.random() * o.choices.length)].id;
      setSel(keepRnd(s));
    };
    const rnd = el("span", "so-pl" + (sel._random ? " on" : ""), "🎲 random each run");
    rnd.title = "On: every queued run (e.g. queue 100) gets its own random picks for all options left on auto. Options you set stay fixed.";
    rnd.onclick = () => { const s = getSel(); if (s._random) delete s._random; else s._random = true; setSel(s); };
    const reset = el("span", "so-pl", "reset to auto");
    reset.onclick = () => setSel(keepRnd({}));
    const reload = el("span", "so-pl", "↻");
    reload.title = "Reload options.json and looks.json";
    reload.onclick = async () => { await loadData(true); render(); };
    hr.append(rnd, surprise, reset, reload);
    hd.append(hr);
    root.append(hd);

    const lb = el("div", "so-looks");
    const same = (a, b) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());
    for (const lk of looks) {
      const p = el("span", "so-pl" + (same(picksOnly(lk.settings || {}), picksOnly(sel)) ? " on" : ""), lk.name);
      p.title = (lk.idea ? "Idea: " + lk.idea + "\n" : "") + "Right-click to delete";
      p.onclick = () => { if (ideaW && lk.idea != null) ideaW.value = lk.idea; setSel(keepRnd(picksOnly(lk.settings || {}))); };
      p.oncontextmenu = async (ev) => {
        ev.preventDefault();
        if (!confirm(`Delete the look "${lk.name}"?`)) return;
        await api.fetchApi("/ollama_prompter/scene_looks", { method: "POST", body: JSON.stringify({ name: lk.name, delete: true }) });
        await loadData(true); render();
      };
      lb.append(p);
    }
    const save = el("span", "so-pl", "＋ save look");
    save.onclick = async () => {
      const name = prompt("Name this look:");
      if (!name) return;
      await api.fetchApi("/ollama_prompter/scene_looks", {
        method: "POST", body: JSON.stringify({ name, settings: picksOnly(getSel()), idea: ideaW?.value || "" }),
      });
      await loadData(true); render();
    };
    lb.append(save);
    root.append(lb);

    for (const o of cfg.options) {
      const multi = !!o.multi, list = asList(sel[o.id]), cap = multi ? maxPicks(o, sel, cfg) : 1;
      const v = multi ? (list.length ? "__multi" : "auto") : sel[o.id] || "auto";
      const isOn = (c) => (multi ? list.includes(c.id) : v === c.id);
      const okReq = (req) => Object.entries(req || {}).every(([k, allowed]) => allowed.includes(sel[k] || "auto"));
      const cOk = (c) => okReq(c.requires !== undefined ? c.requires : o.requires);
      const ok = okReq(o.requires) || o.choices.some((c) => c.requires !== undefined && cOk(c));
      const row = el("div", "so-row" + (ok ? "" : " dim"));
      const lbl = el("span", "so-lb", o.label);
      if (multi) { const n = el("div", null, `${list.length}/${cap} · 1 per man`); n.style.cssText = `font-size:10px;color:${list.length >= cap ? PINK : "#777"}`; lbl.append(n); }
      row.append(lbl);
      const msg = el("span", "so-gp"); msg.style.color = PINK;
      const ch = el("div", "so-ch");
      const pick = (id) => {
        const s = getSel();
        if (multi) {
          const l = asList(s[o.id]);
          if (id === "auto") delete s[o.id];
          else if (l.includes(id)) s[o.id] = l.filter((x) => x !== id);
          else if (l.length >= cap) { msg.textContent = `Max ${cap} at once: one per man. Pick a bigger group for more.`; return; }
          else s[o.id] = [...l, id];
        } else if (s[o.id] === id || id === "auto") delete s[o.id];
        else s[o.id] = id;
        setSel(s);
      };
      if (o.style === "segment") {
        const sg = el("span", "so-sg");
        for (const c of [{ id: "auto", label: "auto" }, ...o.choices]) {
          const b = el("span", v === c.id ? "on" : "", c.label);
          b.onclick = () => pick(c.id);
          sg.append(b);
        }
        ch.append(sg);
      } else {
        const au = el("span", "so-au" + (v === "auto" ? " on" : ""), "auto");
        au.onclick = () => pick("auto");
        ch.append(au);
        let group = null;
        for (const c of o.choices) {
          if (o.style === "pills" && c.group && c.group !== group) { group = c.group; ch.append(el("span", "so-gp", group)); }
          if (o.style === "swatch") {
            const d = el("span", "so-sw" + (v === c.id ? " on" : ""));
            d.style.background = c.color || "#888";
            d.title = c.label;
            d.onclick = () => pick(c.id);
            ch.append(d);
          } else {
            const p = el("span", "so-pl" + (isOn(c) ? " on" : ""), c.label);
            if ((ok && !cOk(c)) || (multi && !isOn(c) && list.length >= cap)) p.style.opacity = ".35";
            p.onclick = () => pick(c.id);
            ch.append(p);
          }
        }
        if (multi) ch.append(msg);
        if (o.style === "swatch" && v !== "auto") {
          const c = o.choices.find((x) => x.id === v);
          if (c) { const t = el("span", null, c.label); t.style.cssText = `color:${PINK};margin-left:4px`; ch.append(t); }
        }
      }
      row.append(ch);
      root.append(row);
    }
    const pv = el("div", "so-pv");
    root.append(pv);
    preview(pv);
    requestAnimationFrame(() => {
      const need = node.computeSize();
      if (node.size[1] < need[1]) node.setSize([Math.max(node.size[0], 560), need[1]]);
      app.graph?.setDirtyCanvas(true, true);
    });
  }

  node.addDOMWidget("scene_picker", "div", root, {
    serialize: false,
    getMinHeight: () => Math.max(root.scrollHeight + 8, 200),
  });
  if (ideaW) {
    const cb = ideaW.callback;
    ideaW.callback = function () { const r = cb?.apply(this, arguments); render(); return r; };
  }
  node._soRender = render;
  if (node.size[0] < 560) node.setSize([560, node.size[1]]);
  render();
}

app.registerExtension({
  name: "ollama_prompter.scene_options",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      setup(this);
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      setTimeout(() => this._soRender?.(), 0);
      return r;
    };
  },
});
