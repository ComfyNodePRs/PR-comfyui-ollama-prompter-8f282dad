"""📋 Recipe LoRAs -> 🤖 AI LoRA Picker, server side (Claude, 2026-12-15).
Same job as feedRecipes() in web/lora_tools.js, but in an on_prompt handler so it also works for jobs queued
from the mobile frontend (/mobile), n8n or the API. Titles come from _meta (desktop) or the workflow in
extra_pnginfo (mobile sends no _meta). Never overrides a linked recipe_loras or one the desktop already filled."""
import re

MARK = "📋 Recipe LoRAs"
PICKER = "OllamaLoraPicker"
LM = "Lora Loader (LoraManager)"


def _titles(data):
    wf = ((data.get("extra_data") or {}).get("extra_pnginfo") or {}).get("workflow") or {}
    return {str(n.get("id")): n.get("title") or "" for n in wf.get("nodes") or [] if isinstance(n, dict)}


def _lines(node):
    v = node["inputs"].get("loras")
    v = v.get("__value__") if isinstance(v, dict) else v
    out = [f"{l['name']} @ {float(l.get('strength', 1) or 1):g}" for l in (v or [])
           if isinstance(l, dict) and l.get("name") and l.get("active", True) is not False]
    t = node["inputs"].get("text")
    if not out and isinstance(t, str):
        out = [f"{a} @ {b or 1}" for a, b in re.findall(r"<lora:([^:>]+):?([-\d.]*)[^>]*>", t)]
    return out


def feed(data):
    try:
        p = data.get("prompt")
        if not isinstance(p, dict):
            return data
        wt = None
        def title(k, n):
            nonlocal wt
            t = (n.get("_meta") or {}).get("title")
            if t:
                return t
            if wt is None:
                wt = _titles(data)
            return wt.get(str(k), "")
        rec = [(k, n) for k, n in p.items() if isinstance(n, dict) and n.get("class_type") == LM and title(k, n).startswith(MARK)]
        if not rec:
            return data
        for k, n in p.items():
            if not isinstance(n, dict) or n.get("class_type") != PICKER:
                continue
            cur = n.setdefault("inputs", {}).get("recipe_loras")
            if isinstance(cur, list) or (isinstance(cur, str) and cur.strip()):
                continue
            pt = title(k, n).split("·")[-1].strip()
            r = rec[0][1] if len(rec) == 1 else next((x for kk, x in rec if pt and pt in title(kk, x)), rec[0][1])
            lines = _lines(r)
            if lines:
                n["inputs"]["recipe_loras"] = "\n".join(lines)
                print(f"[ollama-prompter] recipe -> picker {k}: {len(lines)} LoRA(s)")
    except Exception as e:
        print("[ollama-prompter] recipe feed failed:", e)
    return data


try:
    from server import PromptServer
    PromptServer.instance.add_on_prompt_handler(feed)
except Exception as _e:
    print("[ollama-prompter] recipe feed not registered:", _e)
