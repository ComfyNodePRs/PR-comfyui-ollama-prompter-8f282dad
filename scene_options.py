"""🎛️ NSFW Scene Options v2 (Claude, 2026-12-18): a visual selector (web/scene_options.js) whose options come from
/data/user/scene_options/options.json and saved looks from looks.json. Add an option = add an entry to options.json and
refresh the page; no code change, no restart. Every option left on 'auto' = the tuned default in the writer's system prompt.
The node turns the picks into a USER OPTIONS block for the writer (written positively: the image model draws every word)."""
import json, os, shutil

if os.environ.get("SCENE_OPTIONS_DIR"):
    DIR = os.environ["SCENE_OPTIONS_DIR"]
elif os.path.isdir("/data/user/scene_options"):          # this server (Docker volume)
    DIR = "/data/user/scene_options"
else:
    try:
        import folder_paths
        DIR = os.path.join(folder_paths.get_user_directory(), "scene_options")   # ComfyUI/user/scene_options
    except Exception:
        DIR = os.path.join(os.path.dirname(__file__), "scene_options_user")
DEFAULTS = os.path.join(os.path.dirname(__file__), "scene_options_defaults")
# first run on a new install: copy the bundled options + looks into the user folder (your edits live there)
try:
    os.makedirs(DIR, exist_ok=True)
    for _f in ("options.json", "looks.json"):
        if not os.path.exists(os.path.join(DIR, _f)) and os.path.exists(os.path.join(DEFAULTS, _f)):
            shutil.copy(os.path.join(DEFAULTS, _f), os.path.join(DIR, _f))
except Exception as _e:
    print("[scene_options] could not set up", DIR, _e)
OPTS = os.path.join(DIR, "options.json")
LOOKS = os.path.join(DIR, "looks.json")


def load_options():
    with open(OPTS, encoding="utf-8") as f:
        return json.load(f)


def load_looks():
    try:
        with open(LOOKS, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"looks": []}


def max_picks(opt, sel, cfg):
    """Cap for a multi-select option: the 'men' value of the chosen choice of opt['max_from'] (one act per cock)."""
    src = next((o for o in cfg.get("options", []) if o["id"] == opt.get("max_from")), None)
    v = (sel or {}).get(opt.get("max_from"))
    ch = next((c for c in (src or {}).get("choices", []) if c["id"] == v), None) if v else None
    return int((ch or {}).get("men", opt.get("default_max", 1)))


def guidelines(idea, sel, cfg=None):
    cfg = cfg or load_options()
    sel = {k: v for k, v in (sel or {}).items() if v not in (None, "", "auto", [])}
    eff = {}
    ok = lambda ch, opt: all(sel.get(o, "auto") in allowed
                             for o, allowed in ((ch.get("requires", opt.get("requires")) or {}).items()))
    for opt in cfg.get("options", []):
        oid = opt["id"]
        v = sel.get(oid)
        if not v:
            continue
        if opt.get("multi"):
            ids = v if isinstance(v, list) else [v]
            chs = [c for i in ids for c in opt["choices"] if c["id"] == i and ok(c, opt)]
            chs = chs[:max_picks(opt, sel, cfg)]
            if len(chs) == 1:
                eff[oid] = (opt, chs[0]["text"])
            elif chs:
                men = ["the first man", "the second man", "the third man", "the fourth man", "the fifth man"]
                acts = [(c.get("group_text") or c["text"].removeprefix("Act: ")).replace("{m}", men[k]) for k, c in enumerate(chs)]
                eff[oid] = (opt, "Acts, all at the same time in one frame (write them exactly like this, naming each man):\n  - " +
                            "\n  - ".join(a[0].upper() + a[1:] + "." for a in acts) +
                            "\n  Her body position comes from the first act; the other men stand or kneel beside her. "
                            "Each man is shown from the chest down, his head above the top edge of the picture.")
            continue
        ch = next((c for c in opt["choices"] if c["id"] == v), None)
        if ch and ok(ch, opt):
            t = ch["text"]
            # per-position extras ("with_position": {pos_id: text}) and a "solo_text" when sex is off
            pos = sel.get("position")
            pos = pos if isinstance(pos, list) else [pos] if pos else []
            if sel.get("sex") == "off" and ch.get("solo_text"):
                t += " " + ch["solo_text"]
            elif ch.get("with_position"):
                extra = [ch["with_position"][p] for p in pos if p in ch["with_position"]]
                if extra:
                    t += " " + " ".join(extra)
                elif ch.get("partner_text") and sel.get("sex") == "on":
                    t += " " + ch["partner_text"]
            eff[oid] = (opt, t)
    lines = [t for oid, (opt, t) in eff.items() if t and not any(x in eff for x in opt.get("skip_if_set", []))]
    g = (idea or "").strip()
    if lines:
        g = (g + "\n\n" if g else "") + cfg.get("header", "USER OPTIONS:") + "\n- " + "\n- ".join(lines)
    return g


def chosen_loras(sel, cfg=None):
    """LoRAs the picked choices ask for: a choice may carry "lora": {"file": "krea2/x.safetensors", "weight": 0.8}."""
    cfg = cfg or load_options()
    sel = {k: v for k, v in (sel or {}).items() if v not in (None, "", "auto", [])}
    out, seen = [], set()
    has_cock = any(sel.get(k) == "on" for k in ("futa", "femboy"))   # her acts become anal → "anal_lora" if the choice has one
    for opt in cfg.get("options", []):
        v = sel.get(opt["id"])
        ids = v if isinstance(v, list) else [v] if v else []
        if opt.get("multi"):
            ids = ids[:max_picks(opt, sel, cfg)]
        scale = opt.get("multi_scale", 0.75) if len(ids) > 1 else 1.0   # several acts at once → each LoRA a bit lighter
        for i in ids:
            ch = next((c for c in opt.get("choices", []) if c["id"] == i), None) or {}
            los = ([ch["anal_lora"]] if has_cock and ch.get("anal_lora") else
                   ch.get("loras") or [ch.get("lora")])                  # one "lora" or a "loras" list
            for lo in los:
                if isinstance(lo, dict) and lo.get("file") and lo["file"] not in seen:
                    seen.add(lo["file"])
                    out.append({"file": lo["file"], "weight": round(float(lo.get("weight", 0.8)) * scale, 3)})
    return out


def random_selection(sel, cfg=None, rng=None):
    """🎲 random each run: options the user set stay; every option left on auto gets a random pick (75%, like the
    picker's 🎲 surprise; 25% stays auto = the writer's tuned default). Respects requires and the multi cap."""
    import random
    cfg = cfg or load_options()
    rng = rng or random.Random()
    out = {k: v for k, v in (sel or {}).items() if not k.startswith("_") and v not in (None, "", "auto", [])}
    okreq = lambda req: all(out.get(k, "auto") in allowed for k, allowed in (req or {}).items())
    for opt in cfg.get("options", []):
        oid = opt["id"]
        if oid in out or not opt.get("choices") or rng.random() >= 0.75:
            continue
        chs = [c for c in opt["choices"] if okreq(c["requires"] if "requires" in c else opt.get("requires"))]
        if not chs:
            continue
        if opt.get("multi"):
            out[oid] = [c["id"] for c in rng.sample(chs, rng.randint(1, min(len(chs), max_picks(opt, out, cfg))))]
        else:
            out[oid] = rng.choice(chs)["id"]
    # a later roll can break an earlier random pick's requires (futa ↔ femboy): drop those random picks
    for _ in range(3):
        for opt in cfg.get("options", []):
            v = out.get(opt["id"])
            if opt["id"] in (sel or {}) or not v:
                continue
            ids = [i for i in (v if isinstance(v, list) else [v])
                   if okreq(next((c.get("requires", opt.get("requires")) for c in opt["choices"] if c["id"] == i), {}))]
            if not ids:
                out.pop(opt["id"])
            elif isinstance(v, list):
                out[opt["id"]] = ids
    return out


def _gpu_held(need_mb=6000):
    """True when another program (the club chat engine) holds the card: ComfyUI has no model loaded and under need_mb
    is free. ComfyUI's own models don't count (its aimdo allocator is invisible to torch.cuda.memory_reserved).
    shortcut: a ComfyUI model parked on the CPU also counts as "ours", so no wait then; fine, because the chat engine
    only starts after the router has freed ComfyUI's models."""
    try:
        import torch, comfy.model_management as mm
        if mm.current_loaded_models:
            return False
        return torch.cuda.mem_get_info()[0] / 2 ** 20 < need_mb
    except Exception:
        return False


def _wait_for_gpu(limit=180):
    """No-AI workflows reach the GPU at once. When the chat engine holds the card, a GPU arbiter stops it
    only after it has seen ComfyUI busy for a moment: waiting here (job running) gives it that moment."""
    import time
    t0 = time.time()
    if _gpu_held():
        print("[scene_options] GPU held by another program: waiting for the arbiter to free it")
    while _gpu_held() and time.time() - t0 < limit:
        time.sleep(2)
    if _gpu_held():
        print(f"[scene_options] GPU still held after {limit} s; going on")


class NSFWSceneLoras:
    """Applies the LoRAs the scene picker's choices ask for (e.g. Futa on → the futanari LoRA), before the AI picker."""
    CATEGORY = "ollama-prompter"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "applied")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "loras": ("STRING", {"forceInput": True})}}

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan") if _gpu_held() else ""      # re-run (and wait) whenever another program holds the GPU

    def apply(self, model, loras):
        import comfy.sd, comfy.utils, folder_paths
        _wait_for_gpu()                                  # every GPU node of the workflow comes after this one
        try:
            items = json.loads(loras or "[]")
        except Exception:
            items = []
        done = []
        for it in items:
            path = folder_paths.get_full_path("loras", it.get("file", ""))
            if not path:
                done.append(f"missing: {it.get('file')}")
                continue
            lora = comfy.utils.load_torch_file(path, safe_load=True)
            model, _ = comfy.sd.load_lora_for_models(model, None, lora, float(it.get("weight", 0.8)), 0)
            done.append(f"{it['file']} @ {it.get('weight', 0.8)}")
        msg = "\n".join(done) or "(none)"
        return {"ui": {"text": [msg]}, "result": (model, msg)}


class NSFWSceneOptions:
    CATEGORY = "ollama-prompter"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("guidelines", "loras")
    DESCRIPTION = ("Visual picker for the NSFW scene writer. Options live in user/scene_options/options.json "
                   "(add your own there), looks in looks.json. Everything on auto = the tuned default.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "idea": ("STRING", {"multiline": True, "default": "", "tooltip": "Your own idea (optional)."}),
            "selection": ("STRING", {"default": "{}", "tooltip": "Set by the picker (JSON)."}),
        }}

    @staticmethod
    def _sel(selection):
        try:
            return json.loads(selection or "{}") or {}
        except Exception:
            return {}

    @classmethod
    def IS_CHANGED(cls, idea, selection):
        # 🎲 on → a new roll every queued run (NaN never equals itself, so ComfyUI never reuses the cached result)
        return float("nan") if cls._sel(selection).get("_random") else selection + "\n" + idea

    def build(self, idea, selection):
        import random
        sel = self._sel(selection)
        msg = ""
        if sel.get("_random"):
            seed = random.SystemRandom().randrange(2 ** 32)
            cfg = load_options()
            sel = random_selection(sel, cfg, random.Random(seed))
            msg = f"🎲 seed {seed}: " + json.dumps(sel, ensure_ascii=False)
            print("[scene_options]", msg)
        g, lo = guidelines(idea, sel), json.dumps(chosen_loras(sel))
        return {"ui": {"text": [msg]}, "result": (g, lo)} if msg else (g, lo)


def _mobile_spec(cfg):
    """[(widget name, option)] for the phone node: one dropdown per option; a multi option gets name_1..name_N."""
    spec = []
    for opt in cfg.get("options", []):
        if opt.get("multi"):
            src = next((o for o in cfg["options"] if o["id"] == opt.get("max_from")), {})
            n = max([int(c.get("men", 1)) for c in src.get("choices", [])] + [int(opt.get("default_max", 1))])
            spec += [(f"{opt['id']}_{k}", opt) for k in range(1, n + 1)]
        else:
            spec.append((opt["id"], opt))
    return spec


def _mobile_labels(opt):
    """{dropdown label: choice id}; labels made unique within the option."""
    out = {}
    for c in opt.get("choices", []):
        lb = c.get("label") or c["id"]
        out[lb if lb not in out and lb != "auto" else f"{lb} ({c['id']})"] = c["id"]
    return out


class NSFWSceneOptionsMobile:
    """📱 Same picker as 🎛️ NSFW Scene Options, as plain dropdowns (the phone app can't draw the custom picker).
    Dropdowns come from options.json at page load. 🎲 random each run: every option left on auto gets a new random
    pick per queued run (queue 100 = 100 different scenes)."""
    CATEGORY = "ollama-prompter"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("guidelines", "loras")
    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        try:
            cfg = load_options()
        except Exception:
            cfg = {"options": []}
        req = {
            "idea": ("STRING", {"multiline": True, "default": "", "tooltip": "Your own idea (optional)."}),
            "random_each_run": ("BOOLEAN", {"default": True, "label_on": "🎲 random each run", "label_off": "fixed picks",
                                            "tooltip": "On: options left on auto get random picks, new for every queued run."}),
            "look": (["none"] + [l.get("name") for l in load_looks().get("looks", []) if l.get("name")],
                     {"default": "none", "tooltip": "A saved look (from the desktop picker). Dropdowns below override it."}),
        }
        for name, opt in _mobile_spec(cfg):
            req[name] = (["auto"] + list(_mobile_labels(opt)), {"default": "auto", "tooltip": opt.get("label", opt["id"])})
        return {"required": req}

    @classmethod
    def VALIDATE_INPUTS(cls, **kw):
        return True    # options.json / looks.json may change between saving and running; unknown values = auto

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan") if kw.get("random_each_run") else json.dumps(kw, sort_keys=True, default=str)

    def build(self, idea="", random_each_run=True, look="none", **kw):
        import random
        cfg = load_options()
        lk = next((l for l in load_looks().get("looks", []) if l.get("name") == look), None) if look != "none" else None
        sel = {k: v for k, v in ((lk or {}).get("settings") or {}).items() if not k.startswith("_")}
        if lk and not (idea or "").strip():
            idea = lk.get("idea") or ""
        for name, opt in _mobile_spec(cfg):
            cid = _mobile_labels(opt).get(kw.get(name, "auto"))
            if not cid:
                continue
            if opt.get("multi"):
                cur = [] if name.endswith("_1") else sel.get(opt["id"])   # a set 1st dropdown replaces the look's list
                cur = cur if isinstance(cur, list) else []
                if cid not in cur:
                    sel[opt["id"]] = cur + [cid]
            else:
                sel[opt["id"]] = cid
        msg = ""
        if random_each_run:
            seed = random.SystemRandom().randrange(2 ** 32)
            sel = random_selection(sel, cfg, random.Random(seed))
            msg = f"🎲 seed {seed}: "
        msg += json.dumps(sel, ensure_ascii=False)
        print("[scene_options mobile]", msg)
        return {"ui": {"text": [msg]}, "result": (guidelines(idea, sel, cfg), json.dumps(chosen_loras(sel, cfg)))}


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/ollama_prompter/scene_options")
    async def _so_get(request):
        try:
            return web.json_response({"config": load_options(), "looks": load_looks().get("looks", [])})
        except Exception as e:
            return web.json_response({"error": str(e)}, status=500)

    @PromptServer.instance.routes.post("/ollama_prompter/scene_looks")
    async def _so_looks(request):
        b = await request.json()
        name = (b.get("name") or "").strip()[:60]
        if not name:
            return web.json_response({"error": "name needed"}, status=400)
        data = load_looks()
        looks = [l for l in data.get("looks", []) if l.get("name") != name]
        if not b.get("delete"):
            looks.append({"name": name, "settings": b.get("settings") or {}, "idea": b.get("idea") or ""})
        data["looks"] = looks
        os.makedirs(DIR, exist_ok=True)
        tmp = LOOKS + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, LOOKS)
        return web.json_response({"looks": looks})

    @PromptServer.instance.routes.post("/ollama_prompter/scene_preview")
    async def _so_preview(request):
        b = await request.json()
        return web.json_response({"text": guidelines(b.get("idea", ""), b.get("selection") or {})})
except Exception as _e:
    print("[scene_options] routes not registered:", _e)

NODE_CLASS_MAPPINGS = {"NSFWSceneOptions": NSFWSceneOptions, "NSFWSceneLoras": NSFWSceneLoras,
                       "NSFWSceneOptionsMobile": NSFWSceneOptionsMobile}
NODE_DISPLAY_NAME_MAPPINGS = {"NSFWSceneOptions": "🎛️ NSFW Scene Options (picker → AI writer)",
                              "NSFWSceneLoras": "🎛️ Scene LoRAs (from the picker's choices)",
                              "NSFWSceneOptionsMobile": "📱 NSFW Scene Options (dropdowns, phone)"}


_gpu_held = lambda need_mb=6000: False   # shared copy: no GPU arbiter here
