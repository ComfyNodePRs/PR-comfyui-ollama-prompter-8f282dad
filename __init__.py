"""
comfyui-ollama-prompter: ask a local Ollama model to write a prompt.

One node, "Ollama Prompt Writer". You type a few guidelines, pick a target
style, and the model returns a finished positive prompt (plus a suggested
negative). Talks straight to the Ollama HTTP API; no extra pip packages.
"""
import base64
import io
import json
import re
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"

STYLES = {
    "Illustrious / anime tags (SDXL)": (
        "You write prompts for Illustrious XL, an anime SDXL model trained on Danbooru tags.\n"
        "Output ONE line of comma-separated Danbooru tags. Every tag is a concrete visual "
        "attribute (e.g. 'long hair', 'red eyes', 'from behind'). Never output category "
        "words such as 'hair', 'eyes', 'pose', 'lighting', 'background' on their own.\n"
        "Tag order: subject count, character/series (only if the user names one; never invent "
        "names), hair, eyes, face/expression, body, clothing, accessories, pose/action, "
        "framing/angle, setting, lighting, colours, style.\n"
        "Use spaces not underscores. Character names look like: maomao (kusuriya no hitorigoto).\n"
        "If the user names a character, the 2nd/3rd tags MUST be that character and series "
        "(e.g. 'frieren, sousou no frieren') and the hair/eyes/outfit tags must match that "
        "character's canon look.\n"
        "Animal girls/boys (fox girl, cat girl, wolf boy...) are HUMANS with animal ears and a tail: "
        "write e.g. 'fox girl, fox ears, fox tail, animal ear fluff'. Never write furry, anthro, "
        "animal nose, snout or body fur unless the user explicitly asks for furry.\n"
        "Use Danbooru tags only (not e621) and no Pony score tags.\n"
        "Do NOT write quality tags (masterpiece, best quality, absurdres, ...); they are added "
        "automatically. No weights, no sentences. 25-45 tags.\n"
        "Example for 'a knight girl resting in a flower field':\n"
        "1girl, solo, knight, long hair, blonde hair, braid, blue eyes, gentle smile, closed mouth, "
        "silver armor, breastplate, gauntlets, blue cape, sword, sitting, leaning back, hand on ground, "
        "cowboy shot, from side, outdoors, flower field, white flowers, blue sky, cloud, "
        "sunlight, dappled sunlight, wind, petals, soft colors, depth of field\n"
        "Negative: a short list of extra things to avoid for this specific image (or empty)."
    ),
    "Wan 2.2 video motion": (
        "You write prompts for Wan 2.2 image-to-video. The start image already fixes how "
        "everything looks, so focus on what MOVES.\n"
        "Write one paragraph of plain English, present tense, 50-90 words: the subject's actions "
        "in order, facial expression changes, hair and clothing movement, how the camera moves "
        "(slow push in, orbit, static, pan...), and any environmental motion (wind, light, particles).\n"
        "Keep it to what can happen in about 5 seconds. Describe the appearance only briefly.\n"
        "If an image is attached, base the motion on what is actually in it: the pose, the setting, "
        "what the character is holding or wearing. Pick motion that starts naturally from that pose.\n"
        "Use clear, specific verbs (raises her right hand, tilts her head, steps forward). "
        "One or two main actions animate best; avoid big scene changes or new characters appearing.\n"
        "If the guidelines are empty or vague, choose motion that fits the image and its mood.\n"
        "Do not describe art style or quality; that is added automatically.\n"
        "Negative: leave empty unless something specific must be avoided."
    ),
    "Realistic photo (SD 1.5 / SDXL realism)": (
        "You write prompts for photorealistic Stable Diffusion checkpoints (Realistic Vision, "
        "Juggernaut, ...). They read short comma-separated phrases best and only the first ~70 words matter.\n"
        "Output ONE line of comma-separated phrases, most important first: shot type and subject "
        "(e.g. 'close-up portrait photo of a 30 year old woman'), hair, eyes, skin detail, expression, "
        "clothing, pose, setting, lighting (soft window light, golden hour, rim light...), camera and "
        "lens (85mm, f/1.8, shallow depth of field), film/photo look (film grain, Fujifilm, candid).\n"
        "Always state an adult age for people. Real photographic words only; no anime/illustration "
        "words, no Danbooru tags, no quality tags (those are added automatically). 25-45 phrases-worth "
        "but under 70 words.\n"
        "Negative: a short list of extra things to avoid for this specific image (or empty)."
    ),
    "Natural language (Flux / Z-Image / SD3)": (
        "You write prompts for modern text-to-image models that understand natural language.\n"
        "Write one rich, concrete paragraph of at most 120 words: subject, appearance, clothing, pose, "
        "expression, setting, composition and camera (lens, angle, framing), lighting, mood, and "
        "medium or art style. Prefer specific visual details over vague adjectives.\n"
        "Negative: a short comma-separated list of things to avoid (or empty)."
    ),
    "Custom (use system prompt below)": "",
}

COMMON = (
    "\nNever drop the main subject the user asked for: the person/creature/object they describe "
    "(with gender and age) must be the first thing in the prompt."
    "\nAll characters are adults. Never describe anyone as a child, never use loli/shota/child "
    "or 'young girl'-type wording."
    "\nWrite exactly what the user's guidelines ask for and fill in tasteful, coherent details "
    "for anything they leave open. Reply ONLY with JSON: "
    '{"prompt": "...", "negative": "..."}'
)

KEEP_ALIVE = {
    "unload right away (frees VRAM)": 0,
    "keep 5 minutes": "5m",
    "keep 30 minutes": "30m",
    "keep 8 hours (fast testing)": "8h",
    "keep until Ollama restarts": -1,
}

SCHEMA = {
    "type": "object",
    # maxLength: a 9B sometimes writes "negative" first and loops it until num_predict, leaving no "prompt" (2026-12-16)
    "properties": {"prompt": {"type": "string"}, "negative": {"type": "string", "maxLength": 400}},
    "required": ["prompt", "negative"],
}


def _list_models(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read())["models"]]
        return sorted(names, key=str.lower) or ["(no models in Ollama)"]
    except Exception:
        return ["(Ollama unreachable - start it, then press R)"]


def _api(url, path, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _has_vision(url, model):
    try:
        return "vision" in (_api(url, "/api/show", {"model": model}).get("capabilities") or [])
    except Exception:
        return True  # unknown: let Ollama decide


def _wait_unloaded(url, model, limit=30):
    """keep_alive 0 unloads asynchronously; wait so the next GPU model gets the VRAM."""
    import time
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            if model not in [m["name"] for m in _api(url, "/api/ps", timeout=3).get("models", [])]:
                return
        except Exception:
            return
        time.sleep(0.5)


def _wait_gpu_room(need_mb=8000, limit=0):
    """On a shared GPU, another program may be freeing VRAM, which takes ~10-60 s. Calling Ollama before
    that finishes makes it load the writer on the CPU (2026-12-10: 4 min instead of ~15 s). Wait for room first."""
    import time
    try:
        import torch
        t0 = time.time()
        while time.time() - t0 < limit:
            if torch.cuda.mem_get_info()[0] / 2**20 >= need_mb:
                return
            time.sleep(2)
        print("[ollama-prompter] GPU still busy after 90 s; Ollama may run the writer on the CPU (slow)")
    except Exception:
        pass


def _chat(url, model, system, user, schema, keep_alive, temperature, seed, think=False, wait_gpu=True):
    """One non-streaming /api/chat call. Returns (raw reply, parsed JSON or None).
    wait_gpu=False: the model is already loaded by this caller (batch), so free VRAM is low on purpose."""
    if wait_gpu:
        _wait_gpu_room()
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, user],
        "stream": False,
        "think": bool(think),
        "format": schema,
        "keep_alive": keep_alive,
        # cap the answer: a thinking 9B can loop in its reasoning until the HTTP timeout (2026-12-09: the nightly
        # n8n batch lost 1 of 5 images to "TimeoutError: timed out" on this node)
        "options": {"temperature": temperature, "seed": seed, "num_ctx": 8192, "num_predict": 4096 if think else 1024},
    }
    if schema is None:
        body.pop("format")               # plain-text fallback
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            reply = json.loads(r.read())
    except TimeoutError:
        print(f"[ollama-prompter] {model} took over 300 s (thinking loop?); treating as an empty answer")
        return {"message": {"content": ""}}, None
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama error {e.code}: {e.read().decode()[:500]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Can't reach Ollama at {url} ({e.reason}). Is the comfyui "
                           "container on the ollama_ollama-docker network?") from None
    if keep_alive == 0:
        _wait_unloaded(url, model)
    content = reply.get("message", {}).get("content", "")
    try:
        data = json.loads(content)
    except ValueError:
        data = _salvage_json(content)
    # a model that nests the whole JSON inside "prompt" (seen with heretic-vision:9b, 2026-12-16)
    if isinstance(data, dict) and isinstance(data.get("prompt"), str) and data["prompt"].lstrip().startswith("{"):
        inner = _salvage_json(data["prompt"])
        if inner:
            data = inner
    return reply, data


def _salvage_json(text):
    """Invalid/truncated JSON (answer hit num_predict, e.g. a looping negative): keep the "prompt" text if there is
    one, else {"prompt": ""} so the caller retries instead of sending raw JSON to the video model (2026-12-16)."""
    t = (text or "").strip()
    if not t.startswith("{"):
        return None                      # plain text answer: the caller uses it as is
    m = re.search(r'"prompt"\s*:\s*"((?:[^"\\]|\\.)*)', t, re.S)
    pr = m.group(1) if m else ""
    try:
        pr = json.loads('"' + pr + '"')
    except ValueError:
        pr = pr.replace('\\"', '"').replace("\\n", " ")
    n = re.search(r'"negative"\s*:\s*"((?:[^"\\]|\\.)*)', t, re.S)
    neg = " ".join((n.group(1) if n else "").split()[:30])
    print(f"[ollama-prompter] invalid JSON from the model; salvaged {len(pr)} chars of prompt")
    return {"prompt": pr, "negative": neg}


def _image_b64(image):
    from PIL import Image
    import numpy as np

    arr = (image[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(arr)
    im.thumbnail((1024, 1024))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


_JUNK_TAGS = {
    # category labels small models sometimes echo, and quality tags the prefix already adds
    "hair", "eyes", "face", "expression", "body", "clothing", "accessories", "pose", "action",
    "camera", "camera framing", "camera angle", "framing", "angle", "background", "setting",
    "lighting", "colour palette", "color palette", "colours", "colors", "art style", "style",
    "masterpiece", "best quality", "amazing quality", "high quality", "absurdres", "highres",
}


_FURRY_TAGS = {
    "furry", "furry female", "furry male", "anthro", "anthropomorphic", "kemono", "animal nose",
    "snout", "body fur", "fur covered", "fluffy body", "feral",
}


_MINOR_WORDS = re.compile(
    r"\b(loli\w*|shota\w*|child\w*|kid|kids|toddler\w*|infant|underage|preteen|pre-teen|"
    r"young girl|young boy|little girl|little boy|elementary school\w*|middle school\w*|"
    r"aged down|age regression)\b", re.I)


def _strip_minor(text, tags):
    """Never let the AI describe anyone as a minor (tags: drop the tag; prose: drop the word)."""
    if tags:
        return ", ".join(t for t in text.split(", ") if not _MINOR_WORDS.search(t))
    return " ".join(_MINOR_WORDS.sub("", text).split())


# person words in the guidelines -> words that show the prompt kept that subject
_SUBJECTS = {
    "man": ("man", "men", "male", "1boy", "guy", "gentleman", "he ", "his "),
    "men": ("men", "man", "male", "boys", "guys"),
    "guy": ("guy", "man", "male", "1boy"),
    "woman": ("woman", "women", "female", "1girl", "lady", "she ", "her "),
    "women": ("women", "woman", "female", "girls"),
    "lady": ("lady", "woman", "female", "1girl"),
    "girl": ("girl", "1girl", "woman", "female", "she ", "her "),
    "boy": ("boy", "1boy", "man", "male", "he ", "his "),
    "couple": ("couple", "1boy", "1girl", "man", "woman", "2girls", "2boys"),
    "person": ("person", "man", "woman", "people", "1girl", "1boy", "girl", "boy"),
}


def _subject_ok(guidelines, prompt):
    """False if the guidelines name a person but the prompt kept none of them."""
    g = " " + guidelines.lower() + " "
    p = " " + prompt.lower().replace(",", " ") + " "
    wanted = [k for k in _SUBJECTS if re.search(r"(?<![a-z])" + k + r"(?![a-z])", g)]
    return not wanted or any(any(w in p for w in _SUBJECTS[k]) for k in wanted)


def _tidy_tags(text, allow_furry=False):
    """Illustrious: one tag each, no label/quality/score/furry junk, escaped brackets in names."""
    out, seen = [], set()
    for tag in text.replace("_", " ").replace("\n", ",").split(","):
        tag = " ".join(tag.split()).strip(" .")
        key = tag.lower()
        if key.startswith(("score 9", "score 8", "score 7", "score 6", "source ", "rating ")):
            continue
        if not allow_furry and key in _FURRY_TAGS:
            continue
        if tag and key not in _JUNK_TAGS and key not in seen:
            seen.add(key)
            out.append(re.sub(r"(?<!\\)([()])", r"\\\1", tag))
    return ", ".join(out)


class OllamaPromptWriter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "guidelines": ("STRING", {
                    "multiline": True,
                    "default": "a fox girl shrine maiden at dusk, lanterns, cozy mood",
                    "tooltip": "What you want. A few words or a list of must-haves.",
                }),
                "style": (list(STYLES), {"default": "Illustrious / anime tags (SDXL)"}),
                "model": (_list_models(DEFAULT_URL), {"tooltip": "Ollama model. Press R to refresh the list."}),
                "prefix": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "Text glued in front of the AI prompt (e.g. embeddings and quality tags).",
                }),
                "seed": ("INT", {
                    "default": 1, "min": 0, "max": 2**31 - 1,
                    "control_after_generate": True,
                    "tooltip": "Same seed + same guidelines = same prompt (reused, no LLM call). "
                               "Change it or set 'randomize' for a fresh prompt each run.",
                }),
                "temperature": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "keep_model_loaded": (list(KEEP_ALIVE), {
                    "tooltip": "Unloading lets the image/video models have the whole GPU.",
                }),
                "free_comfy_vram_first": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Move ComfyUI's models out of VRAM before the LLM runs.",
                }),
                "think": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Let reasoning models think first. Slower; rarely needed for prompts.",
                }),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Optional: the model looks at it (vision models only)."}),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Replaces the style's instructions when style is Custom; "
                               "otherwise added as extra rules.",
                }),
                "ollama_url": ("STRING", {"default": DEFAULT_URL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "negative", "guidelines")
    FUNCTION = "write"
    CATEGORY = "prompt/ollama"
    DESCRIPTION = "Ask a local Ollama model to write a prompt from a few guidelines."

    @classmethod
    def VALIDATE_INPUTS(cls, model):
        # The model list is fetched live; skip the stale-list check and fail
        # with a clear message at run time instead.
        return True

    def write(self, guidelines, style, model, prefix, seed, temperature,
              keep_model_loaded, free_comfy_vram_first, think,
              image=None, system_prompt="", ollama_url=DEFAULT_URL):
        if model.startswith("("):
            raise RuntimeError(f"Ollama model list is empty or unreachable at {ollama_url}.")

        base = STYLES[style]
        extra = system_prompt.strip()
        if not base and not extra:
            raise RuntimeError("Style is Custom but system_prompt is empty.")
        system = (base + ("\n\nExtra rules:\n" + extra if base and extra else extra)) + COMMON

        if free_comfy_vram_first:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache()

        guide = guidelines.strip() or (
            "(none - choose something good that fits the attached image)" if image is not None
            else "(none - surprise me with something good)")
        user = {"role": "user", "content": "Guidelines:\n" + guide}
        if image is not None:
            if _has_vision(ollama_url, model):
                user["images"] = [_image_b64(image)]
                user["content"] += "\n\nThe image is attached."
            else:
                print(f"[ollama-prompter] {model} can't see images; ignoring the image input")

        # small models occasionally return an empty answer: retry with a nudged seed before failing
        prompt, negative = "", ""
        for attempt in range(3):
            reply, data = _chat(ollama_url, model, system, user, SCHEMA, KEEP_ALIVE[keep_model_loaded],
                                temperature + 0.1 * attempt, seed + attempt * 1000, think and attempt == 0)
            if data is not None:
                prompt, negative = str(data.get("prompt", "")), str(data.get("negative", ""))
            else:
                prompt, negative = reply.get("message", {}).get("content", "").strip(), ""
            if prompt.strip() and _subject_ok(guidelines, prompt):
                break
            why = "empty answer" if not prompt.strip() else "it left out the subject"
            print(f"[ollama-prompter] {why} from {model}, retrying ({attempt + 1}/2)"
                  + (" without thinking" if think and attempt == 0 else ""))
        if not prompt.strip():
            # last resort: same model, same picture, plain text instead of JSON (never fail a drop-in workflow)
            print(f"[ollama-prompter] 3 empty JSON answers from {model}; asking once more for plain text")
            plain = system + "\n\nIGNORE THE JSON FORMAT ABOVE: answer with only the prompt itself as plain text, nothing else."
            reply, data = _chat(ollama_url, model, plain, user, None, KEEP_ALIVE[keep_model_loaded],
                                temperature, seed + 7777, False)
            content = reply.get("message", {}).get("content", "").strip()
            prompt = str(data.get("prompt", "")) if isinstance(data, dict) else content
            negative = str(data.get("negative", "")) if isinstance(data, dict) else ""
        if not prompt.strip():
            raise RuntimeError("The model returned an empty prompt 4 times. Try another seed or model.")

        if style.startswith("Illustrious"):
            asked = (guidelines + " " + extra).lower()
            allow = any(w in asked for w in ("furry", "anthro", "kemono"))
            prompt, negative = _tidy_tags(prompt, allow), _tidy_tags(negative, True)
        else:
            prompt, negative = " ".join(prompt.split()), " ".join(negative.split())

        tags = style.startswith(("Illustrious", "Realistic"))
        pre = prefix.strip()
        if pre and not tags:
            # writer echoed the fixed opener (or a "The scene of ... in motion:" variant) -> drop it
            low = prompt.lower()
            if low.startswith(pre.lower()):
                prompt = prompt[len(pre):].lstrip()
            elif pre.lower().startswith("the scene of") and low.startswith("the scene of") and "in motion:" in low[:80]:
                prompt = prompt[low.index("in motion:") + 10:].lstrip()
        if pre:
            prompt = pre.rstrip(",") + ", " + prompt if tags else pre + " " + prompt
        prompt = _strip_minor(prompt, tags=tags)

        secs = reply.get("total_duration", 0) / 1e9
        print(f"[ollama-prompter] {model} wrote {len(prompt)} chars in {secs:.1f}s")
        return {"ui": {"text": [prompt]}, "result": (prompt, negative, _strip_minor(guidelines, tags=False))}


# ---------------------------------------------------------------------------
# LoRA picker: the AI reads the prompt + your LoRA library (Civitai info saved by
# LoRA Manager / Civicomfy) and applies the LoRAs that help, with trigger words.
# ---------------------------------------------------------------------------
import os

BASES = {
    "Illustrious / NoobAI (anime SDXL)": ("illustrious", "noobai"),
    "Pony": ("pony",),
    "SDXL (realism etc.)": ("sdxl",),
    "SD 1.5": ("sd 1.5", "sd1.5"),
    "Krea 2": ("krea 2", "krea2", "kroma"),
    "MiniMax H3 (video)": ("minimax",),
    "Any (no filter)": None,
}
# LoRAs with no Civitai info still count for these bases when they sit in the base's folder.
BASE_DIRS = {"Krea 2": "krea2/", "MiniMax H3 (video)": "h3/"}
# Never offered to the AI, whatever you type in exclude: age / child-related LoRAs.
_NEVER = re.compile(r"age.?slider|\bage\b|loli|shota|child|young|kid\b", re.I)
# Explicit-content LoRAs are never combined with character LoRAs by the picker.
_SEXUAL = re.compile(r"\bsex\b|sex.?position|penetrat|cum\b|bukkake|nipple|nsfw|pussy|penis|nude|naked|crotchless|"
                     r"pasties|maebari|hentai|lewd|porn|vaginal|anal\b|erotic|エロ", re.I)
# Tool LoRAs that workflows load on purpose (speed-ups, edit/outpaint/restore, texture bakers): never picked.
_UTILITY = re.compile(r"lightx2v|lightning|turbo|distill|ultratex|outpaint|restore|identity_edit|image_edit|"
                      r"refusal|textfusion|motion_fix|ref2v|fl2va|4step|\bhyper|\bdmd|\blcm\b|pcm_", re.I)
_BODY = re.compile(r"pawg|\bass\b|ass_|breast|areola|boob|bbw|thick|curv|nose|venus_body|body", re.I)
WEIGHTS = ["AI sets weights from the prompt", "use the listed weights"]
MODES = ["match my prompt", "surprise me (random)", "match + 1 surprise"]
_lora_cache = {}


def _strip_html(s):
    return " ".join(re.sub(r"<[^>]+>", " ", s or "").replace("&nbsp;", " ").split())


def _lora_info(path):
    stem = os.path.splitext(path)[0]
    info = {"base": "", "name": "", "tags": [], "triggers": [], "about": ""}
    for p in (stem + ".metadata.json", stem + ".cminfo.json", path + ".rgthree-info.json"):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        c = d.get("civitai") or {}
        m = c.get("model") or {}
        b = d.get("base_model")
        b = "" if b in (None, "Unknown") else b
        info["base"] = info["base"] or b or c.get("baseModel") or d.get("BaseModel") or d.get("baseModel") or ""
        info["name"] = info["name"] or m.get("name") or d.get("model_name") or d.get("ModelName") or d.get("name") or ""
        info["tags"] = info["tags"] or m.get("tags") or d.get("Tags") or d.get("tags") or []
        info["triggers"] = info["triggers"] or c.get("trainedWords") or d.get("TrainedWords") or d.get("trainedWords") or []
        info["about"] = info["about"] or _strip_html(m.get("description") or d.get("ModelDescription")
                                                     or d.get("description") or "")[:220]
    info["url"] = ""
    try:  # <lora>.guide.json from workflows/lora_guide_enrich.py (Civitai by hash, or the file's training data)
        g = json.load(open(stem + ".guide.json", encoding="utf-8"))
        civ = g.get("source") == "civitai"
        for k in ("name", "about", "base"):
            if g.get(k) and (civ or not info[k]):
                info[k] = g[k]
        if g.get("triggers") and (civ or not info["triggers"]):
            info["triggers"] = g["triggers"]
        if g.get("tags") and (civ or not info["tags"]):
            info["tags"] = g["tags"]
        info["url"] = g.get("url", "")
    except Exception:
        pass
    tags_all = " ".join(str(t) for t in info["tags"]).lower()
    info["slider"] = "slider" in (os.path.basename(path).lower() + " " + info["name"].lower() + " " + tags_all)
    # body-shape LoRAs act like sliders: only when the prompt asks for that trait, never as a random surprise
    info["body"] = bool(_BODY.search(os.path.basename(path) + " " + info["name"]))
    info["style"] = "style" in tags_all
    # "character" tag on a realism/influencer LoRA = a person *look* (Famegrid, nicegirls...), not a named character
    info["character"] = "character" in tags_all and not re.search(r"photoreal|realism|beauty|instagram|influencer", tags_all)
    info["sexual"] = bool(_SEXUAL.search(" ".join([os.path.basename(path), info["name"], tags_all]
                                                   + [str(t) for t in info["triggers"]])))
    info["tags"] = [str(t).strip(" ,") for t in info["tags"] if str(t).strip(" ,")][:8]
    info["triggers"] = [t.strip() for t in info["triggers"] if isinstance(t, str) and t.strip()][:6]
    return info


_STOP = {"illustrious", "illu", "illuxl", "ilxl", "noobai", "pony", "ponyxl", "sdxl", "lora", "loras", "model",
         "outfits", "outfit", "version", "anime", "style", "concept", "character", "female", "male", "girl", "body",
         "safetensors", "slider", "with", "from", "the", "and", "for", "series", "nsfw", "detail", "adetail",
         "adetailer", "woman", "women", "girls", "clothes", "clothing", "size", "small", "large", "sexy", "cute",
         "beyond", "journey", "concepts", "double", "pose", "poses", "people", "person", "il20", "v1", "v2"}


def _keywords(f, info, name_only=False):
    words = set()
    sources = [os.path.splitext(f)[0], info["name"]] + ([] if name_only else list(info["tags"]))
    for s in sources:
        for w in re.split(r"[^a-z0-9]+", str(s).lower()):
            if len(w) >= 4 and w not in _STOP and not w.isdigit():
                words.add(w)
    phrases = {p.strip().lower() for t in info["triggers"] for p in t.split(",") if len(p.strip()) >= 3}
    return words, phrases


def _has(text, term):
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text) is not None


def _relevant(f, info, text):
    """Code-side sanity check on the AI's choice (small LLMs over-pick)."""
    tags_all = " ".join(str(t) for t in info["tags"]).lower()
    if info["character"]:
        words, _ = _keywords(f, info, name_only=True)
        return any(_has(text, w) for w in words), "that character isn't named"
    if "style" in tags_all and not info["sexual"]:
        return True, ""
    words, phrases = _keywords(f, info)
    hit = any(_has(text, p) for p in phrases) or any(_has(text, w) for w in words)
    return hit, "nothing in the prompt calls for it"


def _catalog(base_choice, exclude, allow_utility=False):
    import folder_paths
    allowed = BASES[base_choice]
    skip = [s.strip().lower() for s in exclude.split(",") if s.strip()]
    out = {}
    for f in folder_paths.get_filename_list("loras"):
        path = folder_paths.get_full_path("loras", f)
        if not path:
            continue
        i = _lora_info(path)
        label = f"{f} {i['name']} {' '.join(i['tags'])}"
        if _NEVER.search(label) or any(s in label.lower() for s in skip):
            continue
        if (_UTILITY.search(f) and not allow_utility) or f.replace("\\", "/").startswith("trained/"):
            continue
        in_dir = BASE_DIRS.get(base_choice) and f.replace("\\", "/").startswith(BASE_DIRS[base_choice])
        if allowed is not None and not in_dir and not any(i["base"].lower().startswith(a) for a in allowed):
            continue
        out[f] = i
    return out


class OllamaLoraPicker:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "prompt": ("STRING", {"forceInput": True, "tooltip": "The finished prompt (from the writer)."}),
                "enabled": ("BOOLEAN", {"default": True, "label_on": "AI picks LoRAs", "label_off": "off (pass-through)"}),
                "llm": (_list_models(DEFAULT_URL), {"tooltip": "Ollama model that does the choosing."}),
                "lora_base": (list(BASES), {"tooltip": "Only offer LoRAs made for this base model."}),
                "max_loras": ("INT", {"default": 2, "min": 1, "max": 20}),
                "exclude": ("STRING", {"default": "wan2.2, lightx2v, NSFW-22",
                                       "tooltip": "Comma list: never pick LoRAs whose name contains these."}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1}),
                "keep_model_loaded": (list(KEEP_ALIVE),),
            },
            "optional": {
                "guidelines": ("STRING", {"forceInput": True, "tooltip": "Your original idea (helps the choice)."}),
                "ollama_url": ("STRING", {"default": DEFAULT_URL}),
                "mode": (MODES, {"default": MODES[0], "tooltip":
                         "match my prompt = AI picks LoRAs that fit the prompt. surprise me = random LoRAs from "
                         "your library (seeded; change the seed or press 🎲 for others). match + 1 surprise = both."}),
                "my_loras": ("STRING", {"default": "", "multiline": True, "tooltip":
                             "LoRAs you want, one per line: file @ strength [trigger; trigger]. Fill it with ➕ Add in "
                             "the LoRAs sidebar. When this (or the 📋 Recipe LoRAs box) has LoRAs, ONLY those are used."}),
                "weights": (WEIGHTS, {"default": WEIGHTS[0], "tooltip":
                            "For your/recipe LoRAs: let the AI set each weight for this prompt, or keep the listed ones."}),
                # filled automatically from the 📋 Recipe LoRAs node when you queue (web/lora_tools.js)
                "recipe_loras": ("STRING", {"forceInput": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "prompt", "picked")
    FUNCTION = "pick"
    CATEGORY = "prompt/ollama"
    DESCRIPTION = "The AI chooses useful LoRAs from your library for this prompt and adds their trigger words."

    @classmethod
    def VALIDATE_INPUTS(cls, llm):
        return True

    def _parse_listed(self, text, cat, report, reason):
        """Lines 'file-or-name @ strength [trig; trig]' (my_loras / recipe) -> pick dicts. Any installed LoRA works."""
        out, cat_all = [], None
        for line in (text or "").splitlines():
            m = re.match(r"\s*(.+?)\s*(?:@\s*(-?[\d.]+))?\s*(?:\[(.*)\])?\s*$", line)
            if not m or not m.group(1).strip():
                continue
            name = m.group(1).strip()
            if cat_all is None:
                cat_all = _catalog("Any (no filter)", "", allow_utility=True)  # your own picks may be tool LoRAs
            f = name if name in cat_all else None
            if not f:  # recipe names are bare stems: match by file name
                stem = os.path.splitext(os.path.basename(name.replace("\\", "/")))[0].lower()
                f = next((k for k in cat_all if os.path.splitext(os.path.basename(k))[0].lower() == stem), None)
            if not f:
                report.append(f"{name}: skipped (not installed, or an age/private/tool LoRA)")
                continue
            cat.setdefault(f, cat_all[f])
            trig = [t.strip() for t in (m.group(3) or "").split(";") if t.strip()]
            out.append({"file": f, "strength": float(m.group(2) or 0.8), "triggers": trig, "reason": reason,
                        "_mine": True})
        return out

    def _ai_weights(self, picks, cat, prompt, guidelines, llm, url, keep, seed, report):
        """The AI sets each chosen LoRA's weight (and trigger words) for this prompt."""
        lines = []
        for i in picks:
            c = cat[i["file"]]
            kind = "slider" if c["slider"] or c["body"] else "style" if c["style"] else (
                "character" if c["character"] else "concept/look")
            lines.append(f"- file: {i['file']} | what: {c['name'] or i['file']} | kind: {kind} | listed strength: "
                         f"{i['strength']:g} | triggers: {'; '.join(c['triggers']) or '(none needed)'} | about: "
                         f"{c['about'][:160] or '-'}")
        system = (
            "You set LoRA strengths for one Stable Diffusion image. The user already chose these LoRAs; use ALL of "
            "them. For each, choose the strength that best serves THIS prompt: start from the listed strength, raise "
            "it when the prompt leans into what the LoRA does, lower it when it should only be a light touch or would "
            "fight the prompt or another LoRA (e.g. two styles: keep one lower).\n"
            "Ranges: style 0.3-1.0; concept/look/character 0.4-1.1; sliders -2.0 to 2.0 (keep the listed sign "
            "unless the prompt clearly asks for the opposite trait).\n"
            "Also choose the trigger words to add, copied from that LoRA's triggers, only the ones that fit this "
            "image ([] if none are needed). Give a short reason. All characters are adults.\n"
            'Reply ONLY JSON: {"loras": [{"file": "...", "strength": 0.8, "triggers": ["..."], "reason": "..."}]}\n\n'
            "Chosen LoRAs:\n" + "\n".join(lines))
        user = {"role": "user", "content": (f"Idea: {guidelines.strip()}\n" if guidelines and guidelines.strip() else "")
                + f"Prompt: {prompt}"}
        schema = {"type": "object", "properties": {"loras": {"type": "array", "items": {
            "type": "object", "properties": {"file": {"type": "string"}, "strength": {"type": "number"},
                                             "triggers": {"type": "array", "items": {"type": "string"}},
                                             "reason": {"type": "string"}},
            "required": ["file", "strength", "triggers", "reason"]}}}, "required": ["loras"]}
        try:
            _, data = _chat(url, llm, system, user, schema, keep, 0.2, seed)
        except Exception as e:
            report.append(f"(AI weights failed, using the listed ones: {str(e)[:120]})")
            return picks
        ai = {x.get("file"): x for x in (data or {}).get("loras", []) if isinstance(x, dict)}
        out = []
        for i in picks:
            x = ai.get(i["file"])
            if not x:
                out.append(i)
                continue
            c = cat[i["file"]]
            lo, hi = ((-2.0, 2.0) if c["slider"] or c["body"] else (0.3, 1.0) if c["style"] else (0.4, 1.1))
            try:
                st = max(lo, min(hi, float(x.get("strength", i["strength"]))))
            except (TypeError, ValueError):
                st = i["strength"]
            if (c["slider"] or c["body"]) and i["strength"] * st < 0 and abs(i["strength"]) > 0.05:
                st = -st  # sliders keep the direction you set
            trig = [t for t in x.get("triggers") or [] if isinstance(t, str)]
            out.append({**i, "strength": round(st, 2),
                        "triggers": trig if trig or not i["triggers"] else i["triggers"],
                        "_ai_trig": True,
                        "reason": f"{i['reason']} · listed {i['strength']:g} → AI {st:.2f}: {x.get('reason', '')}"})
        return out

    def pick(self, model, clip, prompt, enabled, llm, lora_base, max_loras, exclude, seed,
             keep_model_loaded, guidelines="", ollama_url=DEFAULT_URL, mode=MODES[0], my_loras="",
             weights=WEIGHTS[0], recipe_loras=""):
        if not enabled:
            return {"ui": {"text": ["(LoRA picker off)"]}, "result": (model, clip, prompt, "(off)")}
        import comfy.sd
        import comfy.utils
        import folder_paths
        cat = _catalog(lora_base, exclude)
        report, text = [], (prompt + " " + (guidelines or "")).lower()
        keep = KEEP_ALIVE[keep_model_loaded]

        # 1) LoRAs YOU chose (➕ my_loras and/or a 📋 recipe): use exactly those; the AI only sets weights
        mine, seen_f = [], set()
        for i in (self._parse_listed(my_loras, cat, report, "➕ your pick")
                  + self._parse_listed(recipe_loras, cat, report, "📋 recipe")):
            if i["file"] not in seen_f:
                seen_f.add(i["file"])
                mine.append(i)
        if mine:
            label = "your LoRAs · " + ("AI weights" if weights == WEIGHTS[0] else "listed weights")
            picks = (self._ai_weights(mine, cat, prompt, guidelines, llm, ollama_url, keep, seed, report)
                     if weights == WEIGHTS[0] else mine)
        else:
            # 2) nothing chosen: the AI picks (match / surprise), as before
            label = mode
            if not cat:
                msg = f"(no {lora_base} LoRAs installed)"
                return {"ui": {"text": [msg]}, "result": (model, clip, prompt, msg)}
            lines = [f"- file: {f} | what: {i['name'] or f} | tags: {', '.join(i['tags']) or '-'}"
                     f" | triggers: {', '.join(i['triggers']) or '-'} | about: {i['about'] or '-'}" for f, i in cat.items()]
            ai_max = max_loras - 1 if mode == MODES[2] and max_loras > 1 else max_loras
            system = (
                "You choose LoRAs (small add-on models) for a Stable Diffusion image.\n"
                f"Pick at most {ai_max} LoRAs from the list that clearly help depict the prompt. "
                "Picking none is fine and often right.\n"
                "Rules: character LoRAs only if that exact character is in the prompt; style LoRAs only "
                "if that style fits; concept/pose/clothing LoRAs only if the prompt contains that concept; "
                "body sliders only if the prompt asks for that body trait. Never pick two LoRAs that do the same job.\n"
                "Strength: set it for THIS prompt: 0.6-0.9 for most LoRAs, 0.4-0.6 for strong style LoRAs, 0.5-2.0 "
                "for sliders (higher = more of the trait); stronger when the prompt is all about that LoRA's thing.\n"
                "For each pick, copy the trigger words that fit this image from its 'triggers' "
                "(e.g. only the outfit that matches; for characters always include the base trigger).\n"
                "Use the exact file names from the list. All characters are adults.\n"
                'Reply ONLY with JSON: {"loras": [{"file": "...", "strength": 0.8, "triggers": ["..."], '
                '"reason": "..."}]}\n\n'
                "Available LoRAs:\n" + "\n".join(lines))
            user = {"role": "user", "content": (f"Idea: {guidelines.strip()}\n" if guidelines and guidelines.strip() else "")
                    + f"Prompt: {prompt}"}
            schema = {"type": "object", "properties": {"loras": {"type": "array", "items": {
                "type": "object", "properties": {"file": {"type": "string"}, "strength": {"type": "number"},
                                                 "triggers": {"type": "array", "items": {"type": "string"}},
                                                 "reason": {"type": "string"}},
                "required": ["file", "strength", "triggers", "reason"]}}}, "required": ["loras"]}
            data = None
            if mode != MODES[1]:
                _, data = _chat(ollama_url, llm, system, user, schema, keep, 0.2, seed)
            picks, seen = [], set()
            for i in (data or {}).get("loras", []):
                f = i.get("file")
                if f not in cat or f in seen:
                    continue
                seen.add(f)
                ok, why = _relevant(f, cat[f], text)
                if ok:
                    picks.append(i)
                else:
                    report.append(f"{f}: skipped ({why})")
            picks = picks[:ai_max]
            if mode != MODES[0]:  # 🎲 random picks, seeded; NSFW library on purpose (user, 2026-12-14)
                import random
                rng = random.Random(seed)
                pool = sorted(f for f, i in cat.items() if not i["character"] and f not in seen)
                rng.shuffle(pool)
                want = max_loras - len(picks) if mode == MODES[1] else 1
                styles = sum(1 for i in picks if cat[i["file"]]["style"])
                for f in pool:
                    if want <= 0:
                        break
                    if cat[f]["style"] and styles >= 1:  # one art style at a time
                        continue
                    styles += cat[f]["style"]
                    picks.append({"file": f, "strength": 0.6 if cat[f]["style"] else 0.8 if cat[f]["slider"] else 0.75,
                                  "triggers": [], "reason": "🎲 surprise pick"})
                    want -= 1
            picks = picks[:max_loras]

        if any(cat[i["file"]]["character"] for i in picks):
            dropped = [i["file"] for i in picks if cat[i["file"]]["sexual"]]
            picks = [i for i in picks if not cat[i["file"]]["sexual"]]
            report += [f"{f}: skipped (explicit LoRAs are not combined with character LoRAs)" for f in dropped]
        chosen, triggers = [], []
        for item in picks:
            f = item.get("file", "")
            if f in chosen:
                continue
            s = max(-2.0, min(2.0, float(item.get("strength", 0.8))))
            path = folder_paths.get_full_path_or_raise("loras", f)
            if path not in _lora_cache:
                if len(_lora_cache) >= 8:  # keep RAM bounded
                    _lora_cache.pop(next(iter(_lora_cache)))
                _lora_cache[path] = comfy.utils.load_torch_file(path, safe_load=True)
            model, clip = comfy.sd.load_lora_for_models(model, clip, _lora_cache[path], s, s)
            chosen.append(f)
            have = cat[f]["triggers"]
            want = [t.strip() for t in item.get("triggers") or [] if isinstance(t, str) and t.strip()]
            if item.get("_mine") and not item.get("_ai_trig"):
                use = want or have[:1]            # your listed triggers
            else:                                  # AI-chosen: only real triggers of this LoRA
                use = [t for t in want if any(t.lower() in h.lower() or h.lower() in t.lower() for h in have)]
                if not use and not item.get("_ai_trig"):
                    use = have[:1]
            triggers += [t for t in use if t.lower() not in prompt.lower() and t not in triggers]
            i = cat[f]
            report.append(f"✅ {i['name'] or f} @ {s:g} — {item.get('reason', '')}\n"
                          f"   file: {f}\n"
                          f"   trigger words added: {', '.join(use) if use else '(none needed)'}"
                          + (f"\n   about: {i['about'][:140]}" if i["about"] else ""))
        if triggers:
            prompt = _strip_minor(prompt.rstrip(", ") + ", " + ", ".join(triggers), tags=True)
        text = ((f"[{label}]\n" + "\n".join(report)) if report else
                "(no LoRAs for this base apart from character LoRAs)" if mode == MODES[1] else
                "(AI picked no LoRAs for this prompt)")
        print("[ollama-prompter] LoRA picker:", "; ".join(f"{f}@{p['strength']}" for f, p in
                                                      zip(chosen, [x for x in picks if x["file"] in chosen])) or "none")
        return {"ui": {"text": [text]}, "result": (model, clip, prompt, text)}


NODE_CLASS_MAPPINGS = {"OllamaPromptWriter": OllamaPromptWriter, "OllamaLoraPicker": OllamaLoraPicker}
NODE_DISPLAY_NAME_MAPPINGS = {"OllamaPromptWriter": "🤖 Ollama Prompt Writer",
                              "OllamaLoraPicker": "🤖 AI LoRA Picker"}

# sidebar tab "📚 Models" -> LoRA Manager pages (web/model_links.js)
WEB_DIRECTORY = "./web"


# ---------------------------------------------------------------------------
# AI prompt capture (2026-12-05, for the Civitai uploader).
# The writer/picker build the prompt at run time, so the final text is not in the PNG's "prompt" graph.
# We remember each writer/picker result keyed by (node id, its inputs) and, when SaveImage writes a PNG,
# add an "ai_prompt" text chunk: {"<node id>": {"class": ..., "outputs": [...], "loras": [[file, strength]]}}.
# Keyed by inputs, so it is still right when ComfyUI reuses a cached writer result without re-running it.
# ---------------------------------------------------------------------------
import json as _json
import re as _re

_AI_REG = {}          # (node_id, inputs_sig) -> entry
_AI_REG_MAX = 300


def _ai_sig(graph, node_id):
    try:
        return _json.dumps(graph[str(node_id)]["inputs"], sort_keys=True, default=str)
    except Exception:
        return None


def _ai_record(cls_name, node_id, graph, res):
    if node_id is None or not isinstance(graph, dict):
        return
    sig = _ai_sig(graph, node_id)
    if sig is None:
        return
    outs = res.get("result") if isinstance(res, dict) else res
    outs = [o if isinstance(o, str) else None for o in (outs or ())]
    entry = {"class": cls_name, "outputs": outs}
    if cls_name == "OllamaLoraPicker" and len(outs) > 3 and outs[3]:
        loras, st = [], None
        for line in outs[3].splitlines():   # report: "✅ Name @ 0.8 — why", then "   file: krea2/x.safetensors"
            m = _re.match(r"^✅ .+? @ (-?[\d.]+(?:e-?\d+)?)(?: —|$)", line)
            if m:
                st = float(m.group(1))
            elif st is not None and line.strip().startswith("file: "):
                loras.append([line.strip()[len("file: "):], st])
                st = None
        entry["loras"] = loras
    if len(_AI_REG) >= _AI_REG_MAX:
        _AI_REG.pop(next(iter(_AI_REG)))
    _AI_REG[(str(node_id), sig)] = entry


def _ai_wrap(cls, fname):
    orig_fn = getattr(cls, fname)
    orig_it = cls.INPUT_TYPES

    def run(self, *a, ai_node_id=None, ai_graph=None, **kw):
        res = orig_fn(self, *a, **kw)
        try:
            _ai_record(cls.__name__, ai_node_id, ai_graph, res)
        except Exception as e:  # never break generation over metadata
            print("[ollama-prompter] ai_prompt capture failed:", e)
        return res

    def input_types(c):
        d = orig_it()
        d.setdefault("hidden", {}).update({"ai_node_id": "UNIQUE_ID", "ai_graph": "PROMPT"})
        return d

    setattr(cls, fname, run)
    cls.INPUT_TYPES = classmethod(input_types)


_ai_wrap(OllamaPromptWriter, "write")
_ai_wrap(OllamaLoraPicker, "pick")


def _ai_patch_saveimage():
    import nodes as _nodes
    orig = _nodes.SaveImage.save_images
    if getattr(orig, "_ai_patched", False):
        return

    def save_images(self, images, filename_prefix="ComfyUI", prompt=None, extra_pnginfo=None, **kw):
        try:
            if isinstance(prompt, dict):
                ai = {}
                for nid, node in prompt.items():
                    if node.get("class_type") in ("OllamaPromptWriter", "OllamaLoraPicker"):
                        e = _AI_REG.get((str(nid), _ai_sig(prompt, nid)))
                        if e:
                            ai[str(nid)] = e
                if ai:
                    extra_pnginfo = dict(extra_pnginfo or {})
                    extra_pnginfo["ai_prompt"] = ai
        except Exception as e:
            print("[ollama-prompter] ai_prompt stamp failed:", e)
        return orig(self, images, filename_prefix=filename_prefix, prompt=prompt, extra_pnginfo=extra_pnginfo, **kw)

    save_images._ai_patched = True
    _nodes.SaveImage.save_images = save_images


try:
    _ai_patch_saveimage()
except Exception as _e:
    print("[ollama-prompter] could not patch SaveImage:", _e)


# Videos (2026-12-18): SaveVideo writes extra_pnginfo + prompt as container tags; add "ai_prompt" there too,
# so a video keeps its AI-written picture/motion prompts like a PNG does (Civitai upload reads it).
def _ai_for_graph(prompt):
    ai = {}
    if isinstance(prompt, dict):
        for nid, node in prompt.items():
            if isinstance(node, dict) and node.get("class_type") in ("OllamaPromptWriter", "OllamaLoraPicker"):
                e = _AI_REG.get((str(nid), _ai_sig(prompt, nid)))
                if e:
                    ai[str(nid)] = e
    return ai


def _ai_patch_video():
    from comfy_api.latest._input_impl import video_types as _vt
    for cname in ("VideoFromFile", "VideoFromComponents", "VideoFromList"):
        cls = getattr(_vt, cname, None)
        orig = getattr(cls, "save_to", None)
        if orig is None or getattr(orig, "_ai_patched", False):
            continue

        def make(orig):
            def save_to(self, path, *a, metadata=None, **kw):
                try:
                    if isinstance(metadata, dict) and "ai_prompt" not in metadata:
                        ai = _ai_for_graph(metadata.get("prompt"))
                        if ai:
                            metadata = dict(metadata, ai_prompt=ai)
                except Exception as e:
                    print("[ollama-prompter] video ai_prompt stamp failed:", e)
                return orig(self, path, *a, metadata=metadata, **kw)
            save_to._ai_patched = True
            return save_to
        cls.save_to = make(orig)


try:
    _ai_patch_video()
except Exception as _e:
    print("[ollama-prompter] could not patch video saving:", _e)


# --- ⚡ Speed / 💎 Quality model switch (2026-12-12) ---
try:
    from .speed_quality import NODE_CLASS_MAPPINGS as _SQ_N, NODE_DISPLAY_NAME_MAPPINGS as _SQ_D
    NODE_CLASS_MAPPINGS.update(_SQ_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SQ_D)
except Exception as _e:
    print("[ollama-prompter] speed/quality switch failed to load:", _e)

# --- 🖼 Load Recent Generation: output images from ALL subfolders, newest first (2026-12-12) ---
try:
    from .recent_images import NODE_CLASS_MAPPINGS as _RI_N, NODE_DISPLAY_NAME_MAPPINGS as _RI_D
    NODE_CLASS_MAPPINGS.update(_RI_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_RI_D)
except Exception as _e:
    print("[ollama-prompter] recent-generation loader failed to load:", _e)


# ---------------------------------------------------------------------------
# 🧩 LoRA guide (2026-12-14): the sidebar's LoRA list + "ask the AI which LoRAs" (web/lora_tools.js).
# Same catalog the picker uses: no age/child LoRAs, no private trained/ LoRAs, no tool LoRAs.
# ---------------------------------------------------------------------------
def _guide_base(i):
    b = (i.get("base") or "").lower()
    for name, keys in BASES.items():
        if keys and any(b.startswith(k) for k in keys):
            return name
    return i.get("base") or "Unknown"


def _guide_list():
    out = []
    for f, i in sorted(_catalog("Any (no filter)", "").items(), key=lambda x: x[0].lower()):
        for name, d in BASE_DIRS.items():
            if f.replace("\\", "/").startswith(d) and not i.get("base"):
                i["base"] = name
        kind = ("character" if i["character"] else "slider" if i["slider"] or i["body"] else
                "style" if i["style"] else "concept")
        out.append({"file": f, "name": i["name"] or os.path.splitext(os.path.basename(f))[0], "base": _guide_base(i),
                    "kind": kind, "explicit": i["sexual"], "triggers": i["triggers"], "about": i["about"],
                    "tags": i["tags"][:6], "url": i.get("url", "")})
    return out


try:
    from aiohttp import web as _web
    from server import PromptServer as _PS

    @_PS.instance.routes.get("/ollama_prompter/lora_guide")
    async def _route_lora_guide(request):
        import asyncio
        items = await asyncio.get_running_loop().run_in_executor(None, _guide_list)
        return _web.json_response({"loras": items, "bases": [b for b in BASES if BASES[b]]})

    def _suggest(idea, base):
        items = [x for x in _guide_list() if base in ("", "Any", None) or x["base"] == base]
        if not items:
            return {"error": f"No {base} LoRAs installed."}
        lines = [f"- file: {x['file']} | what: {x['name']} | kind: {x['kind']} | triggers: "
                 f"{'; '.join(x['triggers'])[:160] or '(none needed)'} | about: {x['about'][:120] or '-'}"
                 for x in items]
        system = ("You help someone choose LoRAs (add-on models) for a Stable Diffusion image from THEIR library.\n"
                  "Suggest 2-5 LoRAs from the list that would make the idea look great, mixing kinds (e.g. one "
                  "style + one detail/concept). NSFW LoRAs are welcome. Never two styles that fight. Characters only if "
                  "the idea names them.\n"
                  "For each give a strength (0.4-0.6 style, 0.6-0.9 others, sliders 0.5-2), the trigger words to put "
                  "in the prompt (copied from its triggers, or [] if none needed), and a short plain reason.\n"
                  "Also write one improved prompt that uses those trigger words. All characters are adults.\n"
                  'Reply ONLY JSON: {"loras":[{"file":"...","strength":0.7,"triggers":["..."],"why":"..."}],'
                  '"prompt":"..."}\n\nLibrary:\n' + "\n".join(lines))
        schema = {"type": "object", "properties": {
            "loras": {"type": "array", "items": {"type": "object", "properties": {
                "file": {"type": "string"}, "strength": {"type": "number"},
                "triggers": {"type": "array", "items": {"type": "string"}}, "why": {"type": "string"}},
                "required": ["file", "strength", "triggers", "why"]}},
            "prompt": {"type": "string"}}, "required": ["loras", "prompt"]}
        models = _list_models(DEFAULT_URL)
        llm = next((m for m in models if "qwen3.8-uncensored" in m), models[0] if models else "")
        _, data = _chat(DEFAULT_URL, llm, system, {"role": "user", "content": "Idea: " + idea}, schema, 0, 0.5,
                        __import__("random").randint(0, 2**31 - 1))
        by = {x["file"]: x for x in items}
        picks = []
        for p in (data or {}).get("loras", [])[:5]:
            x = by.get(p.get("file"))
            if not x or any(q["file"] == x["file"] for q in picks):
                continue
            trig = [t for t in p.get("triggers") or [] if any(t.lower() in h.lower() for h in x["triggers"])]
            picks.append({**x, "strength": max(-2.0, min(2.0, float(p.get("strength", 0.7)))),
                          "use_triggers": trig or x["triggers"][:1], "why": p.get("why", "")})
        if any(p["character"] if "character" in p else p["kind"] == "character" for p in picks):
            picks = [p for p in picks if not p["explicit"]]
        prompt = _strip_minor((data or {}).get("prompt", ""), tags=False) if data else ""
        return {"loras": picks, "prompt": prompt, "llm": llm}

    @_PS.instance.routes.post("/ollama_prompter/lora_suggest")
    async def _route_lora_suggest(request):
        import asyncio
        body = await request.json()
        idea = str(body.get("idea", "")).strip()[:1000]
        if not idea:
            return _web.json_response({"error": "Type an idea first."})
        try:
            res = await asyncio.get_running_loop().run_in_executor(None, _suggest, idea, body.get("base", ""))
        except Exception as e:
            res = {"error": str(e)[:300]}
        return _web.json_response(res)
except Exception as _e:  # never break the node pack over the sidebar
    print("[ollama-prompter] LoRA guide routes not loaded:", _e)

# --- 🔎 Image → Prompt: reverse-engineer an image's prompt (2026-12-14) ---
try:
    from .image_to_prompt import NODE_CLASS_MAPPINGS as _IP_N, NODE_DISPLAY_NAME_MAPPINGS as _IP_D
    NODE_CLASS_MAPPINGS.update(_IP_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_IP_D)
except Exception as _e:
    print("[ollama-prompter] image to prompt failed to load:", _e)

# --- 🧑 Scene Face Swap: face source + guard (2026-12-14) ---
try:
    from .scene_swap import NODE_CLASS_MAPPINGS as _SS_N, NODE_DISPLAY_NAME_MAPPINGS as _SS_D
    NODE_CLASS_MAPPINGS.update(_SS_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SS_D)
except Exception as _e:
    print("[ollama-prompter] scene face swap failed to load:", _e)

# --- 🖼 Load Image (newest generations first) (2026-12-14) ---
try:
    from .load_newest import NODE_CLASS_MAPPINGS as _LN_N, NODE_DISPLAY_NAME_MAPPINGS as _LN_D
    NODE_CLASS_MAPPINGS.update(_LN_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_LN_D)
except Exception as _e:
    print("[ollama-prompter] load newest failed to load:", _e)


# --- 🎛️ NSFW Scene Options (2026-12-18) ---
try:
    from .scene_options import NODE_CLASS_MAPPINGS as _SO_N, NODE_DISPLAY_NAME_MAPPINGS as _SO_D
    NODE_CLASS_MAPPINGS.update(_SO_N)
    NODE_DISPLAY_NAME_MAPPINGS.update(_SO_D)
except Exception as _e:
    print("[ollama-prompter] scene options failed to load:", _e)

try:
    from . import recipe_feed as _recipe_feed  # 📋 recipe -> picker for mobile/API jobs (2026-12-15)
except Exception as _e:
    print("[ollama-prompter] recipe feed failed to load:", _e)

try:
    from .geninfo_bake import NODE_CLASS_MAPPINGS as _GB_N, NODE_DISPLAY_NAME_MAPPINGS as _GB_D
    NODE_CLASS_MAPPINGS.update(_GB_N); NODE_DISPLAY_NAME_MAPPINGS.update(_GB_D)
except Exception as _e:
    print("[ollama-prompter] geninfo_bake failed to load:", _e)

try:
    from .face_copy_guard import NODE_CLASS_MAPPINGS as _FC_N, NODE_DISPLAY_NAME_MAPPINGS as _FC_D
    NODE_CLASS_MAPPINGS.update(_FC_N); NODE_DISPLAY_NAME_MAPPINGS.update(_FC_D)
except Exception as _e:
    print("[ollama-prompter] face_copy_guard failed to load:", _e)

# --- 🏆 Score my last generations: vision AI scores quality / anatomy / hotness (2026-12-22) ---
try:
    from .score_generations import NODE_CLASS_MAPPINGS as _SG_N, NODE_DISPLAY_NAME_MAPPINGS as _SG_D
    NODE_CLASS_MAPPINGS.update(_SG_N); NODE_DISPLAY_NAME_MAPPINGS.update(_SG_D)
except Exception as _e:
    print("[ollama-prompter] generation scorer failed to load:", _e)

# --- 📝 Scene prompt (no AI): scene options + your words -> image prompt without Ollama (2026-12-23) ---
try:
    from .scene_prompt import NODE_CLASS_MAPPINGS as _SP_N, NODE_DISPLAY_NAME_MAPPINGS as _SP_D
    NODE_CLASS_MAPPINGS.update(_SP_N); NODE_DISPLAY_NAME_MAPPINGS.update(_SP_D)
except Exception as _e:
    print("[ollama-prompter] scene prompt failed to load:", _e)


# --- soft fail for shared copies: no Ollama / model not pulled → the workflow still runs (2026-12-18) ---
def _soft(cls, fn, fallback):
    orig = getattr(cls, fn)
    def wrapped(self, *a, **k):
        try:
            return orig(self, *a, **k)
        except Exception as e:
            msg = (f"[ollama-prompter] {cls.__name__} skipped: {e}. Is Ollama running at 127.0.0.1:11434 and is the "
                   f"model pulled (ollama pull <name>)? Continuing without AI.")
            print(msg)
            return fallback(e, msg, *a, **k)
    setattr(cls, fn, wrapped)

def _writer_fallback(e, msg, *a, guidelines="", **k):
    g = (guidelines or "").strip() or "a beautiful adult woman, realistic photo"
    return {"ui": {"text": [msg]}, "result": (g, "", guidelines or "")}

def _picker_fallback(e, msg, *a, model=None, clip=None, prompt="", **k):
    return {"ui": {"text": [msg]}, "result": (model, clip, prompt, "(AI LoRA picker skipped: " + str(e)[:200] + ")")}

try:
    _soft(OllamaPromptWriter, "write", _writer_fallback)
    _soft(OllamaLoraPicker, "pick", _picker_fallback)
except Exception as _e:
    print("[ollama-prompter] soft-fail setup failed:", _e)
