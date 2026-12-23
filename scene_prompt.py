"""📝 Scene prompt (no AI) (Claude, 2026-12-23): builds the image prompt from the 🎛️ Scene options picker and your
own words, without Ollama. Each option left on auto uses its line in `defaults` ("option id: text"); a pick replaces
it. Writer-only wording in the option texts is dropped: notes in brackets, sentences about "the prompt"/"options",
and "never/no ..." clauses (image models draw every word, so negations backfire). Adults-only guard at the end,
like the AI writers."""
import re

try:
    from .scene_options import load_options, _gpu_held, _wait_for_gpu
except ImportError:          # offline self-test
    from scene_options import load_options, _gpu_held, _wait_for_gpu

MINOR_RX = re.compile(r"\b(teen\w*|loli\w*|shota\w*|child\w*|kid|kids|underage|preteen|schoolgirl\w*|young girl|"
                      r"little girl|(?:1[0-7]|[1-9])[\s-]*(?:years?|yrs?)[\s-]*old)\b", re.I)
AGE_RX = re.compile(r"\bage[ds]?\s*(?:of\s*)?(?:1[0-7]|[1-9])\b(?:\s*(?:-|to)\s*\d{1,2}\b)?", re.I)   # "aged 12 - 17" -> "aged 21"
META_RX = re.compile(r"\b(?:in the prompt|write|options?|pick|describe it as|use the words?|first act)\b|^If ", re.I)
NEG_RX = re.compile(r"[,;]?\s*(?:\b(?:with|and)\s+)?\b(?:never|no|not)\b[^,.;:]*", re.I)
FUTA_IF = "If she is a futanari or femboy, "

SUBJECT = ("A photorealistic glamour photo of a strikingly beautiful 20-year-old white model with a very pretty "
           "feminine face, soft makeup, fair flawless porcelain skin and a smooth, completely hairless body.")
DEFAULTS = """hair: long silky flowing hair
latex: she wears a skin-tight shiny latex outfit with open cutouts that leave her breasts, pussy and ass bare
latex_color: glossy black latex
oil: her skin is oiled, glossy and shiny all over
breasts: full perky natural breasts"""
STYLE = "Strict photorealism, professional glamour photography, soft flattering light, sharp focus, high detail."


def _sentence(s):
    s = " ".join(s.split()).strip(" ,;").lstrip(":").strip()   # a trailing ":" stays (motion prefix)
    return s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?", ":")) else ".") if s else ""


def _clean(t, has_cock):
    t = re.sub(r"\s*\([^()]*\)", "", t)                          # writer notes in brackets
    t = re.sub(r"\s*\b(?:from|in|as in) the defaults\b", "", t)
    t = re.sub(r"\n\s*-\s*", " ", t)                              # sub-bullets of group acts
    t = re.sub(r"^[A-Z][^:\n]{0,45}:\s*", "", t.strip())         # "Hair: " / "Act: " / "Acts, all at ...:" label
    m = re.match(r"([\w' -]{1,25}):\s+", t)                      # "missionary: she lies" -> "Missionary, she lies"
    if m:                                                         # ("large: a large, thick penis" -> "a large, ...")
        rest = t[m.end():]
        t = rest if m.group(1).lower() in rest.lower() else f"{m.group(1)}, {rest}"
    keep = []
    for s in re.split(r"(?<=[.!?])\s+", t):
        if s.startswith(FUTA_IF):
            if not has_cock:
                continue
            s = s[len(FUTA_IF):]
        if META_RX.search(s):
            continue
        s = NEG_RX.sub("", s)
        s = re.sub(r"\s+([,.;:])", r"\1", s)
        s = re.sub(r"[,;:]\s*(?=[,.;:])", "", s)
        keep.append(_sentence(s))
    return " ".join(k for k in keep if k)


def parse(guidelines, cfg):
    """guidelines text from NSFWSceneOptions -> (idea, {option id: line}) by matching the choices' own texts."""
    head = cfg.get("header", "USER OPTIONS:")
    idea, _, block = (guidelines or "").partition(head)
    picked = {}
    for line in re.split(r"\n- ", "\n" + block.strip()) if block.strip() else []:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Acts, all at the same time"):
            picked["position"] = (line, None)
            continue
        for opt in cfg.get("options", []):
            ch = next((c for c in opt.get("choices", []) if c.get("text") and line.startswith(c["text"])), None)
            if ch:
                picked[opt["id"]] = (line, ch["id"])
                break
    return idea.strip(), picked


def compose(guidelines, subject=SUBJECT, defaults=DEFAULTS, style=STYLE, cfg=None):
    cfg = cfg or load_options()
    idea, picked = parse(guidelines, cfg)
    dflt = dict(l.split(":", 1) for l in (defaults or "").splitlines() if ":" in l)
    dflt = {k.strip(): v.strip() for k, v in dflt.items() if v.strip()}
    sel = {k: v[1] for k, v in picked.items()}
    cock = next((o for o in ("futa", "femboy") if sel.get(o) == "on"), None)
    if cock and "position" in picked:
        ch = next(c for o in cfg["options"] if o["id"] == cock for c in o["choices"] if c["id"] == "on")
        if sel["position"] in (ch.get("with_position") or {}):
            del picked["position"]           # the futa/femboy line already has this act (anal version)
        else:                                # the writer rule: with a cock of her own, vaginal sex becomes anal
            picked["position"] = (picked["position"][0].replace("pussy", "ass"), sel["position"])
    if cock == "femboy":
        dflt.pop("breasts", None)            # the femboy text sets small breasts unless a size is picked
    parts = [_sentence(subject), _sentence(idea)]
    for opt in cfg.get("options", []):
        oid = opt["id"]
        if oid in picked:
            line = picked[oid][0]
            parts.append(_sentence(dflt[oid]) if "as in the defaults" in line and oid in dflt else _clean(line, bool(cock)))
        elif oid in dflt and all(sel.get(o, "auto") in ok for o, ok in (opt.get("requires") or {}).items()):
            parts.append(_sentence(dflt[oid]))
    parts.append(_sentence(style))
    return MINOR_RX.sub("adult", AGE_RX.sub("aged 21", " ".join(p for p in parts if p)))


class NSFWScenePrompt:
    CATEGORY = "ollama-prompter"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    DESCRIPTION = ("No-AI prompt builder: your words + the 🎛️ Scene options picks + the defaults for options left on "
                   "auto. Edit subject / defaults / style freely; clear them to use only your own words.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "guidelines": ("STRING", {"forceInput": True, "tooltip": "From 🎛️ Scene options (your idea + picks)."}),
            "subject": ("STRING", {"multiline": True, "default": SUBJECT, "tooltip": "Always first in the prompt."}),
            "defaults": ("STRING", {"multiline": True, "default": DEFAULTS,
                                    "tooltip": "One 'option id: text' per line, used while that option is on auto."}),
            "style": ("STRING", {"multiline": True, "default": STYLE, "tooltip": "Always last in the prompt."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan") if _gpu_held() else ""   # another program holds the GPU: run again so build() waits

    def build(self, guidelines, subject, defaults, style):
        _wait_for_gpu()   # no-AI workflows reach the GPU at once (i2v: the video side may not pass 🎛️ Scene LoRAs)
        return (compose(guidelines, subject, defaults, style),)


NODE_CLASS_MAPPINGS = {"NSFWScenePrompt": NSFWScenePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"NSFWScenePrompt": "📝 Scene prompt (no AI)"}
