"""GPU worker wa AI Video Studio v5 (Kaggle / Colab).

Mabadiliko makubwa ya v5:
  1. SAUTI KWANZA: sauti ya Kiswahili inatengenezwa kabla ya video. Urefu wa kila clip
     unatokana na urefu wa sauti, kwa hiyo maneno hayakatiki. Sentensi ndefu zinagawanywa
     kwenye clips mbili au zaidi (zinaunganishwa kwa fremu ya mwisho).
  2. PICHA YA MWANZO KWA KILA SCENE: SDXL-Turbo inatengeneza picha ya scene (wahusika + tukio,
     seed ileile kwa wahusika walewale), kisha Kandinsky inaifanya video (image-to-video).
     Hii inaboresha muonekano wa mhusika na kufuata maelezo.
  3. Sauti ya model (inayotoa kelele kama maneno) inapunguzwa sana wakati sauti yetu ipo.

Zingine (scenes nyingi, ffmpeg, tafsiri, edge-tts, fallback ya GPU, image-to-video ya mtumiaji)
zimebaki kama v4.
"""
import gc
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import wave
import zlib

import requests

RENDER_URL = os.environ["RENDER_URL"].rstrip("/")
TOKEN = os.environ["WORKER_TOKEN"]
MOCK = os.environ.get("MOCK") == "1"
EXPAND = os.environ.get("EXPAND_PROMPTS") == "1"
TRANSLATE = os.environ.get("TRANSLATE", "1") == "1"
HEAD = {"X-Worker-Token": TOKEN}

# STRATEGY: auto | gpu2_4bit | gpu2_none | offload   (angalia maelezo kwenye README)
STRATEGY = os.environ.get("STRATEGY", "auto")
DTYPE = os.environ.get("DTYPE", "fp16")
STEPS = int(os.environ.get("STEPS", "10"))

MODEL_ID = "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"
SDXL_ID = "stabilityai/sdxl-turbo"
TRANSLATE_ID = "facebook/nllb-200-distilled-600M"
TTS_ID = "facebook/mms-tts-swh"
# TTS_ENGINE: auto (edge kwanza, kisha MMS) | edge | mms
TTS_ENGINE = os.environ.get("TTS_ENGINE", "auto")

# REF_IMAGES: auto (washa ikiwa RAM >= GB 20) | 1 (lazimisha) | 0 (zima)
REF_IMAGES = os.environ.get("REF_IMAGES", "auto")
# START_MODE: auto (picha ya scene kwa kila scene) | chain (fremu ya mwisho tu, kama v4)
START_MODE = os.environ.get("START_MODE", "auto")
# Mwendo wa mdomo kwenye maelezo wakati sauti yetu ipo
TALK_CUE = os.environ.get("TALK_CUE", "1") == "1"
# Sauti ya kelele ya model chini ya sauti yetu (0 = kimya kabisa)
AMBIENT_VOL = float(os.environ.get("AMBIENT_VOL", "0.15"))

FPS = 24
# Ukubwa lazima uwe kigawe cha 32. frames = 4k+1.  (urefu, upana) kwa video ya mlalo.
RESOLUTION = {
    "fast": (224, 384),
    "balanced": (320, 576),
    "high": (480, 832),
}

# STYLE: realistic (chaguo-msingi) | cinematic3d | cartoon   (options.style inabadilisha kwa kazi moja)
STYLE_DEFAULT = os.environ.get("STYLE", "realistic")
STYLES = {
    "realistic": dict(
        video=("Photorealistic live-action footage, real fur and skin texture, natural lighting, "
               "shot on a cinema camera. Not a cartoon, not 3D animation, not an illustration."),
        image="Photorealistic photograph, ultra detailed, real fur texture, natural light."),
    "cinematic3d": dict(
        video="Polished 3D animated film look, natural lighting.",
        image="3D animated film still, detailed, natural light."),
    "cartoon": dict(
        video="Colorful 2D cartoon style, natural lighting.",
        image="Colorful 2D cartoon illustration."),
}
# Hali ya kazi inayoendeshwa (worker inafanya kazi moja kwa wakati)
CURRENT = {"portrait": False, "style": STYLE_DEFAULT}


def style_texts():
    return STYLES.get(CURRENT["style"], STYLES["realistic"])


def resolution(quality):
    """(height, width) kwa ubora uliochaguliwa; wima = tunabadilishana."""
    height, width = RESOLUTION.get(quality, RESOLUTION["fast"])
    return (width, height) if CURRENT["portrait"] else (height, width)


def fit_image(img, width, height):
    """Kata picha ilingane na ukubwa wa video bila kuibana (kichwa kinabaki juu)."""
    from PIL import Image, ImageOps

    return ImageOps.fit(img.convert("RGB"), (width, height),
                        method=Image.LANCZOS, centering=(0.5, 0.3))
FRAMES = {2: 49, 4: 97}           # urefu wa chaguo-msingi kwa scenes zisizo na sauti
MIN_FRAMES = 49
MAX_FRAMES = max(MIN_FRAMES, int(os.environ.get("MAX_FRAMES", "97")))
MAX_FRAMES = 4 * ((MAX_FRAMES - 1) // 4) + 1
LEAD, TAIL, GAP = 0.15, 0.30, 0.25   # kimya kabla/baada ya sauti na kati ya mistari (sekunde)
# Kikomo cha fremu kwa clip moja. Kinashuka kiotomatiki GPU ikiishiwa memory (97 -> 73 -> 49)
# na kinakumbukwa hadi worker izimwe.
FRAME_CAP = {"v": MAX_FRAMES}


def piece_limit():
    """Sauti ya kipande kimoja isizidi hii (ili ipate nafasi ndani ya clip ndefu zaidi)."""
    return (FRAME_CAP["v"] - 1) / float(FPS) - LEAD - TAIL


PITCH = [1.0, 0.85, 1.15, 0.75]  # sauti tofauti kwa wahusika tofauti

pipe = None
ACTIVE_STRATEGY = None


class JobCancelled(Exception):
    """Mtumiaji ameghairi job."""


# ----------------------------------------------------------------------------
# Mawasiliano na Render
# ----------------------------------------------------------------------------
def job_is_cancelled(job_id):
    try:
        response = requests.get(f"{RENDER_URL}/api/jobs/{job_id}", timeout=15)
        if response.status_code == 404:
            return True
        response.raise_for_status()
        return response.json().get("status") == "cancelled"
    except requests.RequestException as exc:
        print("Imeshindikana kuangalia cancellation:", exc, flush=True)
        return False


_last_post = {"t": 0.0}


def report_progress(job_id, done, total, stage, percent=0.0, log=None, force=True):
    """Tuma maendeleo kwa Render (asilimia, hatua, na ujumbe wa logi)."""
    now = time.time()
    if not force and now - _last_post["t"] < 1.2:
        return
    _last_post["t"] = now
    try:
        requests.post(
            f"{RENDER_URL}/api/worker/progress/{job_id}",
            headers=HEAD,
            json={"done": done, "total": total, "stage": stage,
                  "percent": round(percent, 1), "log": log or ""},
            timeout=15,
        )
    except requests.RequestException:
        pass


# ----------------------------------------------------------------------------
# Tafsiri (Kiswahili -> Kiingereza)
# ----------------------------------------------------------------------------
_tr = {"tok": None, "model": None, "failed": False, "cache": {}}


def translate_to_english(text):
    text = (text or "").strip()
    if not text or MOCK or not TRANSLATE or _tr["failed"]:
        return text
    if text in _tr["cache"]:
        return _tr["cache"][text]
    try:
        if _tr["model"] is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            print("Napakia model ya tafsiri...", flush=True)
            _tr["tok"] = AutoTokenizer.from_pretrained(TRANSLATE_ID, src_lang="swh_Latn")
            _tr["model"] = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATE_ID).eval()
        tok, model = _tr["tok"], _tr["model"]
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=256)
        out = model.generate(
            **inputs,
            forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"),
            max_new_tokens=256,
            num_beams=4,
        )
        result = tok.batch_decode(out, skip_special_tokens=True)[0].strip()
        print(f"Tafsiri: {text!r} -> {result!r}", flush=True)
        _tr["cache"][text] = result or text
        return _tr["cache"][text]
    except Exception:
        traceback.print_exc()
        print("Tafsiri imeshindikana; natumia maandishi ya awali.", flush=True)
        _tr["failed"] = True
        return text


# ----------------------------------------------------------------------------
# Sauti ya Kiswahili (TTS)
# ----------------------------------------------------------------------------
_tts = {"tok": None, "model": None, "failed": False}


def _write_wav(path, samples, rate):
    import numpy as np

    data = np.clip(np.asarray(samples, dtype="float32"), -1.0, 1.0)
    pcm = (data * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def _read_wav(path):
    import numpy as np

    with wave.open(path, "rb") as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype("float32") / 32767.0, rate


def _resample(samples, src, dst):
    if src == dst or len(samples) == 0:
        return samples
    import numpy as np

    n = max(1, int(len(samples) * dst / float(src)))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, samples).astype("float32")


_edge = {"voices": None, "failed": False}


def _edge_pick_voices():
    """Chagua sauti ya kike na ya kiume ya Kiswahili (sw-TZ kwanza, kisha sw-KE)."""
    import asyncio

    import edge_tts

    fallback = ["sw-KE-ZuriNeural", "sw-KE-RafikiNeural"]
    try:
        listing = asyncio.run(edge_tts.list_voices())
    except Exception:
        return fallback
    sw = [v for v in listing if str(v.get("Locale", "")).lower().startswith("sw-")]
    sw.sort(key=lambda v: 0 if str(v["Locale"]).lower() == "sw-tz" else 1)
    female = next((v["ShortName"] for v in sw if v.get("Gender") == "Female"), None)
    male = next((v["ShortName"] for v in sw if v.get("Gender") == "Male"), None)
    picked = [female or fallback[0], male or fallback[1]]
    print("Sauti za Kiswahili (Edge):", picked, flush=True)
    return picked


def _edge_line(text, wav_path, speaker_index):
    import asyncio

    import edge_tts

    if _edge["voices"] is None:
        _edge["voices"] = _edge_pick_voices()
    voice = _edge["voices"][speaker_index % len(_edge["voices"])]
    mp3_path = wav_path + ".mp3"
    asyncio.run(edge_tts.Communicate(text, voice).save(mp3_path))
    run_ffmpeg(["-i", mp3_path, "-ar", "24000", "-ac", "1", wav_path])
    os.remove(mp3_path)
    return 24000


def _mms_line(text, wav_path):
    import torch
    from transformers import AutoTokenizer, VitsModel

    if _tts["model"] is None:
        print("Napakia model ya sauti ya Kiswahili (MMS)...", flush=True)
        _tts["tok"] = AutoTokenizer.from_pretrained(TTS_ID)
        _tts["model"] = VitsModel.from_pretrained(TTS_ID).eval()
    tok, model = _tts["tok"], _tts["model"]
    inputs = tok(text.lower(), return_tensors="pt")
    with torch.no_grad():
        wave_out = model(**inputs).waveform[0].cpu().numpy()
    rate = int(model.config.sampling_rate)
    _write_wav(wav_path, wave_out, rate)
    return rate


def _tts_line(text, wav_path, speaker_index=0):
    """Tengeneza sauti ya mstari mmoja. Rudisha (sampling_rate, used_edge)."""
    if MOCK:
        import numpy as np

        rate = 16000
        seconds = max(0.6, min(6.0, 0.06 * len(text)))
        t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
        _write_wav(wav_path, 0.3 * np.sin(2 * np.pi * 220 * t), rate)
        return rate, False

    if TTS_ENGINE in ("auto", "edge") and not _edge["failed"]:
        try:
            return _edge_line(text, wav_path, speaker_index), True
        except Exception:
            traceback.print_exc()
            _edge["failed"] = True
            print("Sauti ya Edge imeshindikana; natumia MMS.", flush=True)
            if TTS_ENGINE == "edge":
                raise
    return _mms_line(text, wav_path), False


def _shift_pitch(src, dst, rate, factor):
    if abs(factor - 1.0) < 0.01:
        shutil.copy(src, dst)
        return
    run_ffmpeg([
        "-i", src,
        "-af", f"asetrate={int(rate * factor)},aresample={rate},atempo={1 / factor:.4f}",
        dst,
    ])


def parse_dialogue(text):
    """'Simba: Habari?\\nChura: Nzuri!' -> [('simba','Habari?'),('chura','Nzuri!')]"""
    lines = []
    for raw in re.split(r"[\n;]+", text or ""):
        raw = raw.strip()
        if not raw:
            continue
        match = re.match(r"^([^:]{1,30}):\s*(.+)$", raw)
        if match:
            lines.append((match.group(1).strip().lower(), match.group(2).strip()))
        else:
            lines.append(("", raw))
    return lines


def synth_piece(text, speaker_index, workdir, tag):
    """Sauti ya kipande kimoja (pitch imebadilishwa kwa mhusika). Rudisha (samples, rate)."""
    raw_wav = os.path.join(workdir, f"{tag}_raw.wav")
    shifted = os.path.join(workdir, f"{tag}.wav")
    rate, used_edge = _tts_line(text, raw_wav, speaker_index)
    if used_edge:
        # Sauti 2 halisi (kike/kiume); wahusika wa 3+ wanabadilishwa pitch kidogo.
        factor = 1.0 if speaker_index < 2 else PITCH[speaker_index % len(PITCH)]
    else:
        factor = PITCH[speaker_index % len(PITCH)]
    _shift_pitch(raw_wav, shifted, rate, factor)
    return _read_wav(shifted)


def _split_half(text):
    """Gawanya sentensi mbili karibu na katikati (penye alama ya uandishi kwanza)."""
    text = text.strip()
    if len(text.split()) < 2:
        return None
    mid = len(text) / 2.0
    best, best_dist = None, None
    for m in re.finditer(r"[,;:.!?…]\s+", text):
        dist = abs(m.end() - mid)
        if best is None or dist < best_dist:
            best, best_dist = m.end(), dist
    if best is None or not (0.25 * len(text) <= best <= 0.75 * len(text)):
        spaces = [m.start() for m in re.finditer(r"\s", text)]
        if not spaces:
            return None
        best = min(spaces, key=lambda p: abs(p - mid))
    left, right = text[:best].strip(), text[best:].strip()
    if not left or not right:
        return None
    return left, right


def fit_pieces(text, speaker_index, workdir, tag, limit, depth=0):
    """Tengeneza sauti; ikizidi `limit` sekunde, gawanya maandishi na jaribu tena."""
    samples, rate = synth_piece(text, speaker_index, workdir, tag)
    if len(samples) / float(rate) <= limit or depth >= 4:
        return [(text, samples, rate)]
    halves = _split_half(text)
    if not halves:
        return [(text, samples, rate)]
    out = []
    for i, part in enumerate(halves):
        out.extend(fit_pieces(part, speaker_index, workdir, f"{tag}{i}", limit, depth + 1))
    return out


def frames_for(seconds):
    """Idadi ya fremu (4k+1) inayotosha sekunde hizi, ndani ya MIN..MAX_FRAMES."""
    n = int(math.ceil(seconds * FPS))
    frames = 4 * int(math.ceil((n - 1) / 4.0)) + 1
    return max(MIN_FRAMES, min(FRAME_CAP["v"], frames))


def make_voice_chunks(dialogue, speakers, workdir, tag):
    """Mazungumzo ya scene -> vipande vya sauti (kila kimoja kinatosha clip moja).

    Rudisha orodha ya dict {wav, seconds, text, names} au None (sauti imeshindikana / hakuna).
    """
    if _tts["failed"]:
        return None
    lines = parse_dialogue(dialogue)
    if not lines:
        return None
    limit = piece_limit()
    try:
        import numpy as np

        pieces, base_rate = [], None
        for li, (name, spoken) in enumerate(lines):
            spoken = re.sub(r"[\"'“”‘’*_]", "", spoken)
            if not spoken.strip():
                continue
            if name not in speakers:
                speakers[name] = len(speakers)
            for txt, samples, rate in fit_pieces(
                    spoken, speakers[name], workdir, f"{tag}_{li}", limit):
                if base_rate is None:
                    base_rate = rate
                pieces.append((name, txt, _resample(samples, rate, base_rate)))
        if not pieces:
            return None

        chunks, cur, cur_dur = [], [], 0.0

        def flush():
            if not cur:
                return
            parts = [np.zeros(int(LEAD * base_rate), dtype="float32")]
            for k, (_n, _t, samples) in enumerate(cur):
                if k:
                    parts.append(np.zeros(int(GAP * base_rate), dtype="float32"))
                parts.append(samples)
            parts.append(np.zeros(int(TAIL * base_rate), dtype="float32"))
            audio = np.concatenate(parts)
            wav_path = os.path.join(workdir, f"{tag}_chunk{len(chunks)}.wav")
            _write_wav(wav_path, audio, base_rate)
            names = []
            for n, _t, _s in cur:
                if n and n not in names:
                    names.append(n)
            chunks.append({
                "wav": wav_path,
                "seconds": len(audio) / float(base_rate),
                "text": " ".join(t for _n, t, _s in cur),
                "names": names,
            })

        for piece in pieces:
            dur = len(piece[2]) / float(base_rate)
            if cur and (cur[-1][0] != piece[0] or cur_dur + GAP + dur > limit):
                flush()
                cur, cur_dur = [piece], dur
            else:
                cur_dur += dur + (GAP if cur else 0.0)
                cur.append(piece)
        flush()
        return chunks
    except Exception:
        traceback.print_exc()
        print("Sauti ya Kiswahili imeshindikana; naendelea bila hiyo.", flush=True)
        _tts["failed"] = True
        return None


# ----------------------------------------------------------------------------
# ffmpeg
# ----------------------------------------------------------------------------
def ffmpeg_bin():
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    cmd = [ffmpeg_bin(), "-y", "-v", "error"] + args
    subprocess.run(cmd, check=True)


def finalize_clip(raw_mp4, voice_wav, voice_seconds, clip_seconds, out_mp4):
    """Sanifisha clip (24fps, aac 44.1k stereo) na changanya sauti ya Kiswahili ikiwepo."""
    if voice_wav:
        # voice_seconds tayari ina kimya cha mwanzo/mwisho; clip imechaguliwa kuitosha.
        # Ikizidi (kipande kisichogawanyika), shikilia fremu ya mwisho badala ya kukata sauti.
        extra = max(0.0, voice_seconds - clip_seconds)
        total = clip_seconds + extra
        vf = f"tpad=stop_mode=clone:stop_duration={extra:.2f}," if extra > 0 else ""
        graph = (
            f"[0:v]{vf}fps={FPS},format=yuv420p[v];"
            f"[0:a]aresample=44100,volume={AMBIENT_VOL}[a0];"
            "[1:a]aresample=44100,volume=2.0[a1];"
            "[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0[a]"
        )
        run_ffmpeg([
            "-i", raw_mp4, "-i", voice_wav,
            "-filter_complex", graph,
            "-map", "[v]", "-map", "[a]", "-t", f"{total:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", out_mp4,
        ])
    else:
        run_ffmpeg([
            "-i", raw_mp4,
            "-vf", f"fps={FPS},format=yuv420p",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", out_mp4,
        ])


def concat_clips(paths, out_mp4, workdir):
    if len(paths) == 1:
        shutil.copy(paths[0], out_mp4)
        return
    list_file = os.path.join(workdir, "list.txt")
    with open(list_file, "w", encoding="utf-8") as handle:
        for path in paths:
            handle.write(f"file '{path}'\n")
    run_ffmpeg([
        "-f", "concat", "-safe", "0", "-i", list_file,
        "-c", "copy", "-movflags", "+faststart", out_mp4,
    ])


# ----------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------
def build_prompt(characters, scene, dialogue, voice_mode, talking=False, speaker=""):
    parts = ["cinematic shot:"]
    if characters:
        parts.append(characters.strip().rstrip(".") + ".")
    parts.append(scene.strip().rstrip(".") + ".")
    if talking and TALK_CUE:
        if speaker:
            parts.append(f"The {speaker.lower()} is speaking, mouth moving naturally; "
                         "the other characters listen.")
        else:
            parts.append("The characters are talking, with natural mouth and head movement.")
    parts.append("Medium wide shot, all characters fully visible and staying in frame. "
                 "Static camera, no zoom, no camera movement. " + style_texts()["video"])
    if voice_mode == "model" and dialogue.strip():
        parts.append(
            f"Audio: {dialogue.strip().rstrip('.')}, with natural ambient sounds."
        )
    elif voice_mode == "model":
        parts.append("Audio: natural ambient sounds.")
    else:
        parts.append("Audio: natural ambient sounds only. No speech or dialogue.")
    parts.append("No text or logos.")
    return " ".join(parts)


# ----------------------------------------------------------------------------
# Picha ya mwanzo ya kila scene (SDXL-Turbo)
# ----------------------------------------------------------------------------
_sd = {"pipe": None, "failed": False}


def _ram_gb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024.0 / 1024.0
    except Exception:
        pass
    return 0.0


def refs_enabled():
    if START_MODE == "chain" or REF_IMAGES == "0":
        return False
    if MOCK or REF_IMAGES == "1":
        return True
    return _ram_gb() >= 20.0   # Colab ya bure (~GB 12.7) inazimwa kiotomatiki


def get_sdxl():
    """Pakia SDXL-Turbo mara ya kwanza (CPU offload kwenye GPU yenye nafasi kubwa zaidi)."""
    if _sd["failed"]:
        return None
    if _sd["pipe"] is not None:
        return _sd["pipe"]
    try:
        import torch
        from diffusers import AutoPipelineForText2Image

        best, best_free = 0, -1
        for i in range(torch.cuda.device_count()):
            free, _total = torch.cuda.mem_get_info(i)
            if free > best_free:
                best, best_free = i, free
        print(f"SDXL-Turbo: GPU {best} ina nafasi ya GiB {best_free / 2 ** 30:.1f}", flush=True)
        if best_free < 5.5 * 2 ** 30:
            print("Nafasi ya GPU haitoshi kwa SDXL-Turbo; naruka picha za mwanzo.", flush=True)
            return None
        p = AutoPipelineForText2Image.from_pretrained(
            SDXL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
        p.set_progress_bar_config(disable=True)
        p.enable_model_cpu_offload(gpu_id=best)
        _sd["pipe"] = p
        return p
    except Exception:
        traceback.print_exc()
        print("SDXL-Turbo imeshindikana; naendelea bila picha za mwanzo.", flush=True)
        _sd["failed"] = True
        return None


def _words(text, count):
    return " ".join((text or "").split()[:count])


def image_prompt(characters_en, scene_en):
    # CLIP inasoma ~tokeni 77 tu, kwa hiyo wahusika kwanza kisha tukio, vyote vifupi.
    parts = [_words(characters_en, 22).rstrip("."), _words(scene_en, 16).rstrip(".")]
    parts = [p for p in parts if p]
    return style_texts()["image"] + " " + ". ".join(parts) + ". Wide shot, full body."


def generate_scene_images(job_id, scene_list, characters_en, quality, on_image=None):
    """scene_list = [(scene_idx, scene_en)] -> {scene_idx: PIL.Image} (ukubwa wa video)."""
    from PIL import Image

    height, width = resolution(quality)
    images = {}

    if MOCK:
        from PIL import ImageDraw

        for k, (idx, _text) in enumerate(scene_list):
            if job_is_cancelled(job_id):
                raise JobCancelled()
            img = Image.new("RGB", (width, height), (30 + 40 * (idx % 5), 90, 160))
            ImageDraw.Draw(img).text((10, 10), f"scene {idx + 1}", fill=(255, 255, 255))
            images[idx] = img
            if on_image:
                on_image(k + 1, len(scene_list))
        return images

    sd = get_sdxl()
    if sd is None:
        return images

    import torch

    if height > width:   # wima
        gen_h = 768
        gen_w = max(256, int(round(gen_h * width / float(height) / 8.0)) * 8)
    else:
        gen_w = 768
        gen_h = max(256, int(round(gen_w * height / float(width) / 8.0)) * 8)
    # Seed ileile kwa wahusika walewale: muonekano unabaki karibu kwa scenes na sehemu zote.
    seed = zlib.crc32((characters_en or "x").encode("utf-8")) & 0x7FFFFFFF
    for k, (idx, scene_en) in enumerate(scene_list):
        if job_is_cancelled(job_id):
            raise JobCancelled()
        prompt = image_prompt(characters_en, scene_en)
        print(f"[picha scene {idx + 1}] {prompt}", flush=True)
        try:
            out = sd(
                prompt=prompt, num_inference_steps=4, guidance_scale=0.0,
                width=gen_w, height=gen_h,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
            images[idx] = out.convert("RGB").resize((width, height), Image.LANCZOS)
        except torch.cuda.OutOfMemoryError:
            traceback.print_exc()
            print("SDXL-Turbo imeishiwa memory; naendelea bila picha zilizobaki.", flush=True)
            break
        except Exception:
            traceback.print_exc()
            print("Picha ya scene imeshindikana; naendelea.", flush=True)
            break
        if on_image:
            on_image(k + 1, len(scene_list))
    gc.collect()
    torch.cuda.empty_cache()
    return images


# ----------------------------------------------------------------------------
# Kupakia model ya video
# ----------------------------------------------------------------------------
def _enable_vae_tiling(p):
    try:
        p.vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )
    except TypeError:
        p.vae.enable_tiling()
    p.vae.enable_slicing()


def _load_offload():
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    p = Kandinsky6TI2VAPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    p.enable_sequential_cpu_offload()
    _enable_vae_tiling(p)
    return p


def _load_gpu2(text_quant):
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    dtype = torch.float16 if DTYPE == "fp16" else torch.bfloat16
    kwargs = dict(torch_dtype=dtype)

    if text_quant in ("4bit", "8bit"):
        from diffusers.quantizers import PipelineQuantizationConfig

        if text_quant == "4bit":
            backend = "bitsandbytes_4bit"
            quant_kwargs = dict(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            backend = "bitsandbytes_8bit"
            quant_kwargs = dict(load_in_8bit=True)
        kwargs["quantization_config"] = PipelineQuantizationConfig(
            quant_backend=backend,
            quant_kwargs=quant_kwargs,
            components_to_quantize=["text_encoder"],
        )

    n_gpu = torch.cuda.device_count()
    kwargs["device_map"] = "balanced"
    kwargs["max_memory"] = {i: "13GiB" for i in range(n_gpu)}
    p = Kandinsky6TI2VAPipeline.from_pretrained(MODEL_ID, **kwargs)
    print("Mgawanyo wa vifaa:", getattr(p, "hf_device_map", "haijulikani"), flush=True)
    _enable_vae_tiling(p)
    return p


def _build(name):
    if name == "gpu2_4bit":
        return _load_gpu2("4bit")
    if name == "gpu2_none":
        return _load_gpu2("none")
    return _load_offload()


def _selftest(p):
    import torch

    started = time.time()
    out = p(
        prompt="a frog in a red shirt waves at the camera, natural sounds",
        num_inference_steps=2,
        guidance_scale=1.0,
        expand_prompts=EXPAND,
        height=224,
        width=384,
        num_frames=9,
    )
    del out
    torch.cuda.empty_cache()
    print(f"Self-test imepita (sekunde {round(time.time() - started)}).", flush=True)


def _free_gpu():
    global pipe
    pipe = None
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def load_pipe():
    global pipe, ACTIVE_STRATEGY
    if MOCK:
        print("MOCK mode: modeli ya GPU haitapakiwa.", flush=True)
        return

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    _install_cat_fix()

    if torch.cuda.device_count() < 2:
        names = ["offload"]
    elif STRATEGY == "auto":
        names = ["gpu2_4bit", "gpu2_none", "offload"]
    elif STRATEGY == "offload":
        names = ["offload"]
    else:
        names = [STRATEGY, "offload"]

    for name in names:
        started = time.time()
        print(f"--- Najaribu strategy: {name} ---", flush=True)
        candidate = None
        try:
            candidate = _build(name)
            if name != "offload":
                _selftest(candidate)
            pipe = candidate
            ACTIVE_STRATEGY = name
            print(
                f"Modeli imepakiwa (strategy={name}, sekunde {round(time.time() - started)}).",
                flush=True,
            )
            return
        except Exception:
            traceback.print_exc()
            print(f"{name} imeshindikana; naendelea na inayofuata.", flush=True)
            candidate = None
            _free_gpu()
    raise RuntimeError("Hakuna strategy iliyofanya kazi.")


def fallback_to_offload():
    global pipe, ACTIVE_STRATEGY
    print("Hitilafu kwenye gpu2; napakia upya kwa offload...", flush=True)
    _free_gpu()
    pipe = _load_offload()
    ACTIVE_STRATEGY = "offload"


# ----------------------------------------------------------------------------
# Kutengeneza clip moja
# ----------------------------------------------------------------------------
def _install_cat_fix():
    """Rekebisha hitilafu ya diffusers kwenye image-to-video na GPU mbili.

    Pipeline inaunganisha latents (cuda:0) na first_frame_latents (cuda:1) kwa torch.cat.
    Hapa torch.cat inajaribu kawaida; ikikataa kwa sababu ya vifaa tofauti, inahamisha
    tensors zote kwenye kifaa cha ya kwanza kisha inajaribu tena.
    """
    import torch

    if getattr(torch, "_cat_device_fix", False):
        return
    original = torch.cat

    def cat(tensors, dim=0, **kwargs):
        try:
            return original(tensors, dim=dim, **kwargs)
        except RuntimeError as exc:
            if "same device" not in str(exc):
                raise
            tensors = list(tensors)
            device = tensors[0].device
            if not getattr(torch, "_cat_fix_logged", False):
                print(f"torch.cat: nahamisha tensors kwenye {device} (image-to-video na GPU mbili).",
                      flush=True)
                torch._cat_fix_logged = True
            return original([t.to(device) for t in tensors], dim=dim, **kwargs)

    torch.cat = cat
    torch._cat_device_fix = True


def _to_pil(frame):
    from PIL import Image
    import numpy as np

    if isinstance(frame, Image.Image):
        return frame
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype("uint8") if arr.max() <= 1.0 else arr.astype("uint8")
    return Image.fromarray(arr)


def generate_clip(job_id, prompt, quality, num_frames, image, raw_mp4, label, on_step=None):
    """Tengeneza clip moja kwenye raw_mp4. Rudisha fremu ya mwisho (PIL) au None."""
    height, width = resolution(quality)
    print(f"[{label}] fremu {num_frames} ({num_frames / FPS:.1f}s), prompt: {prompt}", flush=True)

    if job_is_cancelled(job_id):
        raise JobCancelled()

    if MOCK:
        limit_sim = int(os.environ.get("MOCK_OOM_FRAMES", "0"))
        if limit_sim and num_frames > limit_sim:
            raise RuntimeError("CUDA out of memory (simulated)")
        for k in range(4):
            if job_is_cancelled(job_id):
                raise JobCancelled()
            if on_step:
                on_step(k + 1, 4)
            time.sleep(0.15)
        seconds = num_frames / FPS
        run_ffmpeg([
            "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={width}x{height}:rate={FPS}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", raw_mp4,
        ])
        return None

    import torch
    from diffusers.utils import encode_video

    def cancellation_callback(_pipeline, step_index, _timestep, callback_kwargs):
        print(f"  [{label}] hatua {step_index + 1}/{STEPS}", flush=True)
        if on_step:
            on_step(step_index + 1, STEPS)
        if job_is_cancelled(job_id):
            raise JobCancelled()
        return callback_kwargs

    kwargs = dict(
        prompt=prompt,
        num_inference_steps=STEPS,
        guidance_scale=1.0,
        expand_prompts=EXPAND,
        callback_on_step_end=cancellation_callback,
        height=height,
        width=width,
        num_frames=num_frames,
    )
    if image is not None:
        kwargs["image"] = image

    t_start = time.time()
    output = pipe(**kwargs)
    t_gen = time.time()
    print(f"[{label}] Generation ({ACTIVE_STRATEGY}): sekunde {round(t_gen - t_start)}", flush=True)

    frames = output.frames[0]
    audio = output.audio[0][None]
    if hasattr(audio, "float"):
        audio = audio.float().cpu()
    encode_video(
        frames,
        fps=FPS,
        output_path=raw_mp4,
        audio=audio,
        audio_sample_rate=pipe.audio_sample_rate,
    )
    last = _to_pil(frames[-1]).copy()
    del output, frames
    torch.cuda.empty_cache()
    return last


def _is_oom(exc):
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _smaller_frames(frames):
    for candidate in (97, 73, 49):
        if candidate < frames:
            return candidate
    return None


def _empty_cache():
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def run_clip(job_id, prompt, quality, num_frames, image, raw_mp4, label, on_step=None, notify=None):
    """Tengeneza clip. Memory ikiisha: punguza fremu (97 -> 73 -> 49) kabla ya kitu kingine.
    Kosa lingine kwenye gpu2: rudi offload (mara moja). Rudisha (fremu_ya_mwisho, fremu_zilizotumika).
    """
    frames = min(num_frames, FRAME_CAP["v"])
    reloaded = False
    while True:
        try:
            last = generate_clip(job_id, prompt, quality, frames, image, raw_mp4, label, on_step)
            return last, frames
        except JobCancelled:
            raise
        except Exception as exc:
            traceback.print_exc()
            if _is_oom(exc):
                _empty_cache()
                smaller = _smaller_frames(frames)
                if smaller:
                    FRAME_CAP["v"] = min(FRAME_CAP["v"], smaller)
                    msg = (f"GPU imeishiwa memory kwa fremu {frames}; napunguza hadi {smaller} "
                           f"(sekunde {smaller / FPS:.1f}).")
                    print(msg, flush=True)
                    if notify:
                        notify(msg)
                    frames = smaller
                    continue
                if quality != "fast":
                    raise RuntimeError(
                        "GPU inaishiwa memory kwa ubora huu. Chagua ubora wa chini (Wastani au Haraka)."
                    )
            if MOCK or ACTIVE_STRATEGY == "offload" or reloaded:
                raise
            fallback_to_offload()
            reloaded = True


# ----------------------------------------------------------------------------
# Kazi nzima (scenes nyingi)
# ----------------------------------------------------------------------------
def download_start_image(job, workdir):
    """Rudisha picha ya kuanzia (PIL) kutoka picha iliyopakiwa au fremu ya mwisho ya sehemu iliyopita."""
    from io import BytesIO

    from PIL import Image

    if job.get("image_id"):
        response = requests.get(f"{RENDER_URL}/api/uploads/{job['image_id']}", timeout=60)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB"), "picha uliyopakia"
    prev = job.get("prev_job_id")
    if prev:
        response = requests.get(f"{RENDER_URL}/videos/{prev}.mp4", timeout=120)
        response.raise_for_status()
        src = os.path.join(workdir, "prev.mp4")
        with open(src, "wb") as handle:
            handle.write(response.content)
        frame = os.path.join(workdir, "prev_last.png")
        run_ffmpeg(["-sseof", "-0.3", "-i", src, "-frames:v", "1", frame])
        return Image.open(frame).convert("RGB"), "fremu ya mwisho ya sehemu iliyopita"
    return None, ""


def speaker_label(name):
    """Jina la mzungumzaji kwa Kiingereza (neno 1-3), au "" ikiwa tafsiri haijaeleweka."""
    name = (name or "").strip()
    if not name:
        return ""
    en = translate_to_english(name).strip().strip(".")
    if not en or len(en.split()) > 3 or len(en) > 30:
        return ""
    return en


def build_units(scenes, lang, voice_mode, default_frames, speakers, workdir, say):
    """Geuza scenes kuwa 'units' (clip moja kila moja), sauti kwanza.

    Kila unit: scene_idx, scene_en, dialogue_model, cont (inaendeleza scene iliyotangulia),
    voice_wav, voice_seconds, num_frames.
    """
    units = []
    for si, item in enumerate(scenes):
        scene_text = item.get("scene", "")
        dialogue = item.get("dialogue", "")
        scene_en = item.get("scene_en") or (
            translate_to_english(scene_text) if lang == "sw" else scene_text)
        dialogue_model = (
            translate_to_english(dialogue) if (lang == "sw" and voice_mode == "model") else dialogue)
        base = dict(scene_idx=si, scene_en=scene_en, dialogue_model=dialogue_model)

        chunks = None
        if voice_mode == "tts" and dialogue.strip():
            say(f"scene {si + 1}: natengeneza sauti ya Kiswahili kwanza ili nipime urefu wake...")
            chunks = make_voice_chunks(dialogue, speakers, workdir, f"s{si}")
        if chunks:
            for ci, chunk in enumerate(chunks):
                speaker_en = speaker_label(chunk["names"][0]) if chunk["names"] else ""
                units.append(dict(
                    base, cont=(ci > 0), voice_wav=chunk["wav"], voice_seconds=chunk["seconds"],
                    num_frames=frames_for(chunk["seconds"]), names=chunk["names"],
                    speaker_en=speaker_en,
                    dialogue_model=chunk["text"] if voice_mode == "model" else dialogue_model))
        else:
            units.append(dict(base, cont=False, voice_wav=None, voice_seconds=0.0,
                              num_frames=default_frames, names=[], speaker_en=""))
    return units


def process_job(job, output_path):
    job_id = job["id"]
    scenes = job.get("scenes") or [
        {"scene": job.get("scene", ""), "dialogue": job.get("dialogue", "")}
    ]
    options = job.get("options") or {}
    lang = options.get("lang", "sw")
    voice_mode = options.get("voice", "tts")
    if lang != "sw" and voice_mode == "tts":
        voice_mode = "model"  # TTS yetu ni ya Kiswahili tu
    length = int(options.get("length", 2))
    chain = bool(options.get("chain", True))
    quality = job.get("quality", "fast")
    default_frames = max(MIN_FRAMES, min(FRAMES.get(length, 49), FRAME_CAP["v"]))
    state = {"total": len(scenes)}
    CURRENT["style"] = options.get("style") if options.get("style") in STYLES else STYLE_DEFAULT
    aspect = options.get("aspect") or os.environ.get("ASPECT", "")
    CURRENT["portrait"] = aspect == "portrait"

    def pct(index, fraction):
        return min(97.0, 97.0 * (index + fraction) / max(1, state["total"]))

    def say(index, fraction, stage, message=None, force=True):
        report_progress(job_id, index, state["total"], stage, pct(index, fraction), message, force)

    workdir = tempfile.mkdtemp(prefix=f"job_{job_id}_")
    try:
        part = job.get("part_index")
        head = f"Sehemu {part + 1}: " if part is not None else ""
        say(0, 0.0, "inaanza",
            f"{head}Nimepokea kazi: scenes {len(scenes)}, ubora {quality}, sauti {voice_mode}.")

        characters_en = job.get("characters_en") or ""
        characters = job.get("characters", "")
        if not characters_en and characters:
            if lang == "sw":
                say(0, 0.0, "inatafsiri", "Natafsiri maelezo ya wahusika kwenda Kiingereza...")
                characters_en = translate_to_english(characters)
            else:
                characters_en = characters

        # Picha ya mtumiaji kwanza: uelekeo wa video (wima/mlalo) unafuata picha yake.
        start_image, start_source = None, ""
        if job.get("image_id"):
            raw_image, start_source = download_start_image(job, workdir)
            if raw_image is not None:
                if not aspect:
                    CURRENT["portrait"] = raw_image.height > raw_image.width * 1.1
                h_px, w_px = resolution(quality)
                start_image = fit_image(raw_image, w_px, h_px)
                say(0, 0.0, "picha",
                    f"Nimepata {start_source} ({raw_image.width}x{raw_image.height}); "
                    f"video itakuwa {'wima' if CURRENT['portrait'] else 'mlalo'} {w_px}x{h_px}.")

        # 1) Sauti kwanza: urefu wa kila clip unatokana na sauti.
        speakers = {}
        units = build_units(
            scenes, lang, voice_mode, default_frames, speakers, workdir,
            lambda msg: say(0, 0.0, "sauti", msg))
        state["total"] = len(units)
        voiced = sum(1 for u in units if u["voice_wav"])
        seconds_total = sum(u["num_frames"] for u in units) / float(FPS)
        if len(units) != len(scenes):
            say(0, 0.0, "sauti",
                f"Sentensi ndefu zimegawanywa: scenes {len(scenes)} -> clips {len(units)}.")
        say(0, 0.0, "sauti",
            f"Clips {len(units)} (zenye sauti {voiced}), urefu wa jumla takriban sekunde {seconds_total:.0f}.")

        # 2) Picha ya mwanzo kwa kila scene (wahusika + tukio), isipokuwa ukitoa picha yako.
        scene_images = {}
        if refs_enabled() and not job.get("image_id"):
            scene_list, seen = [], set()
            for unit in units:
                if unit["scene_idx"] not in seen:
                    seen.add(unit["scene_idx"])
                    scene_list.append((unit["scene_idx"], unit["scene_en"]))
            say(0, 0.0, "picha", "Natengeneza picha ya mwanzo ya kila scene (wahusika wanafanana)...")
            scene_images = generate_scene_images(
                job_id, scene_list, characters_en, quality,
                lambda k, n: say(0, 0.0, f"picha {k}/{n}", f"Picha ya scene {k}/{n} tayari.",
                                 force=False))
            if scene_images:
                say(0, 0.0, "picha", f"Picha {len(scene_images)}/{len(scene_list)} zimekamilika.")
            else:
                say(0, 0.0, "picha", "Sikuweza kutengeneza picha; naendelea kwa maandishi tu.")

        if start_image is None and job.get("prev_job_id") and not scene_images:
            start_image, start_source = download_start_image(job, workdir)
            if start_image is not None:
                say(0, 0.0, "picha", f"Nimepata {start_source}; itakuwa mwanzo wa video.")

        # 3) Clips
        final_paths, last_frame = [], None
        n_units = len(units)
        for index, unit in enumerate(units):
            label = f"clip {index + 1}/{n_units}"
            if job_is_cancelled(job_id):
                raise JobCancelled()

            talking = bool(unit["voice_wav"])
            prompt = build_prompt(characters_en, unit["scene_en"], unit["dialogue_model"],
                                  voice_mode, talking, unit.get("speaker_en", ""))
            say(index, 0.05, f"clip {index + 1}",
                f"{label}: tukio: {unit['scene_en'][:140]}")

            if index == 0 and start_image is not None:
                image = start_image
            elif unit["cont"] and last_frame is not None:
                image = last_frame                      # sentensi inaendelea: endeleza picha
            elif scene_images.get(unit["scene_idx"]) is not None:
                image = scene_images[unit["scene_idx"]]  # scene mpya: picha ya scene
            elif chain and last_frame is not None:
                image = last_frame
            else:
                image = None

            def on_step(step, steps, index=index):
                say(index, 0.05 + 0.80 * step / steps, f"clip {index + 1}: hatua {step}/{steps}",
                    force=False)

            who = ", ".join(unit["names"]) if unit["names"] else "bila sauti"
            say(index, 0.05, f"clip {index + 1}",
                f"{label}: natengeneza video ya sekunde {unit['num_frames'] / FPS:.1f} ({who})...")
            raw_mp4 = os.path.join(workdir, f"raw_{index}.mp4")
            t_clip = time.time()
            last_frame, used_frames = run_clip(
                job_id, prompt, quality, unit["num_frames"], image, raw_mp4, label, on_step,
                notify=lambda msg, index=index: say(index, 0.1, f"clip {index + 1}", msg))
            unit["num_frames"] = used_frames

            say(index, 0.92, f"clip {index + 1}", f"{label}: naunganisha picha na sauti...")
            final_mp4 = os.path.join(workdir, f"clip_{index}.mp4")
            finalize_clip(raw_mp4, unit["voice_wav"], unit["voice_seconds"],
                          unit["num_frames"] / float(FPS), final_mp4)
            final_paths.append(final_mp4)
            say(index + 1, 0.0, f"clip {index + 1} imekamilika",
                f"{label} imekamilika kwa sekunde {round(time.time() - t_clip)}.")

        if job_is_cancelled(job_id):
            raise JobCancelled()
        report_progress(job_id, n_units, n_units, "naunganisha video", 98.0,
                        "Naunganisha clips zote kuwa video moja...")
        concat_clips(final_paths, output_path, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def heartbeat(stop_event):
    while not stop_event.is_set():
        try:
            requests.post(f"{RENDER_URL}/api/worker/ping", headers=HEAD, timeout=15)
        except requests.RequestException:
            pass
        stop_event.wait(10)


def main():
    load_pipe()

    stop_event = threading.Event()
    threading.Thread(target=heartbeat, args=(stop_event,), daemon=True).start()

    print("Worker anasubiri kazi...", flush=True)

    while True:
        try:
            response = requests.get(f"{RENDER_URL}/api/worker/next", headers=HEAD, timeout=60)

            if response.status_code == 204:
                time.sleep(4)
                continue
            if response.status_code != 200:
                print("Jibu lisilotarajiwa:", response.status_code, response.text[:300], flush=True)
                time.sleep(10)
                continue

            job = response.json()
            job_id = job["id"]
            print("Kazi mpya:", job_id, flush=True)

            output_path = os.path.join(tempfile.gettempdir(), f"{job_id}.mp4")
            started = time.time()

            try:
                process_job(job, output_path)

                if job_is_cancelled(job_id):
                    raise JobCancelled()

                with open(output_path, "rb") as video_file:
                    upload = requests.post(
                        f"{RENDER_URL}/api/worker/result/{job_id}",
                        headers=HEAD,
                        files={"video": video_file},
                        timeout=300,
                    )

                if upload.status_code == 409:
                    print(f"Job {job_id} imeghairiwa; upload imekataliwa.", flush=True)
                else:
                    upload.raise_for_status()
                    print(f"Imekamilika kwa sekunde {round(time.time() - started)}", flush=True)

            except JobCancelled:
                print(f"Kazi {job_id} imeghairiwa na mtumiaji.", flush=True)

            except Exception as exc:
                traceback.print_exc()
                try:
                    requests.post(
                        f"{RENDER_URL}/api/worker/fail/{job_id}",
                        headers=HEAD,
                        json={"error": f"{type(exc).__name__}: {str(exc)[:200]}"},
                        timeout=30,
                    )
                except requests.RequestException:
                    pass

            finally:
                if os.path.exists(output_path):
                    os.remove(output_path)

        except requests.RequestException as exc:
            print("Tatizo la mtandao:", exc, flush=True)
            time.sleep(10)
        except Exception:
            traceback.print_exc()
            time.sleep(10)


if __name__ == "__main__":
    main()
