"""Kaggle GPU worker wa AI Video Studio v3.

Uwezo mpya: scenes nyingi -> clips -> video moja (ffmpeg), tafsiri Kiswahili -> Kiingereza,
sauti ya Kiswahili (TTS) juu ya video, picha ya mwisho ya clip inakuwa mwanzo wa inayofuata,
chaguo za ubora (fast / balanced / high), na ngazi za fallback za GPU.
"""
import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import wave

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
TRANSLATE_ID = "facebook/nllb-200-distilled-600M"
TTS_ID = "facebook/mms-tts-swh"
# TTS_ENGINE: auto (edge kwanza, kisha MMS) | edge | mms
TTS_ENGINE = os.environ.get("TTS_ENGINE", "auto")

FPS = 24
# Ukubwa lazima uwe kigawe cha 32. frames = 4k+1.
RESOLUTION = {
    "fast": (224, 384),
    "balanced": (320, 576),
    "high": (480, 832),
}
FRAMES = {2: 49, 4: 97}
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
# Tafsiri (Kiswahili -> Kiingereza) na sauti (Kiswahili TTS)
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
        seconds = max(0.6, min(4.0, 0.06 * len(text)))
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
    """'Simba: Habari?\\nChura: Nzuri!' -> [('Simba','Habari?'),('Chura','Nzuri!')]"""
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


def make_voice(dialogue, speakers, out_wav, workdir):
    """Tengeneza faili moja ya sauti kwa mazungumzo ya scene. Rudisha sekunde au None."""
    if _tts["failed"]:
        return None
    lines = parse_dialogue(dialogue)
    if not lines:
        return None
    try:
        import numpy as np

        pieces, rate_final = [], None
        for index, (name, spoken) in enumerate(lines):
            spoken = re.sub(r"[\"'“”‘’*_]", "", spoken)
            if not spoken.strip():
                continue
            if name not in speakers:
                speakers[name] = len(speakers)
            speaker_index = speakers[name]
            raw_wav = os.path.join(workdir, f"line{index}_raw.wav")
            shifted = os.path.join(workdir, f"line{index}.wav")
            rate, used_edge = _tts_line(spoken, raw_wav, speaker_index)
            if used_edge:
                # Sauti 2 halisi (kike/kiume); wahusika wa 3+ wanabadilishwa urefu kidogo.
                factor = 1.0 if speaker_index < 2 else PITCH[speaker_index % len(PITCH)]
            else:
                factor = PITCH[speaker_index % len(PITCH)]
            _shift_pitch(raw_wav, shifted, rate, factor)
            samples, rate_final = _read_wav(shifted)
            pieces.append(samples)
            pieces.append(np.zeros(int(0.25 * rate_final), dtype="float32"))
        if not pieces:
            return None
        combined = np.concatenate(pieces)
        _write_wav(out_wav, combined, rate_final)
        return len(combined) / float(rate_final)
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


def wav_seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def finalize_clip(raw_mp4, voice_wav, voice_seconds, clip_seconds, out_mp4):
    """Sanifisha clip (24fps, aac 44.1k stereo) na changanya sauti ya Kiswahili ikiwepo."""
    if voice_wav:
        extra = max(0.0, voice_seconds + 0.4 - clip_seconds)
        total = clip_seconds + extra
        vf = f"tpad=stop_mode=clone:stop_duration={extra:.2f}," if extra > 0 else ""
        graph = (
            f"[0:v]{vf}fps={FPS},format=yuv420p[v];"
            "[0:a]aresample=44100,volume=0.7[a0];"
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
def build_prompt(characters, scene, dialogue, voice_mode):
    parts = ["cinematic shot:"]
    if characters:
        parts.append(characters.strip().rstrip(".") + ".")
    parts.append(scene.strip().rstrip(".") + ".")
    parts.append("Photorealistic, natural lighting, steady camera.")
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
def _to_pil(frame):
    from PIL import Image
    import numpy as np

    if isinstance(frame, Image.Image):
        return frame
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype("uint8") if arr.max() <= 1.0 else arr.astype("uint8")
    return Image.fromarray(arr)


def generate_clip(job_id, prompt, quality, length, image, raw_mp4, label, on_step=None):
    """Tengeneza clip moja kwenye raw_mp4. Rudisha fremu ya mwisho (PIL) au None."""
    height, width = RESOLUTION.get(quality, RESOLUTION["fast"])
    num_frames = FRAMES.get(length, 49)
    print(f"[{label}] Prompt: {prompt}", flush=True)

    if job_is_cancelled(job_id):
        raise JobCancelled()

    if MOCK:
        for k in range(4):
            if job_is_cancelled(job_id):
                raise JobCancelled()
            if on_step:
                on_step(k + 1, 4)
            time.sleep(0.25)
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


def run_clip(job_id, prompt, quality, length, image, raw_mp4, label, on_step=None):
    """Kosa la gpu2: rudi offload (clip hii tu hurudiwa). OOM kwenye ubora wa juu: eleza wazi."""
    args = (job_id, prompt, quality, length, image, raw_mp4, label, on_step)
    if MOCK:
        return generate_clip(*args)
    import torch

    try:
        return generate_clip(*args)
    except JobCancelled:
        raise
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if quality != "fast":
            raise RuntimeError(
                "GPU inaishiwa memory kwa ubora huu. Chagua ubora wa chini (Wastani au Haraka)."
            )
        if ACTIVE_STRATEGY == "offload":
            raise
        traceback.print_exc()
        fallback_to_offload()
        return generate_clip(*args)
    except Exception:
        if ACTIVE_STRATEGY == "offload":
            raise
        traceback.print_exc()
        fallback_to_offload()
        return generate_clip(*args)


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
    total = len(scenes)

    def pct(index, fraction):
        return min(97.0, 97.0 * (index + fraction) / total)

    def say(index, fraction, stage, message=None, force=True):
        report_progress(job_id, index, total, stage, pct(index, fraction), message, force)

    workdir = tempfile.mkdtemp(prefix=f"job_{job_id}_")
    try:
        part = job.get("part_index")
        head = f"Sehemu {part + 1}: " if part is not None else ""
        say(0, 0.0, "inaanza", f"{head}Nimepokea kazi: scenes {total}, ubora {quality}, sauti {voice_mode}.")

        characters_en = job.get("characters_en") or ""
        characters = job.get("characters", "")
        if not characters_en and characters:
            if lang == "sw":
                say(0, 0.0, "inatafsiri", "Natafsiri maelezo ya wahusika kwenda Kiingereza...")
                characters_en = translate_to_english(characters)
            else:
                characters_en = characters

        start_image, start_source = download_start_image(job, workdir)
        if start_image is not None:
            say(0, 0.0, "picha", f"Nimepata {start_source}; itakuwa mwanzo wa video.")

        final_paths, speakers, last_frame = [], {}, None
        for index, item in enumerate(scenes):
            label = f"scene {index + 1}/{total}"
            if job_is_cancelled(job_id):
                raise JobCancelled()

            scene_text = item.get("scene", "")
            dialogue = item.get("dialogue", "")
            say(index, 0.0, f"scene {index + 1}", f"{label}: naelewa tukio na kuandaa maelezo ya picha...")
            scene_en = item.get("scene_en") or (
                translate_to_english(scene_text) if lang == "sw" else scene_text)
            dialogue_model = (
                translate_to_english(dialogue) if (lang == "sw" and voice_mode == "model") else dialogue)
            prompt = build_prompt(characters_en, scene_en, dialogue_model, voice_mode)
            say(index, 0.05, f"scene {index + 1}", f"{label}: nimeandaa maelezo kwa model: {scene_en[:140]}")

            if index == 0 and start_image is not None:
                image = start_image
            elif chain and last_frame is not None:
                image = last_frame
            else:
                image = None

            def on_step(step, steps, index=index):
                say(index, 0.05 + 0.75 * step / steps, f"scene {index + 1}: hatua {step}/{steps}", force=False)

            say(index, 0.05, f"scene {index + 1}", f"{label}: natengeneza mwendo na rangi za video...")
            raw_mp4 = os.path.join(workdir, f"raw_{index}.mp4")
            t_clip = time.time()
            last_frame = run_clip(job_id, prompt, quality, length, image, raw_mp4, label, on_step)

            voice_wav, voice_seconds = None, 0.0
            if voice_mode == "tts" and dialogue.strip():
                names = ", ".join(n for n, _ in parse_dialogue(dialogue) if n) or "msimulizi"
                say(index, 0.82, f"sauti scene {index + 1}", f"{label}: naongeza sauti ya Kiswahili ({names})...")
                wav_path = os.path.join(workdir, f"voice_{index}.wav")
                seconds = make_voice(dialogue, speakers, wav_path, workdir)
                if seconds:
                    voice_wav, voice_seconds = wav_path, seconds

            say(index, 0.92, f"scene {index + 1}", f"{label}: naunganisha picha na sauti...")
            final_mp4 = os.path.join(workdir, f"clip_{index}.mp4")
            finalize_clip(raw_mp4, voice_wav, voice_seconds, FRAMES.get(length, 49) / FPS, final_mp4)
            final_paths.append(final_mp4)
            say(index + 1, 0.0, f"scene {index + 1} imekamilika",
                f"{label} imekamilika kwa sekunde {round(time.time() - t_clip)}.")

        if job_is_cancelled(job_id):
            raise JobCancelled()
        report_progress(job_id, total, total, "naunganisha video", 98.0,
                        "Naunganisha scenes zote kuwa video moja...")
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
