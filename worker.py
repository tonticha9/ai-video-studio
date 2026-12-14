"""Kaggle GPU worker wa AI Video Studio (toleo la kasi v2: self-test + ngazi za fallback)."""
import gc
import os
import subprocess
import tempfile
import threading
import time
import traceback

import requests

RENDER_URL = os.environ["RENDER_URL"].rstrip("/")
TOKEN = os.environ["WORKER_TOKEN"]
MOCK = os.environ.get("MOCK") == "1"
EXPAND = os.environ.get("EXPAND_PROMPTS") == "1"
HEAD = {"X-Worker-Token": TOKEN}

# --- Mipangilio ---
# STRATEGY:
#   auto       = jaribu kwa mpangilio: gpu2_4bit -> gpu2_none -> offload
#   gpu2_4bit  = fp16, text encoder 4-bit, model zimegawanywa GPU 2
#   gpu2_none  = fp16, text encoder kamili (inaweza kukaa cpu), model nyingine GPU 2
#   offload    = njia ya zamani (bf16 + sequential offload), polepole lakini imara
STRATEGY = os.environ.get("STRATEGY", "auto")
# DTYPE ya njia za gpu2: fp16 (haraka kwenye T4) au bf16
DTYPE = os.environ.get("DTYPE", "fp16")

MODEL_ID = "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"
QUALITY = {"fast": dict(height=224, width=384, num_frames=49)}

pipe = None
ACTIVE_STRATEGY = None


class JobCancelled(Exception):
    """Hali maalum inayoonyesha mtumiaji ameghairi job."""


def job_is_cancelled(job_id):
    """Angalia status ya job kutoka Render."""
    try:
        response = requests.get(
            f"{RENDER_URL}/api/jobs/{job_id}",
            timeout=15,
        )
        if response.status_code == 404:
            return True
        response.raise_for_status()
        return response.json().get("status") == "cancelled"
    except requests.RequestException as exc:
        # Usighairi kimakosa endapo mtandao umekatika kwa muda.
        print("Imeshindikana kuangalia cancellation:", exc, flush=True)
        return False


def build_prompt(scene, dialogue):
    prompt = (
        f"cinematic shot: {scene.strip().rstrip('.')}. "
        "Photorealistic, natural lighting, steady camera."
    )
    if dialogue.strip():
        prompt += (
            f" Audio: {dialogue.strip().rstrip('.')}, "
            "with natural ambient sounds."
        )
    else:
        prompt += " Audio: natural ambient sounds."
    return prompt + " No text or logos."


# ----------------------------------------------------------------------------
# Kupakia model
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
    """Njia ya zamani: bf16 + sequential offload (polepole, lakini inafanya kazi)."""
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    p = Kandinsky6TI2VAPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )
    p.enable_sequential_cpu_offload()
    _enable_vae_tiling(p)
    return p


def _load_gpu2(text_quant):
    """Njia ya haraka: fp16, model zimegawanywa GPU 2."""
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
    """Jaribio fupi (hatua 2, fremu 9) ili kugundua makosa kabla ya kazi halisi."""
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
                f"Modeli imepakiwa (strategy={name}, "
                f"sekunde {round(time.time() - started)}).",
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
    """gpu2 ikishindwa wakati wa kazi, rudi kwenye njia ya zamani."""
    global pipe, ACTIVE_STRATEGY
    print("Hitilafu kwenye gpu2; napakia upya kwa offload...", flush=True)
    _free_gpu()
    pipe = _load_offload()
    ACTIVE_STRATEGY = "offload"


# ----------------------------------------------------------------------------
# Kutengeneza video
# ----------------------------------------------------------------------------
def generate(job, output_path):
    config = QUALITY.get(job["quality"], QUALITY["fast"])
    prompt = build_prompt(job["scene"], job["dialogue"])
    print("Prompt:", prompt, flush=True)

    if job_is_cancelled(job["id"]):
        raise JobCancelled()

    if MOCK:
        # MOCK pia huangalia cancellation mara kwa mara.
        for _ in range(12):
            if job_is_cancelled(job["id"]):
                raise JobCancelled()
            time.sleep(0.5)

        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i",
                "testsrc=duration=2:size=384x224:rate=24",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", output_path,
            ],
            check=True,
        )
        return

    import torch
    from diffusers.utils import encode_video

    def cancellation_callback(_pipeline, step_index, _timestep, callback_kwargs):
        print(f"  hatua {step_index + 1}/10", flush=True)
        if job_is_cancelled(job["id"]):
            raise JobCancelled()
        return callback_kwargs

    t_start = time.time()
    output = pipe(
        prompt=prompt,
        num_inference_steps=10,
        guidance_scale=1.0,
        expand_prompts=EXPAND,
        callback_on_step_end=cancellation_callback,
        **config,
    )
    t_gen = time.time()
    print(
        f"Generation ({ACTIVE_STRATEGY}): sekunde {round(t_gen - t_start)}",
        flush=True,
    )

    if job_is_cancelled(job["id"]):
        del output
        torch.cuda.empty_cache()
        raise JobCancelled()

    audio = output.audio[0][None]
    if hasattr(audio, "float"):
        audio = audio.float().cpu()

    encode_video(
        output.frames[0],
        fps=24,
        output_path=output_path,
        audio=audio,
        audio_sample_rate=pipe.audio_sample_rate,
    )
    print(f"Encode mp4: sekunde {round(time.time() - t_gen)}", flush=True)
    del output
    torch.cuda.empty_cache()


def generate_with_fallback(job, output_path):
    """Kosa lolote kwenye gpu2: badilisha kwenda offload na ujaribu tena mara moja."""
    if MOCK:
        return generate(job, output_path)

    try:
        return generate(job, output_path)
    except JobCancelled:
        raise
    except Exception:
        if ACTIVE_STRATEGY == "offload":
            raise
        traceback.print_exc()
        fallback_to_offload()
        return generate(job, output_path)


def heartbeat(stop_event):
    while not stop_event.is_set():
        try:
            requests.post(
                f"{RENDER_URL}/api/worker/ping",
                headers=HEAD,
                timeout=15,
            )
        except requests.RequestException:
            pass
        stop_event.wait(10)


def main():
    load_pipe()

    stop_event = threading.Event()
    threading.Thread(
        target=heartbeat,
        args=(stop_event,),
        daemon=True,
    ).start()

    print("Worker anasubiri kazi...", flush=True)

    while True:
        try:
            response = requests.get(
                f"{RENDER_URL}/api/worker/next",
                headers=HEAD,
                timeout=60,
            )

            if response.status_code == 204:
                time.sleep(4)
                continue
            if response.status_code != 200:
                print(
                    "Jibu lisilotarajiwa:",
                    response.status_code,
                    response.text[:300],
                    flush=True,
                )
                time.sleep(10)
                continue

            job = response.json()
            job_id = job["id"]
            print("Kazi mpya:", job_id, flush=True)

            output_path = os.path.join(
                tempfile.gettempdir(), f"{job_id}.mp4"
            )
            started = time.time()

            try:
                generate_with_fallback(job, output_path)

                if job_is_cancelled(job_id):
                    raise JobCancelled()

                with open(output_path, "rb") as video_file:
                    upload = requests.post(
                        f"{RENDER_URL}/api/worker/result/{job_id}",
                        headers=HEAD,
                        files={"video": video_file},
                        timeout=180,
                    )

                if upload.status_code == 409:
                    print(
                        f"Job {job_id} imeghairiwa; upload imekataliwa.",
                        flush=True,
                    )
                else:
                    upload.raise_for_status()
                    print(
                        f"Imekamilika kwa sekunde "
                        f"{round(time.time() - started)}",
                        flush=True,
                    )

            except JobCancelled:
                print(
                    f"Kazi {job_id} imeghairiwa na mtumiaji.",
                    flush=True,
                )

            except Exception as exc:
                traceback.print_exc()
                try:
                    requests.post(
                        f"{RENDER_URL}/api/worker/fail/{job_id}",
                        headers=HEAD,
                        json={
                            "error": f"{type(exc).__name__}: {str(exc)[:200]}"
                        },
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
