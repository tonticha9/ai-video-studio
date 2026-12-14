"""Worker wa GPU: unaendeshwa kwenye Kaggle. Unauliza tovuti kazi mpya, unatengeneza video, kisha unaituma tena.

Vigezo (environment): RENDER_URL, WORKER_TOKEN. Ongeza MOCK=1 kujaribu bila GPU.
"""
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

MODEL_ID = "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"
# Mipangilio iliyojaribiwa kwenye Kaggle T4 (GB 14.5): ukubwa mdogo ili attention isijae kumbukumbu
QUALITY = {"fast": dict(height=224, width=384, num_frames=49)}

pipe = None


def build_prompt(scene, dialogue):
    p = f"cinematic shot: {scene.strip().rstrip('.')}. Photorealistic, natural lighting, steady camera."
    if dialogue.strip():
        p += f" Audio: {dialogue.strip().rstrip('.')}, with natural ambient sounds."
    else:
        p += " Audio: natural ambient sounds."
    return p + " No text or logos."


def load_pipe():
    global pipe
    if MOCK:
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    pipe = Kandinsky6TI2VAPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    try:
        pipe.vae.enable_tiling(tile_sample_min_height=128, tile_sample_min_width=128,
                               tile_sample_stride_height=96, tile_sample_stride_width=96)
    except TypeError:
        pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    print("Modeli imepakiwa.", flush=True)


def generate(job, out_path):
    cfg = QUALITY.get(job["quality"], QUALITY["fast"])
    prompt = build_prompt(job["scene"], job["dialogue"])
    print("Prompt:", prompt, flush=True)
    if MOCK:
        time.sleep(3)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=384x224:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", out_path], check=True)
        return
    import torch
    from diffusers.utils import encode_video

    output = pipe(prompt=prompt, num_inference_steps=10, guidance_scale=1.0,
                  expand_prompts=EXPAND, **cfg)
    encode_video(output.frames[0], fps=24, output_path=out_path,
                 audio=output.audio[0][None], audio_sample_rate=pipe.audio_sample_rate)
    del output
    torch.cuda.empty_cache()


def heartbeat(stop):
    while not stop.is_set():
        try:
            requests.post(f"{RENDER_URL}/api/worker/ping", headers=HEAD, timeout=15)
        except Exception:
            pass
        stop.wait(10)


def main():
    load_pipe()
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    print("Worker anasubiri kazi…", flush=True)
    while True:
        try:
            r = requests.get(f"{RENDER_URL}/api/worker/next", headers=HEAD, timeout=60)
            if r.status_code == 204:
                time.sleep(4)
                continue
            if r.status_code != 200:
                print("Jibu lisilotarajiwa:", r.status_code, flush=True)
                time.sleep(10)
                continue
            job = r.json()
            print("Kazi mpya:", job["id"], flush=True)
            out = os.path.join(tempfile.gettempdir(), f"{job['id']}.mp4")
            t0 = time.time()
            try:
                generate(job, out)
                with open(out, "rb") as f:
                    up = requests.post(f"{RENDER_URL}/api/worker/result/{job['id']}",
                                       headers=HEAD, files={"video": f}, timeout=180)
                print(f"Imekamilika kwa sekunde {round(time.time() - t0)} (upload {up.status_code})", flush=True)
            except Exception as e:
                traceback.print_exc()
                requests.post(f"{RENDER_URL}/api/worker/fail/{job['id']}", headers=HEAD,
                              json={"error": f"{type(e).__name__}: {str(e)[:200]}"}, timeout=30)
            finally:
                if os.path.exists(out):
                    os.remove(out)
        except Exception as e:
            print("Tatizo la mtandao:", e, flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()
