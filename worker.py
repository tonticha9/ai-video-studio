"""Kaggle GPU worker wa AI Video Studio, mwenye uwezo wa kughairi kazi."""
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
QUALITY = {"fast": dict(height=224, width=384, num_frames=49)}

pipe = None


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


def load_pipe():
    global pipe
    if MOCK:
        print("MOCK mode: modeli ya GPU haitapakiwa.", flush=True)
        return

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from diffusers import Kandinsky6TI2VAPipeline

    pipe = Kandinsky6TI2VAPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_sequential_cpu_offload()
    try:
        pipe.vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )
    except TypeError:
        pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    print("Modeli imepakiwa.", flush=True)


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

    def cancellation_callback(_pipeline, _step_index, _timestep, callback_kwargs):
        if job_is_cancelled(job["id"]):
            raise JobCancelled()
        return callback_kwargs

    output = pipe(
        prompt=prompt,
        num_inference_steps=10,
        guidance_scale=1.0,
        expand_prompts=EXPAND,
        callback_on_step_end=cancellation_callback,
        **config,
    )

    if job_is_cancelled(job["id"]):
        del output
        torch.cuda.empty_cache()
        raise JobCancelled()

    encode_video(
        output.frames[0],
        fps=24,
        output_path=output_path,
        audio=output.audio[0][None],
        audio_sample_rate=pipe.audio_sample_rate,
    )
    del output
    torch.cuda.empty_cache()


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

    print("Worker anasubiri kaziâ€¦", flush=True)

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
                generate(job, output_path)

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