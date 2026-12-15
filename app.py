"""Flask API ya AI Video Studio v4.

Miradi (projects) yenye sehemu (parts) za ~16 s, mpango wa AI (LLM) wenye maswali,
picha (image-to-video / rejea), asilimia na logi ya moja kwa moja, na kuunganisha vipande.
"""
import base64
import hmac
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import time
import uuid

from flask import Flask, abort, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", "/tmp/aivideo")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
DB_PATH = os.path.join(DATA_DIR, "jobs.db")
os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "5"))
MAX_SCENE = 500
MAX_DIALOGUE = 300
MAX_CHARACTERS = 600
MAX_IDEA = 4000
MAX_FEEDBACK = 1000
MAX_JOB_SCENES = 12        # scenes kwa job moja (sehemu moja)
MAX_PLAN_SCENES = 60       # scenes kwa mradi mzima (~120 s)
MAX_UPLOAD = 6 * 1024 * 1024
RUN_TIMEOUT = 90 * 60
WORKER_ONLINE_SECS = 45
KEEP_VIDEOS = 80
KEEP_UPLOADS = 40
QUALITIES = {"fast", "balanced", "high"}
LANGS = {"sw", "en"}
VOICES = {"tts", "model"}
LENGTHS = {2, 4}
MODES = {"t2v", "i2v"}
CLIP_SECONDS = {2: 49 / 24.0, 4: 97 / 24.0}
SCENES_PER_PART = {2: 8, 4: 4}   # ~16.3 s kwa sehemu
WORDS_PER_SECOND = 2.3
ID_RE = re.compile(r"^[0-9a-f]{12}$")

# --- Gemini (hiari), kama ulivyofanya kwenye Food-detection: maktaba rasmi google-genai ---
GEMINI_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024


# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
def run(sql, args=(), fetch=None):
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, args)
        result = None
        if fetch == "one":
            result = cur.fetchone()
        elif fetch == "all":
            result = cur.fetchall()
        con.commit()
        return result
    finally:
        con.close()


def init_db():
    run("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, created REAL, started REAL, finished REAL,
        status TEXT, scene TEXT, dialogue TEXT, quality TEXT, error TEXT)""")
    run("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v REAL)")
    run("""CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY, created REAL, title TEXT, plan TEXT,
        parts_total INTEGER)""")
    existing = {r["name"] for r in run("PRAGMA table_info(jobs)", fetch="all")}
    for name, ddl in (
        ("characters", "TEXT"),
        ("characters_en", "TEXT"),
        ("scenes", "TEXT"),
        ("options", "TEXT"),
        ("done_clips", "INTEGER DEFAULT 0"),
        ("total_clips", "INTEGER DEFAULT 0"),
        ("stage", "TEXT"),
        ("percent", "REAL DEFAULT 0"),
        ("log", "TEXT"),
        ("project_id", "TEXT"),
        ("part_index", "INTEGER"),
        ("image_id", "TEXT"),
        ("prev_job_id", "TEXT"),
    ):
        if name not in existing:
            run(f"ALTER TABLE jobs ADD COLUMN {name} {ddl}")


init_db()


def touch_worker():
    run("INSERT OR REPLACE INTO meta (k, v) VALUES ('worker_seen', ?)", (time.time(),))


def worker_online():
    row = run("SELECT v FROM meta WHERE k='worker_seen'", fetch="one")
    return bool(row and time.time() - row["v"] < WORKER_ONLINE_SECS)


def expire_stale():
    now = time.time()
    run("""UPDATE jobs SET status='failed', finished=?,
           error='Muda umeisha (worker huenda amezima).'
           WHERE status='running' AND started < ?""",
        (now, now - RUN_TIMEOUT))


def check_worker():
    token = request.headers.get("X-Worker-Token", "")
    if not WORKER_TOKEN or not hmac.compare_digest(token, WORKER_TOKEN):
        abort(401)


def active_count():
    return run(
        "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')",
        fetch="one",
    )["n"]


def _cleanup_dir(path, suffixes, keep):
    files = sorted(
        (os.path.join(path, n) for n in os.listdir(path) if n.endswith(suffixes)),
        key=os.path.getmtime,
        reverse=True,
    )
    for old in files[keep:]:
        try:
            os.remove(old)
        except OSError:
            pass


def cleanup_videos():
    _cleanup_dir(VIDEO_DIR, (".mp4",), KEEP_VIDEOS)


def cleanup_uploads():
    _cleanup_dir(UPLOAD_DIR, (".jpg", ".png", ".webp"), KEEP_UPLOADS)


# ----------------------------------------------------------------------------
# Uthibitisho wa data
# ----------------------------------------------------------------------------
def clean_scenes(raw, limit):
    if not isinstance(raw, list):
        return None, "Scenes si sahihi."
    out = []
    for item in raw:
        if not isinstance(item, dict):
            return None, "Scenes si sahihi."
        scene = str(item.get("scene") or "").strip()
        scene_en = str(item.get("scene_en") or "").strip()
        dialogue = str(item.get("dialogue") or "").strip()
        if not scene and not dialogue:
            continue
        number = len(out) + 1
        if len(scene) < 5:
            return None, f"Scene {number}: eleza tukio (angalau herufi 5)."
        if len(scene) > MAX_SCENE or len(dialogue) > MAX_DIALOGUE or len(scene_en) > 800:
            return None, (
                f"Scene {number} ni ndefu mno "
                f"(tukio hadi {MAX_SCENE}, mazungumzo hadi {MAX_DIALOGUE})."
            )
        out.append({"scene": scene, "scene_en": scene_en, "dialogue": dialogue})
    if not out:
        return None, "Andika angalau scene moja."
    if len(out) > limit:
        return None, f"Scenes zisizidi {limit}."
    return out, None


def parse_options(data):
    lang = data.get("lang") or "sw"
    voice = data.get("voice") or "tts"
    try:
        length = int(data.get("length") or 2)
    except (TypeError, ValueError):
        length = 2
    chain = bool(data.get("chain", True))
    if lang not in LANGS or voice not in VOICES or length not in LENGTHS:
        return None, "Chaguo si sahihi."
    return {"lang": lang, "voice": voice, "length": length, "chain": chain}, None


def upload_path(image_id):
    if not image_id or not ID_RE.match(str(image_id)):
        return None
    for ext in ("jpg", "png", "webp"):
        path = os.path.join(UPLOAD_DIR, f"{image_id}.{ext}")
        if os.path.exists(path):
            return path
    return None


def insert_job(scenes, characters, characters_en, quality, options,
               project_id=None, part_index=None, image_id=None, prev_job_id=None):
    job_id = uuid.uuid4().hex[:12]
    run(
        """INSERT INTO jobs (id, created, status, scene, dialogue, quality,
                             characters, characters_en, scenes, options,
                             done_clips, total_clips, stage, percent, log,
                             project_id, part_index, image_id, prev_job_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (job_id, time.time(), "queued", scenes[0]["scene"], scenes[0]["dialogue"],
         quality, characters, characters_en,
         json.dumps(scenes, ensure_ascii=False), json.dumps(options),
         0, len(scenes), "queued", 0.0, "[]",
         project_id, part_index, image_id, prev_job_id),
    )
    return job_id


def load_json(text, default):
    try:
        value = json.loads(text) if text else default
        return value
    except ValueError:
        return default


def job_view(row, with_log=True):
    started = row["started"]
    elapsed = int(time.time() - started) if started and row["status"] == "running" else 0
    ahead = 0
    if row["status"] == "queued":
        ahead = run(
            """SELECT COUNT(*) AS n FROM jobs
               WHERE status IN ('queued','running') AND created < ?""",
            (row["created"],), fetch="one",
        )["n"]
    view = dict(
        id=row["id"],
        status=row["status"],
        ahead=ahead,
        error=row["error"],
        done_clips=row["done_clips"] or 0,
        total_clips=row["total_clips"] or 1,
        stage=row["stage"],
        percent=round(100.0 if row["status"] == "done" else (row["percent"] or 0.0), 1),
        elapsed=elapsed,
        part_index=row["part_index"],
        project_id=row["project_id"],
        video=f"/videos/{row['id']}.mp4" if row["status"] == "done" else None,
    )
    if with_log:
        view["log"] = load_json(row["log"], [])[-40:]
    return view


# ----------------------------------------------------------------------------
# Kurasa na hali
# ----------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/api/status")
def api_status():
    expire_stale()
    return jsonify(worker_online=worker_online(), queue=active_count(),
                   llm=bool(GEMINI_KEY))


# ----------------------------------------------------------------------------
# Picha (upload)
# ----------------------------------------------------------------------------
def sniff_image(head):
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp", "image/webp"
    return None, None


@app.post("/api/uploads")
def api_upload():
    uploaded = request.files.get("image")
    if not uploaded:
        return jsonify(error="Picha haipo."), 400
    data = uploaded.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        return jsonify(error="Picha ni kubwa mno (hadi MB 6)."), 413
    ext, _mime = sniff_image(data[:16])
    if not ext:
        return jsonify(error="Aina ya picha haikubaliki (tumia JPG, PNG au WEBP)."), 400
    image_id = uuid.uuid4().hex[:12]
    with open(os.path.join(UPLOAD_DIR, f"{image_id}.{ext}"), "wb") as handle:
        handle.write(data)
    cleanup_uploads()
    return jsonify(id=image_id)


@app.get("/api/uploads/<image_id>")
def api_get_upload(image_id):
    path = upload_path(image_id)
    if not path:
        abort(404)
    return send_from_directory(
        UPLOAD_DIR, os.path.basename(path), mimetype=sniff_image(open(path, "rb").read(16))[1]
    )


# ----------------------------------------------------------------------------
# Mpango (LLM + akiba ya kawaida)
# ----------------------------------------------------------------------------
PLAN_HITS = {}


def rate_limited(ip, limit=15, window=600):
    now = time.time()
    hits = [t for t in PLAN_HITS.get(ip, []) if now - t < window]
    if len(hits) >= limit:
        PLAN_HITS[ip] = hits
        return True
    hits.append(now)
    PLAN_HITS[ip] = hits
    return False


def dialogue_seconds(text):
    words = len(re.findall(r"\w+", re.sub(r"^[^:\n]{1,30}:", "", text or "", flags=re.M)))
    lines = len([x for x in re.split(r"[\n;]+", text or "") if x.strip()])
    return words / WORDS_PER_SECOND + 0.25 * lines if words else 0.0


def estimate_seconds(scenes, clip_s):
    return sum(max(clip_s, dialogue_seconds(s["dialogue"]) + 0.4) for s in scenes)


def extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Hakuna JSON kwenye jibu la AI.")
    return json.loads(text[start:end + 1])


PLAN_SYSTEM = """You are the planning brain of a short-video studio.
The user describes a video idea in any language (usually Swahili). The text may contain typos, slang,
broken sentences or unclear words: infer the most plausible meaning instead of complaining.
The generator makes clips of exactly {clip_s:.1f} seconds each (one scene per clip). A separate voice reads
the dialogue in Swahili, so dialogue must be short: at most {max_words} words per scene.

Do this:
1. "understanding": 1-2 Swahili sentences saying what you understood (including how you interpreted unclear words).
2. "characters_en": consistent visual description of every character in English (species/age/clothes/colors/marks).
   "characters": the same in {lang_name}.
3. "scenes": split the story into scenes. Each scene is ONE visual moment with one main action.
   "scene" in {lang_name}; "scene_en" in English, concrete and visual, present tense, camera and lighting cues welcome;
   "dialogue" as lines "Name: words" (Swahili) or "" if silent. Repeat the key look of the characters in scene_en.
4. Aim for about {n_target} scenes to fill roughly {duration} seconds. If the story truly needs more or fewer, return the natural number.
5. "estimated_seconds": how long the whole story naturally needs.
6. "questions": at most 3 short clarifying questions, ONLY if something important is missing or ambiguous
   (who, where, mood, ending). Each: {{"q": "...", "options": ["...", "..."]}} with 2-4 short suggested answers. Otherwise [].
7. If the user gave "answers" or "feedback", apply them and do not ask the same thing again. If the feedback says your earlier
   suggestions were unsuitable, follow the user's own words.
{image_note}
Write all user-facing text in {lang_name} (Swahili unless told otherwise). Return ONLY one JSON object:
{{"understanding": "", "characters": "", "characters_en": "", "estimated_seconds": 0,
  "scenes": [{{"scene": "", "scene_en": "", "dialogue": ""}}], "questions": [{{"q": "", "options": [""]}}]}}"""


def build_plan_request(req, clip_s):
    n_target = max(1, math.ceil(req["duration"] / clip_s))
    image_note = ""
    if req["mode"] == "i2v":
        image_note = ("A start image is provided. Scene 1 starts exactly from that image: describe what happens NEXT "
                      "(motion, speech), do not redescribe the whole picture. Take the characters' look from the image.")
    elif req.get("image_id"):
        image_note = ("A reference image of a character is provided. Scene 1 starts from that image; keep the character's look.")
    system = PLAN_SYSTEM.format(
        clip_s=clip_s, max_words=max(3, int(clip_s * WORDS_PER_SECOND)),
        lang_name="Swahili" if req["lang"] == "sw" else "English",
        n_target=n_target, duration=req["duration"], image_note=image_note)
    user = {
        "idea": req["idea"],
        "characters_hint": req["characters"],
        "duration_seconds": req["duration"],
        "answers": req["answers"],
        "feedback": req["feedback"],
        "previous_plan": req["previous_plan"],
    }
    return system, json.dumps(user, ensure_ascii=False)


def gemini_generate(system, user_text, image_bytes=None, image_mime=None):
    """Ita Gemini kwa google-genai (retry kwa 503/429, ondoa thinking_config ikikataliwa)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=GEMINI_KEY)
    parts = [types.Part.from_text(text=user_text)]
    if image_bytes:
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
    contents = [types.Content(role="user", parts=parts)]
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.5,
        max_output_tokens=8192,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    last_error = None
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL, contents=contents, config=config)
            return response.text
        except Exception as exc:
            last_error = exc
            msg = str(exc)
            if "INVALID_ARGUMENT" in msg and getattr(config, "thinking_config", None) is not None:
                config = config.model_copy(update={"thinking_config": None})
                continue
            if ("503" in msg or "429" in msg or "UNAVAILABLE" in msg) and attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            break
    raise RuntimeError(f"Gemini imeshindwa: {last_error}")


def llm_plan(req, clip_s):
    system, user_text = build_plan_request(req, clip_s)
    image_bytes = image_mime = None
    path = upload_path(req.get("image_id"))
    if path:
        with open(path, "rb") as handle:
            image_bytes = handle.read()
        image_mime = sniff_image(image_bytes[:16])[1]
    try:
        text = gemini_generate(system, user_text, image_bytes, image_mime)
    except Exception:
        if not image_bytes:
            raise
        text = gemini_generate(system, user_text)  # jaribu bila picha
    return extract_json(text)


def rule_plan(req, clip_s):
    """Akiba bila AI: gawanya maandishi kwa sentensi; hakuna 'kuelewa' kwa kina."""
    n_target = max(1, math.ceil(req["duration"] / clip_s))
    lines = []
    for raw_line in re.split(r"\n+", req["idea"]):
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        if re.match(r"^[^:]{1,30}:\s*\S", raw_line):
            lines.append(raw_line)  # mstari wa mazungumzo
        else:
            lines.extend(x.strip() for x in re.split(r"(?<=[.!?])\s+", raw_line) if x.strip())
    scenes = []
    for line in lines:
        if re.match(r"^[^:]{1,30}:\s*\S", line) and scenes:
            scenes[-1]["dialogue"] = (scenes[-1]["dialogue"] + "\n" + line).strip()
        else:
            scenes.append({"scene": line[:MAX_SCENE], "scene_en": "", "dialogue": ""})
    if len(scenes) > n_target:  # unganisha scenes jirani ili zilingane na muda
        size = math.ceil(len(scenes) / n_target)
        merged = []
        for i in range(0, len(scenes), size):
            chunk = scenes[i:i + size]
            merged.append({
                "scene": " ".join(c["scene"] for c in chunk)[:MAX_SCENE], "scene_en": "",
                "dialogue": "\n".join(c["dialogue"] for c in chunk if c["dialogue"])[:MAX_DIALOGUE]})
        scenes = merged
    return {
        "understanding": f"Nimegawa maandishi yako kuwa scenes {len(scenes)} (bila AI ya kupanga, kwa hiyo sijarekebisha maneno).",
        "characters": req["characters"], "characters_en": "",
        "scenes": scenes, "questions": [],
    }


def finalize_plan(raw, req, clip_s):
    scenes = []
    for item in raw.get("scenes") or []:
        if not isinstance(item, dict):
            continue
        scene = str(item.get("scene") or "").strip()[:MAX_SCENE]
        if len(scene) < 5:
            continue
        scenes.append({
            "scene": scene,
            "scene_en": str(item.get("scene_en") or "").strip()[:800],
            "dialogue": str(item.get("dialogue") or "").strip()[:MAX_DIALOGUE],
        })
    scenes = scenes[:MAX_PLAN_SCENES]
    if not scenes:
        raise ValueError("Mpango hauna scenes.")

    needed = estimate_seconds(scenes, clip_s)
    try:
        hint = float(raw.get("estimated_seconds") or 0)
        if 0 < hint < 600:
            needed = max(needed, hint)
    except (TypeError, ValueError):
        pass

    questions = []
    for q in (raw.get("questions") or [])[:3]:
        if not isinstance(q, dict) or not str(q.get("q") or "").strip():
            continue
        options = []
        for opt in (q.get("options") or [])[:4]:
            label = str(opt.get("label") if isinstance(opt, dict) else opt).strip()
            if label:
                options.append({"label": label[:120]})
        questions.append({"id": f"q{len(questions) + 1}", "q": str(q["q"]).strip()[:300], "options": options})

    duration = req["duration"]
    n_target = max(1, math.ceil(duration / clip_s))
    answered_mismatch = any(a.get("id") == "mismatch" for a in req["answers"] if isinstance(a, dict))
    if not answered_mismatch:
        if len(scenes) > n_target + 1 or needed > duration + 1.5:
            fit = max(2, math.ceil(max(needed, len(scenes) * clip_s)))
            questions.append({"id": "mismatch", "q": (
                f"Script yako inahitaji takriban sekunde {needed:.1f} (scenes {len(scenes)}), lakini umechagua sekunde {duration}. Ungependa nifanyeje?"),
                "options": [{"label": f"Tumia sekunde {fit}", "set_duration": fit},
                            {"label": f"Endelea na sekunde {duration} (nifupishe)"}]})
        elif len(scenes) < n_target - 1:
            fit = max(2, math.ceil(max(needed, len(scenes) * clip_s)))
            questions.append({"id": "mismatch", "q": (
                f"Maandishi yako yanatosha takriban sekunde {needed:.1f}, lakini umechagua sekunde {duration}. Ungependa nifanyeje?"),
                "options": [{"label": f"Tumia sekunde {fit}", "set_duration": fit},
                            {"label": "Ongeza matukio ili ijaze muda wote"}]})

    spp = SCENES_PER_PART[req["length"]]
    return {
        "understanding": str(raw.get("understanding") or "").strip()[:600],
        "characters": str(raw.get("characters") or req["characters"] or "").strip()[:MAX_CHARACTERS],
        "characters_en": str(raw.get("characters_en") or "").strip()[:MAX_CHARACTERS],
        "scenes": scenes, "questions": questions,
        "needed_seconds": round(needed, 1),
        "actual_seconds": round(len(scenes) * clip_s, 1),
        "duration": duration, "scenes_per_part": spp,
        "parts_total": math.ceil(len(scenes) / spp),
    }


@app.post("/api/plan")
def api_plan():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    if rate_limited(ip):
        return jsonify(error="Maombi mengi mno ya kupanga. Subiri dakika chache."), 429
    data = request.get_json(silent=True) or {}
    idea = str(data.get("idea") or "").strip()
    if len(idea) < 3:
        return jsonify(error="Andika wazo lako kwanza."), 400
    if len(idea) > MAX_IDEA:
        return jsonify(error=f"Wazo ni refu mno (hadi herufi {MAX_IDEA})."), 400
    options, error = parse_options(data)
    if error:
        return jsonify(error=error), 400
    mode = data.get("mode") or "t2v"
    if mode not in MODES:
        return jsonify(error="Aina ya video haijulikani."), 400
    try:
        duration = max(2, min(120, int(float(data.get("duration") or 10))))
    except (TypeError, ValueError):
        duration = 10
    image_id = data.get("image_id") or None
    if image_id and not upload_path(image_id):
        return jsonify(error="Picha haipatikani, ipakie tena."), 400
    if mode == "i2v" and not image_id:
        return jsonify(error="Pakia picha kwanza."), 400
    answers = data.get("answers") if isinstance(data.get("answers"), list) else []
    previous = data.get("previous_plan") if isinstance(data.get("previous_plan"), dict) else None
    req = {
        "idea": idea, "characters": str(data.get("characters") or "").strip()[:MAX_CHARACTERS],
        "duration": duration, "length": options["length"], "lang": options["lang"], "mode": mode,
        "image_id": image_id, "answers": answers[:6],
        "feedback": str(data.get("feedback") or "").strip()[:MAX_FEEDBACK],
        "previous_plan": previous,
    }
    clip_s = CLIP_SECONDS[options["length"]]

    note, used_llm = "", False
    try:
        if not GEMINI_KEY:
            raise RuntimeError("Gemini haijawekwa")
        raw = llm_plan(req, clip_s)
        plan = finalize_plan(raw, req, clip_s)
        used_llm = True
    except Exception as exc:  # AI ikishindwa, tumia mpangilio wa kawaida
        app.logger.warning("LLM plan failed: %s", exc)
        plan = finalize_plan(rule_plan(req, clip_s), req, clip_s)
        note = ("AI ya kupanga haijawekwa, nimetumia mpangilio wa kawaida (hakuna uelewa wa kina)."
                if not GEMINI_KEY else "AI ya kupanga imeshindwa kwa sasa; nimetumia mpangilio wa kawaida.")
    plan["llm_used"] = used_llm
    plan["note"] = note
    return jsonify(plan)


# ----------------------------------------------------------------------------
# Kazi moja (njia ya zamani, bado inafanya kazi)
# ----------------------------------------------------------------------------
@app.post("/api/jobs")
def api_create_job():
    data = request.get_json(silent=True) or {}
    quality = data.get("quality") or "fast"
    characters = str(data.get("characters") or "").strip()
    raw_scenes = data.get("scenes")
    if raw_scenes is None:
        raw_scenes = [{"scene": data.get("scene") or "", "dialogue": data.get("dialogue") or ""}]
    scenes, error = clean_scenes(raw_scenes, MAX_JOB_SCENES)
    if error:
        return jsonify(error=error), 400
    if len(characters) > MAX_CHARACTERS:
        return jsonify(error=f"Maelezo ya wahusika yasizidi {MAX_CHARACTERS}."), 400
    if quality not in QUALITIES:
        return jsonify(error="Ubora haujulikani."), 400
    options, error = parse_options(data)
    if error:
        return jsonify(error=error), 400
    expire_stale()
    if active_count() >= MAX_QUEUE:
        return jsonify(error="Foleni imejaa, jaribu tena baadaye."), 429
    image_id = data.get("image_id") or None
    if image_id and not upload_path(image_id):
        return jsonify(error="Picha haipatikani, ipakie tena."), 400
    job_id = insert_job(scenes, characters, str(data.get("characters_en") or "")[:MAX_CHARACTERS],
                        quality, options, image_id=image_id)
    return jsonify(id=job_id)


@app.get("/api/jobs/<job_id>")
def api_get_job(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    expire_stale()
    row = run("SELECT * FROM jobs WHERE id=?", (job_id,), fetch="one")
    if not row:
        abort(404)
    view = job_view(row)
    view["worker_online"] = worker_online()
    return jsonify(view)


def cancel_job_row(job_id):
    """Rudisha (ok, status)."""
    expire_stale()
    con = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            con.execute("COMMIT")
            return None, None
        if row["status"] not in ("queued", "running"):
            con.execute("COMMIT")
            return False, row["status"]
        con.execute(
            """UPDATE jobs SET status='cancelled', finished=?,
               error='Imeghairiwa na mtumiaji.'
               WHERE id=? AND status IN ('queued','running')""",
            (time.time(), job_id),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    try:
        os.remove(os.path.join(VIDEO_DIR, f"{job_id}.mp4"))
    except FileNotFoundError:
        pass
    return True, "cancelled"


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    ok, status = cancel_job_row(job_id)
    if ok is None:
        abort(404)
    if not ok:
        return jsonify(ok=False, status=status,
                       message="Kazi tayari imekamilika au imesimama."), 409
    return jsonify(ok=True, status="cancelled")


@app.get("/videos/<job_id>.mp4")
def get_video(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    return send_from_directory(VIDEO_DIR, f"{job_id}.mp4",
                               mimetype="video/mp4", conditional=True)


# ----------------------------------------------------------------------------
# Miradi (projects) na sehemu (parts)
# ----------------------------------------------------------------------------
def latest_jobs_by_part(project_id):
    rows = run("SELECT * FROM jobs WHERE project_id=? ORDER BY part_index, created",
               (project_id,), fetch="all")
    latest = {}
    for row in rows:
        latest[row["part_index"]] = row  # ya mwisho (retry) inashinda
    return latest


def start_part(project_id, plan, part_index):
    """Tengeneza job ya sehemu moja ya mradi."""
    options = plan["options"]
    spp = SCENES_PER_PART[options["length"]]
    scenes = plan["scenes"][part_index * spp:(part_index + 1) * spp]
    prev_job_id, image_id = None, None
    if part_index == 0:
        image_id = plan.get("image_id")
    elif options.get("chain", True):
        prev = latest_jobs_by_part(project_id).get(part_index - 1)
        if prev and prev["status"] == "done" and os.path.exists(
                os.path.join(VIDEO_DIR, f"{prev['id']}.mp4")):
            prev_job_id = prev["id"]
    return insert_job(scenes, plan.get("characters", ""), plan.get("characters_en", ""),
                      plan["quality"], options, project_id=project_id,
                      part_index=part_index, image_id=image_id, prev_job_id=prev_job_id)


@app.post("/api/projects")
def api_create_project():
    data = request.get_json(silent=True) or {}
    scenes, error = clean_scenes(data.get("scenes"), MAX_PLAN_SCENES)
    if error:
        return jsonify(error=error), 400
    options, error = parse_options(data)
    if error:
        return jsonify(error=error), 400
    quality = data.get("quality") or "fast"
    if quality not in QUALITIES:
        return jsonify(error="Ubora haujulikani."), 400
    characters = str(data.get("characters") or "").strip()
    characters_en = str(data.get("characters_en") or "").strip()
    if len(characters) > MAX_CHARACTERS or len(characters_en) > MAX_CHARACTERS:
        return jsonify(error=f"Maelezo ya wahusika yasizidi {MAX_CHARACTERS}."), 400
    image_id = data.get("image_id") or None
    if image_id and not upload_path(image_id):
        return jsonify(error="Picha haipatikani, ipakie tena."), 400
    mode = data.get("mode") or "t2v"
    if mode not in MODES or (mode == "i2v" and not image_id):
        return jsonify(error="Aina ya video au picha si sahihi."), 400
    expire_stale()
    if active_count() >= MAX_QUEUE:
        return jsonify(error="Foleni imejaa, jaribu tena baadaye."), 429

    spp = SCENES_PER_PART[options["length"]]
    plan = {"scenes": scenes, "characters": characters, "characters_en": characters_en,
            "options": options, "quality": quality, "image_id": image_id, "mode": mode}
    project_id = uuid.uuid4().hex[:12]
    parts_total = math.ceil(len(scenes) / spp)
    title = (str(data.get("title") or "").strip() or scenes[0]["scene"])[:80]
    run("INSERT INTO projects (id, created, title, plan, parts_total) VALUES (?,?,?,?,?)",
        (project_id, time.time(), title, json.dumps(plan, ensure_ascii=False), parts_total))
    job_id = start_part(project_id, plan, 0)
    return jsonify(id=project_id, job_id=job_id, parts_total=parts_total)


def project_or_404(project_id):
    if not ID_RE.match(project_id):
        abort(404)
    row = run("SELECT * FROM projects WHERE id=?", (project_id,), fetch="one")
    if not row:
        abort(404)
    return row, json.loads(row["plan"])


@app.get("/api/projects/<project_id>")
def api_get_project(project_id):
    expire_stale()
    row, plan = project_or_404(project_id)
    options = plan["options"]
    spp = SCENES_PER_PART[options["length"]]
    clip_s = CLIP_SECONDS[options["length"]]
    total_scenes = len(plan["scenes"])
    latest = latest_jobs_by_part(project_id)
    last_index = max(latest) if latest else -1
    parts = []
    for index in range(row["parts_total"]):
        job = latest.get(index)
        first, last = index * spp, min(total_scenes, (index + 1) * spp)
        item = {"index": index, "scenes": [first + 1, last],
                "seconds": round((last - first) * clip_s, 1), "status": "waiting"}
        if job:
            # logi inatumwa kwa sehemu ya mwisho tu (kupunguza data)
            item.update(job_view(job, with_log=(index == last_index)))
        parts.append(item)
    last_job = latest.get(last_index)
    last_status = last_job["status"] if last_job else None
    done_parts = [p for p in parts if p["status"] == "done"]
    can_next = bool(last_status == "done" and last_index + 1 < row["parts_total"])
    can_retry = bool(last_status in ("failed", "cancelled"))
    merged_path = os.path.join(VIDEO_DIR, f"{project_id}.mp4")
    return jsonify(
        id=project_id, title=row["title"], parts_total=row["parts_total"],
        scenes_total=total_scenes, scenes_per_part=spp, options=options,
        mode=plan.get("mode", "t2v"), parts=parts, active_index=last_index,
        can_next=can_next, can_retry=can_retry, next_index=last_index + 1,
        done_parts=len(done_parts), worker_online=worker_online(),
        merged_video=f"/videos/{project_id}.mp4" if os.path.exists(merged_path) else None,
    )


@app.post("/api/projects/<project_id>/next")
def api_project_next(project_id):
    row, plan = project_or_404(project_id)
    body = request.get_json(silent=True) or {}
    expire_stale()
    latest = latest_jobs_by_part(project_id)
    last_index = max(latest) if latest else -1
    last = latest.get(last_index)
    if last and last["status"] in ("queued", "running"):
        return jsonify(error="Sehemu iliyotangulia bado inatengenezwa."), 409
    if active_count() >= MAX_QUEUE:
        return jsonify(error="Foleni imejaa, jaribu tena baadaye."), 429
    if last and last["status"] == "done":
        index = last_index + 1
    elif last and last["status"] in ("failed", "cancelled") and body.get("retry"):
        index = last_index
    else:
        return jsonify(error="Hakuna sehemu ya kuendelea nayo."), 409
    if index >= row["parts_total"]:
        return jsonify(error="Sehemu zote zimekamilika."), 409
    job_id = start_part(project_id, plan, index)
    return jsonify(job_id=job_id, part_index=index)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


@app.post("/api/projects/<project_id>/merge")
def api_project_merge(project_id):
    project_or_404(project_id)
    latest = latest_jobs_by_part(project_id)
    paths = []
    for index in sorted(latest):
        job = latest[index]
        path = os.path.join(VIDEO_DIR, f"{job['id']}.mp4")
        if job["status"] == "done" and os.path.exists(path):
            paths.append(path)
    if not paths:
        return jsonify(error="Hakuna vipande vilivyokamilika vya kuunganisha."), 400
    ffmpeg = ffmpeg_exe()
    if not ffmpeg:
        return jsonify(error="ffmpeg haipatikani kwenye seva."), 500
    out_path = os.path.join(VIDEO_DIR, f"{project_id}.mp4")
    if len(paths) == 1:
        shutil.copy(paths[0], out_path)
    else:
        list_file = os.path.join(DATA_DIR, f"merge_{project_id}.txt")
        with open(list_file, "w", encoding="utf-8") as handle:
            for path in paths:
                handle.write(f"file '{path}'\n")
        try:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_file,
                 "-c", "copy", "-movflags", "+faststart", out_path + ".tmp.mp4"],
                check=True, timeout=100)
            os.replace(out_path + ".tmp.mp4", out_path)
        except (subprocess.SubprocessError, OSError):
            return jsonify(error="Kuunganisha kumeshindikana."), 500
        finally:
            try:
                os.remove(list_file)
            except OSError:
                pass
    return jsonify(video=f"/videos/{project_id}.mp4", parts=len(paths))


# ----------------------------------------------------------------------------
# API za worker wa Kaggle
# ----------------------------------------------------------------------------
@app.post("/api/worker/ping")
def worker_ping():
    check_worker()
    touch_worker()
    return jsonify(ok=True)


@app.get("/api/worker/next")
def worker_next():
    check_worker()
    touch_worker()
    expire_stale()

    con = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1"
        ).fetchone()
        if row:
            con.execute(
                "UPDATE jobs SET status='running', started=?, stage='inaanza', percent=0 "
                "WHERE id=? AND status='queued'", (time.time(), row["id"]))
        con.execute("COMMIT")
    finally:
        con.close()

    if not row:
        return "", 204
    scenes = load_json(row["scenes"], None) or [
        {"scene": row["scene"], "dialogue": row["dialogue"] or ""}]
    return jsonify(
        id=row["id"], scene=row["scene"], dialogue=row["dialogue"], quality=row["quality"],
        characters=row["characters"] or "", characters_en=row["characters_en"] or "",
        scenes=scenes, options=load_json(row["options"], {}),
        image_id=row["image_id"], prev_job_id=row["prev_job_id"],
        project_id=row["project_id"], part_index=row["part_index"],
    )


@app.post("/api/worker/progress/<job_id>")
def worker_progress(job_id):
    check_worker()
    touch_worker()
    if not ID_RE.match(job_id):
        abort(404)
    body = request.get_json(silent=True) or {}
    try:
        done = int(body.get("done", 0))
        total = int(body.get("total", 1))
        percent = max(0.0, min(99.0, float(body.get("percent", 0))))
    except (TypeError, ValueError):
        done, total, percent = 0, 1, 0.0
    stage = str(body.get("stage") or "")[:80]
    message = str(body.get("log") or "").strip()[:300]

    row = run("SELECT log FROM jobs WHERE id=? AND status='running'", (job_id,), fetch="one")
    if not row:
        return jsonify(ok=False), 409
    log = load_json(row["log"], [])
    if message:
        log.append({"t": int(time.time()), "m": message})
        log = log[-60:]
    run("""UPDATE jobs SET done_clips=?, total_clips=?, stage=?,
           percent=MAX(COALESCE(percent,0), ?), log=?
           WHERE id=? AND status='running'""",
        (done, total, stage, percent, json.dumps(log, ensure_ascii=False), job_id))
    return jsonify(ok=True)


@app.post("/api/worker/result/<job_id>")
def worker_result(job_id):
    check_worker()
    touch_worker()
    if not ID_RE.match(job_id):
        abort(404)

    row = run("SELECT status FROM jobs WHERE id=?", (job_id,), fetch="one")
    if not row:
        abort(404)
    if row["status"] == "cancelled":
        return jsonify(error="Kazi imeghairiwa; video haitapokelewa."), 409
    if row["status"] != "running":
        return jsonify(error="Kazi haipo kwenye hali ya running."), 409

    uploaded = request.files.get("video")
    if not uploaded:
        return jsonify(error="video haipo"), 400

    final_path = os.path.join(VIDEO_DIR, f"{job_id}.mp4")
    temp_path = final_path + ".uploading"
    uploaded.save(temp_path)
    os.replace(temp_path, final_path)

    run("""UPDATE jobs SET status='done', finished=?, error=NULL, percent=100
           WHERE id=? AND status='running'""", (time.time(), job_id))
    current = run("SELECT status FROM jobs WHERE id=?", (job_id,), fetch="one")
    if not current or current["status"] != "done":
        try:
            os.remove(final_path)
        except FileNotFoundError:
            pass
        return jsonify(error="Kazi ilighairiwa kabla video haijahifadhiwa."), 409

    cleanup_videos()
    return jsonify(ok=True)


@app.post("/api/worker/fail/<job_id>")
def worker_fail(job_id):
    check_worker()
    touch_worker()
    if not ID_RE.match(job_id):
        abort(404)
    message = ((request.get_json(silent=True) or {}).get("error") or "Hitilafu isiyojulikani")[:300]
    run("""UPDATE jobs SET status='failed', finished=?, error=?
           WHERE id=? AND status='running'""", (time.time(), message, job_id))
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
