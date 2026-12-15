"""Flask API ya AI Video Studio: foleni, worker wa Kaggle, na kughairi kazi."""
import hmac
import json
import os
import re
import sqlite3
import time
import uuid

from flask import Flask, abort, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", "/tmp/aivideo")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
DB_PATH = os.path.join(DATA_DIR, "jobs.db")
os.makedirs(VIDEO_DIR, exist_ok=True)

WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")
MAX_QUEUE = int(os.environ.get("MAX_QUEUE", "5"))
MAX_SCENE = 500
MAX_DIALOGUE = 300
MAX_CHARACTERS = 600
MAX_SCENES = 12
RUN_TIMEOUT = 90 * 60
WORKER_ONLINE_SECS = 45
KEEP_VIDEOS = 30
QUALITIES = {"fast", "balanced", "high"}
LANGS = {"sw", "en"}
VOICES = {"tts", "model"}
LENGTHS = {2, 4}
ID_RE = re.compile(r"^[0-9a-f]{12}$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024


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
    # Ongeza safu mpya kwenye database ya zamani (migration salama).
    existing = {r["name"] for r in run("PRAGMA table_info(jobs)", fetch="all")}
    for name, ddl in (
        ("characters", "TEXT"),
        ("scenes", "TEXT"),
        ("options", "TEXT"),
        ("done_clips", "INTEGER DEFAULT 0"),
        ("total_clips", "INTEGER DEFAULT 0"),
        ("stage", "TEXT"),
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


def cleanup_videos():
    files = sorted(
        (os.path.join(VIDEO_DIR, name) for name in os.listdir(VIDEO_DIR)
         if name.endswith(".mp4")),
        key=os.path.getmtime,
        reverse=True,
    )
    for path in files[KEEP_VIDEOS:]:
        try:
            os.remove(path)
        except OSError:
            pass


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/api/status")
def api_status():
    expire_stale()
    count = run(
        "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')",
        fetch="one",
    )["n"]
    return jsonify(worker_online=worker_online(), queue=count)


@app.post("/api/jobs")
def api_create_job():
    data = request.get_json(silent=True) or {}
    quality = data.get("quality") or "fast"
    characters = (data.get("characters") or "").strip()

    # Msaada wa toleo la zamani: scene + dialogue moja.
    raw_scenes = data.get("scenes")
    if raw_scenes is None:
        raw_scenes = [{
            "scene": data.get("scene") or "",
            "dialogue": data.get("dialogue") or "",
        }]
    if not isinstance(raw_scenes, list):
        return jsonify(error="Scenes si sahihi."), 400

    scenes = []
    for item in raw_scenes:
        if not isinstance(item, dict):
            return jsonify(error="Scenes si sahihi."), 400
        scene = (item.get("scene") or "").strip()
        dialogue = (item.get("dialogue") or "").strip()
        if not scene and not dialogue:
            continue  # ruka scene tupu
        if len(scene) < 5:
            return jsonify(
                error=f"Scene {len(scenes) + 1}: eleza tukio (angalau herufi 5)."
            ), 400
        if len(scene) > MAX_SCENE or len(dialogue) > MAX_DIALOGUE:
            return jsonify(
                error=f"Scene {len(scenes) + 1} ni ndefu mno "
                      f"(tukio hadi {MAX_SCENE}, mazungumzo hadi {MAX_DIALOGUE})."
            ), 400
        scenes.append({"scene": scene, "dialogue": dialogue})

    if not scenes:
        return jsonify(error="Andika angalau scene moja."), 400
    if len(scenes) > MAX_SCENES:
        return jsonify(error=f"Scenes zisizidi {MAX_SCENES}."), 400
    if len(characters) > MAX_CHARACTERS:
        return jsonify(error=f"Maelezo ya wahusika yasizidi {MAX_CHARACTERS}."), 400
    if quality not in QUALITIES:
        return jsonify(error="Ubora haujulikani."), 400

    lang = data.get("lang") or "sw"
    voice = data.get("voice") or "tts"
    try:
        length = int(data.get("length") or 2)
    except (TypeError, ValueError):
        length = 2
    chain = bool(data.get("chain", True))
    if lang not in LANGS or voice not in VOICES or length not in LENGTHS:
        return jsonify(error="Chaguo si sahihi."), 400
    options = {"lang": lang, "voice": voice, "length": length, "chain": chain}

    expire_stale()
    count = run(
        "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')",
        fetch="one",
    )["n"]
    if count >= MAX_QUEUE:
        return jsonify(error="Foleni imejaa, jaribu tena baadaye."), 429

    job_id = uuid.uuid4().hex[:12]
    run(
        """INSERT INTO jobs (id, created, status, scene, dialogue, quality,
                             characters, scenes, options, done_clips,
                             total_clips, stage)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (job_id, time.time(), "queued", scenes[0]["scene"],
         scenes[0]["dialogue"], quality, characters,
         json.dumps(scenes, ensure_ascii=False),
         json.dumps(options), 0, len(scenes), "queued"),
    )
    return jsonify(id=job_id)


@app.get("/api/jobs/<job_id>")
def api_get_job(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    expire_stale()
    row = run("SELECT * FROM jobs WHERE id=?", (job_id,), fetch="one")
    if not row:
        abort(404)

    ahead = 0
    if row["status"] == "queued":
        ahead = run(
            """SELECT COUNT(*) AS n FROM jobs
               WHERE status IN ('queued','running') AND created < ?""",
            (row["created"],),
            fetch="one",
        )["n"]

    return jsonify(
        id=row["id"],
        status=row["status"],
        ahead=ahead,
        error=row["error"],
        done_clips=row["done_clips"] or 0,
        total_clips=row["total_clips"] or 1,
        stage=row["stage"],
        video=f"/videos/{row['id']}.mp4" if row["status"] == "done" else None,
        worker_online=worker_online(),
    )


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id):
    """Ghairi kazi ikiwa bado ipo kwenye foleni au inachakatwa."""
    if not ID_RE.match(job_id):
        abort(404)

    expire_stale()
    now = time.time()
    con = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT status FROM jobs WHERE id=?", (job_id,)
        ).fetchone()

        if row is None:
            con.execute("COMMIT")
            abort(404)

        if row["status"] not in ("queued", "running"):
            con.execute("COMMIT")
            return jsonify(
                ok=False,
                status=row["status"],
                message="Kazi tayari imekamilika au imesimama.",
            ), 409

        con.execute(
            """UPDATE jobs SET status='cancelled', finished=?,
               error='Imeghairiwa na mtumiaji.'
               WHERE id=? AND status IN ('queued','running')""",
            (now, job_id),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()

    # Ondoa faili lolote lililobaki kwa job hii.
    try:
        os.remove(os.path.join(VIDEO_DIR, f"{job_id}.mp4"))
    except FileNotFoundError:
        pass

    return jsonify(ok=True, status="cancelled")


@app.get("/videos/<job_id>.mp4")
def get_video(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    return send_from_directory(
        VIDEO_DIR, f"{job_id}.mp4",
        mimetype="video/mp4", conditional=True
    )


# ---------- API za worker wa Kaggle ----------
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
                "UPDATE jobs SET status='running', started=? "
                "WHERE id=? AND status='queued'",
                (time.time(), row["id"]),
            )
        con.execute("COMMIT")
    finally:
        con.close()

    if not row:
        return "", 204
    try:
        scenes = json.loads(row["scenes"]) if row["scenes"] else None
    except ValueError:
        scenes = None
    if not scenes:
        scenes = [{"scene": row["scene"], "dialogue": row["dialogue"] or ""}]
    try:
        options = json.loads(row["options"]) if row["options"] else {}
    except ValueError:
        options = {}
    return jsonify(
        id=row["id"], scene=row["scene"],
        dialogue=row["dialogue"], quality=row["quality"],
        characters=row["characters"] or "", scenes=scenes, options=options,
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
    except (TypeError, ValueError):
        done, total = 0, 1
    stage = str(body.get("stage") or "")[:60]
    run(
        """UPDATE jobs SET done_clips=?, total_clips=?, stage=?
           WHERE id=? AND status='running'""",
        (done, total, stage, job_id),
    )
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

    # UPDATE yenye sharti huzuia job iliyoghairiwa kuwa done tena.
    changed = run(
        """UPDATE jobs SET status='done', finished=?, error=NULL
           WHERE id=? AND status='running'""",
        (time.time(), job_id),
    )
    if changed is None:
        # run() hurudisha None kwa UPDATE; soma status kuthibitisha ushindi wa race.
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

    message = (
        (request.get_json(silent=True) or {}).get("error")
        or "Hitilafu isiyojulikana"
    )[:300]
    run(
        """UPDATE jobs SET status='failed', finished=?, error=?
           WHERE id=? AND status='running'""",
        (time.time(), message, job_id),
    )
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )