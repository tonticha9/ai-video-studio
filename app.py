"""Studio ya Video ya AI - tovuti (Flask) inayopokea maombi na kuyapeleka kwa worker wa GPU (Kaggle)."""
import hmac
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
RUN_TIMEOUT = 25 * 60       # sekunde: kazi ikizidi muda huu inahesabiwa imeshindwa
WORKER_ONLINE_SECS = 45
KEEP_VIDEOS = 30
QUALITIES = {"fast"}
ID_RE = re.compile(r"^[0-9a-f]{12}$")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024  # video hadi MB 60


def run(sql, args=(), fetch=None):
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, args)
        res = None
        if fetch == "one":
            res = cur.fetchone()
        elif fetch == "all":
            res = cur.fetchall()
        con.commit()
        return res
    finally:
        con.close()


def init_db():
    run("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, created REAL, started REAL, finished REAL,
        status TEXT, scene TEXT, dialogue TEXT, quality TEXT, error TEXT)""")
    run("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v REAL)")


init_db()


def touch_worker():
    run("INSERT OR REPLACE INTO meta (k, v) VALUES ('worker_seen', ?)", (time.time(),))


def worker_online():
    row = run("SELECT v FROM meta WHERE k='worker_seen'", fetch="one")
    return bool(row and time.time() - row["v"] < WORKER_ONLINE_SECS)


def expire_stale():
    now = time.time()
    run("""UPDATE jobs SET status='failed', finished=?, error='Muda umeisha (worker huenda amezima).'
           WHERE status='running' AND started < ?""", (now, now - RUN_TIMEOUT))


def check_worker():
    tok = request.headers.get("X-Worker-Token", "")
    if not WORKER_TOKEN or not hmac.compare_digest(tok, WORKER_TOKEN):
        abort(401)


def cleanup_videos():
    files = sorted(
        (os.path.join(VIDEO_DIR, f) for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4")),
        key=os.path.getmtime, reverse=True)
    for f in files[KEEP_VIDEOS:]:
        try:
            os.remove(f)
        except OSError:
            pass


# ---------- kurasa na API za watumiaji ----------
@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/api/status")
def api_status():
    expire_stale()
    n = run("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')", fetch="one")["n"]
    return jsonify(worker_online=worker_online(), queue=n)


@app.post("/api/jobs")
def api_create_job():
    data = request.get_json(silent=True) or {}
    scene = (data.get("scene") or "").strip()
    dialogue = (data.get("dialogue") or "").strip()
    quality = data.get("quality") or "fast"
    if len(scene) < 5:
        return jsonify(error="Eleza tukio (angalau herufi 5)."), 400
    if len(scene) > MAX_SCENE or len(dialogue) > MAX_DIALOGUE:
        return jsonify(error=f"Maelezo ni marefu mno (tukio hadi {MAX_SCENE}, mazungumzo hadi {MAX_DIALOGUE})."), 400
    if quality not in QUALITIES:
        return jsonify(error="Ubora haujulikani."), 400
    expire_stale()
    n = run("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')", fetch="one")["n"]
    if n >= MAX_QUEUE:
        return jsonify(error="Foleni imejaa, jaribu tena baadaye."), 429
    job_id = uuid.uuid4().hex[:12]
    run("INSERT INTO jobs (id, created, status, scene, dialogue, quality) VALUES (?,?,?,?,?,?)",
        (job_id, time.time(), "queued", scene, dialogue, quality))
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
        ahead = run("""SELECT COUNT(*) AS n FROM jobs
                       WHERE status IN ('queued','running') AND created < ?""",
                    (row["created"],), fetch="one")["n"]
    return jsonify(
        id=row["id"], status=row["status"], ahead=ahead, error=row["error"],
        video=f"/videos/{row['id']}.mp4" if row["status"] == "done" else None,
        worker_online=worker_online())


@app.get("/videos/<job_id>.mp4")
def get_video(job_id):
    if not ID_RE.match(job_id):
        abort(404)
    return send_from_directory(VIDEO_DIR, f"{job_id}.mp4", mimetype="video/mp4", conditional=True)


# ---------- API za worker (Kaggle) ----------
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
        row = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if row:
            con.execute("UPDATE jobs SET status='running', started=? WHERE id=?", (time.time(), row["id"]))
        con.execute("COMMIT")
    finally:
        con.close()
    if not row:
        return "", 204
    return jsonify(id=row["id"], scene=row["scene"], dialogue=row["dialogue"], quality=row["quality"])


@app.post("/api/worker/result/<job_id>")
def worker_result(job_id):
    check_worker()
    touch_worker()
    if not ID_RE.match(job_id):
        abort(404)
    row = run("SELECT status FROM jobs WHERE id=?", (job_id,), fetch="one")
    if not row:
        abort(404)
    f = request.files.get("video")
    if not f:
        return jsonify(error="video haipo"), 400
    f.save(os.path.join(VIDEO_DIR, f"{job_id}.mp4"))
    run("UPDATE jobs SET status='done', finished=?, error=NULL WHERE id=?", (time.time(), job_id))
    cleanup_videos()
    return jsonify(ok=True)


@app.post("/api/worker/fail/<job_id>")
def worker_fail(job_id):
    check_worker()
    touch_worker()
    if not ID_RE.match(job_id):
        abort(404)
    msg = ((request.get_json(silent=True) or {}).get("error") or "Hitilafu isiyojulikana")[:300]
    run("UPDATE jobs SET status='failed', finished=?, error=? WHERE id=?", (time.time(), msg, job_id))
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
