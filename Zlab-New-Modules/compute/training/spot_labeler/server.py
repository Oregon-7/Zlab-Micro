"""Local, loopback-only annotation desk for the Zlab spot training set."""

import argparse
import hashlib
import io
import json
import math
import secrets
import sqlite3
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ASSETS = {"index.html": "text/html; charset=utf-8", "label.js": "text/javascript", "label.css": "text/css"}
LIMIT = 24 * 1024 * 1024


def tiles(record, size):
    """Non-model crops from the three existing reference centers."""
    w, h = size
    if "anchors" not in record:
        return [{"key": "1-1", "box": [0, 0, w, h]}]
    rows, cols = record["rows"], record["cols"]
    a, b, c = [(x * w, y * h) for x, y in record["anchors"]]
    dx = [(b[i] - a[i]) / (cols - 1) for i in (0, 1)]
    dy = [(c[i] - a[i]) / (rows - 1) for i in (0, 1)]
    r = round(min(math.hypot(*dx), math.hypot(*dy)) * 0.485)
    result = []
    for row in range(rows):
        for col in range(cols):
            x, y = [round(a[i] + col * dx[i] + row * dy[i]) for i in (0, 1)]
            box = [max(0, x - r), max(0, y - r), min(w, x + r), min(h, y + r)]
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Invalid crop")
            result.append({"key": f"{row + 1}-{col + 1}", "box": box})
    return result


def decode(data):
    with Image.open(io.BytesIO(data)) as picture:
        if (
            picture.format not in ("JPEG", "PNG", "WEBP", "TIFF", "BMP")
            or picture.width * picture.height > 24000000
            or getattr(picture, "n_frames", 1) != 1
        ):
            raise ValueError("Unsupported image or size")
        return ImageOps.exif_transpose(picture).convert("RGB")


def png(im):
    stream = io.BytesIO()
    im.save(stream, "PNG")
    return stream.getvalue()


def checked(data, box):
    width, height = box[2] - box[0], box[3] - box[1]
    state, marks = data["state"], data["marks"]
    if state not in ("draft", "done", "empty", "skip") or not isinstance(marks, list) or len(marks) > 5000:
        raise ValueError("Invalid state")
    if (state == "done" and not marks) or (state == "empty" and marks):
        raise ValueError("Review the circles first")
    for circle in marks:
        if (
            not isinstance(circle, list)
            or len(circle) != 3
            or not all(type(n) in (int, float) and math.isfinite(n) for n in circle)
        ):
            raise ValueError("Invalid circle")
        x, y, r = circle
        if not (0 <= x < width and 0 <= y < height and 0.5 <= r <= max(width, height)):
            raise ValueError("Outside image")
    note = {"state": state, "marks": marks}
    if "hint" in data:
        hint = data["hint"]
        if (
            not isinstance(hint, list)
            or len(hint) != 2
            or not all(isinstance(v, str) and len(v) <= 300 for v in hint)
        ):
            raise ValueError("Invalid review hint")
        note["hint"] = hint
    return note


def yolo_boxes(marks, w, h):
    rows = []
    for x, y, r in marks:
        left, top, right, bottom = max(0, x - r), max(0, y - r), min(w, x + r), min(h, y + r)
        coords = ((left + right) / (2 * w), (top + bottom) / (2 * h), (right - left) / w, (bottom - top) / h)
        rows.append("0 " + " ".join(f"{v:.8f}" for v in coords) + "\n")
    return "".join(rows)


class Desk:
    def __init__(self, root):
        self.root = root
        self.folder = root / "manual"
        self.folder.mkdir(exist_ok=True, parents=True)
        self.db = sqlite3.connect(self.folder / "annotations.sqlite3", check_same_thread=False)
        self.lock = threading.RLock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS photos(id TEXT PRIMARY KEY, meta TEXT);
            CREATE TABLE IF NOT EXISTS edits(
                tile TEXT, rev INTEGER, data TEXT,
                recorded TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(tile,rev));
        """)
        self.photos, self.paths = {}, {}
        for _, meta in self.db.execute("SELECT * FROM photos ORDER BY rowid"):
            record = json.loads(meta)
            self.register(record, self.folder / (record["id"] + ".png"))
        manifest = root / "labels.json"
        if manifest.exists():
            with manifest.open(encoding="utf8") as f:
                for rec in json.load(f):
                    if rec["split"] == "train":
                        self.register(rec, root / "photos" / (rec["id"] + ".png"))

    def register(self, rec, path):
        key = rec["id"]
        if not key or not all(c.isalnum() or c in "-_" for c in key):
            raise ValueError("Invalid photo ID")
        with Image.open(path) as im:
            self.photos[key] = {
                "id": key,
                "name": rec.get("name", key),
                "rows": rec.get("rows", 1),
                "cols": rec.get("cols", 1),
                "width": im.width,
                "height": im.height,
                "tiles": tiles(rec, im.size),
                "sha256": rec["sha256"],
                "origin": rec.get("origin", "train"),
            }
        self.paths[key] = path

    def add(self, raw, name, layout=None):
        im = decode(raw)
        body = png(im)
        sha = hashlib.sha256(body).hexdigest()
        key = "U" + sha[:16]
        with self.lock, self.db:
            if key in self.photos:
                return key
            rec = {"name": name[:100], "id": key, "sha256": sha, "origin": "local"}
            if layout:
                rec.update(layout)
            path = self.folder / (key + ".png")
            path.write_bytes(body)
            self.db.execute("INSERT INTO photos VALUES (?,?)", (key, json.dumps(rec)))
            self.register(rec, path)
        return key

    def index(self):
        with self.lock:
            saved = {
                k: dict(json.loads(data), rev=rev)
                for k, rev, data in self.db.execute(
                    "SELECT tile,rev,data FROM edits WHERE (tile,rev) IN (SELECT tile,max(rev) FROM edits GROUP BY tile)"
                )
            }
            order = {"example": 0, "train": 1, "local": 2}
            photos = sorted(self.photos.values(), key=lambda p: order[p["origin"]])
            return {"photos": photos, "saved": saved}

    def import_drafts(self, proposals):
        """Never overwrite prior work or pre-approve a suggestion."""
        inserted = 0
        for item in proposals:
            proposal = dict(item, state="draft", rev=0)
            if self.save(proposal) is not None:
                inserted += 1
        return inserted

    def save(self, data):
        key = data["tile"]
        pid, address = key.split("/")
        with self.lock, self.db:
            tile = next(t for t in self.photos[pid]["tiles"] if t["key"] == address)
            note = checked(data, tile["box"])
            rev = self.db.execute("SELECT max(rev) FROM edits WHERE tile=?", (key,)).fetchone()[0] or 0
            if data["rev"] != rev:
                return None
            self.db.execute(
                "INSERT INTO edits(tile,rev,data) VALUES(?,?,?)", (key, rev + 1, json.dumps(note))
            )
            return rev + 1

    def export(self):
        data = self.index()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            items = []
            for photo in data["photos"]:
                pid = photo["id"]
                im = None
                for tile in photo["tiles"]:
                    note = data["saved"].get(pid + "/" + tile["key"])
                    if not note or note["state"] not in ("done", "empty"):
                        continue
                    if im is None:
                        src = self.paths[pid].read_bytes()
                        if hashlib.sha256(src).hexdigest() != photo["sha256"]:
                            raise ValueError("Source image changed")
                        im = Image.open(io.BytesIO(src)).convert("RGB")
                    crop = im.crop(tile["box"])
                    stem = pid + "_" + tile["key"]
                    archive.writestr("images/" + stem + ".png", png(crop))
                    archive.writestr("labels/" + stem + ".txt", yolo_boxes(note["marks"], *crop.size))
                    x0, y0, _, _ = tile["box"]
                    items.append(
                        {
                            "name": stem,
                            "photo": pid,
                            "source": photo["name"],
                            "sha256": photo["sha256"],
                            "crop_xyxy": tile["box"],
                            "status": note["state"],
                            "circles_px": note["marks"],
                            "source_circles_px": [[x + x0, y + y0, r] for x, y, r in note["marks"]],
                        }
                    )
            archive.writestr("circles.json", json.dumps(items, ensure_ascii=False, indent=2))
            archive.writestr("classes.txt", "colony\n")
            archive.writestr(
                "README.txt",
                "YOLO class 0: colony. Only confirmed crops. Empty files are confirmed negatives.\n"
                "Circle triples = center X, center Y, radius in pixels. Crop = [left, top, right, bottom).\n"
                "Keep all crops of a source photo together when splitting data. Circles are not pixel masks.\n",
            )
        return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, mime="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        if mime == "application/zip":
            self.send_header("Content-Disposition", 'attachment; filename="Zlab-colonies.zip"')
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.local():
            return self.reply(403, {})
        path = self.path.split("?")[0].lstrip("/") or "index.html"
        desk = self.server.desk
        if path in ASSETS:
            return self.reply(200, (HERE / path).read_bytes(), ASSETS[path])
        if path == "api/index":
            return self.reply(200, dict(desk.index(), token=self.server.token))
        if path == "api/export":
            try:
                return self.reply(200, desk.export(), "application/zip")
            except (ValueError, OSError):
                return self.reply(409, {"error": "Image missing or changed"})
        if path.startswith("photo/"):
            key = path[6:]
            with desk.lock:
                item = desk.paths.get(key)
            if item and item.is_file():
                return self.reply(200, item.read_bytes(), "image/png")
        return self.reply(404, {})

    def do_POST(self):
        if not self.local() or self.headers.get("X-Desk-Token") != self.server.token:
            return self.reply(403, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                return self.reply(413, {})
            raw = self.rfile.read(size)
            if self.path == "/api/save":
                rev = self.server.desk.save(json.loads(raw))
                return self.reply(200, {"rev": rev}) if rev else self.reply(409, {"conflict": True})
            if self.path == "/api/import":
                name = unquote(self.headers.get("X-File-Name", "Photo"))
                return self.reply(200, {"id": self.server.desk.add(raw, name)})
        except (
            KeyError,
            ValueError,
            TypeError,
            StopIteration,
            OverflowError,
            OSError,
            Image.DecompressionBombError,
        ):
            return self.reply(400, {"error": "Invalid input"})
        return self.reply(404, {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--drafts", type=Path, help="Optional JSON proposals for unedited tiles")
    opt = parser.parse_args()
    desk = Desk(opt.data.resolve())
    server = ThreadingHTTPServer(("127.0.0.1", opt.port), Handler)
    if opt.drafts:
        entries = json.loads(opt.drafts.read_text(encoding="utf-8"))
        print("New drafts:", desk.import_drafts(entries), flush=True)
    server.desk = desk
    server.token = secrets.token_urlsafe(24)
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
