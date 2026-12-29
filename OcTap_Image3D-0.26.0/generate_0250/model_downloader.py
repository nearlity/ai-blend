"""Downloads the model files of one or more parts of Image to 3D straight
from their makers' official pages (Hugging Face / GitHub), checks every file
against the size and SHA-256 in the release manifest, and puts it where the
engines look for it. Nothing comes from our own servers.

Run by the add-on with Blender's own Python (only the standard library):

    model_downloader.py <manifest> <engine folder> <hf cache> <patch dir>
                        [--verify] GROUP [GROUP ...]

Prints PROGRESS <0..1> <text>, then DONE or ERROR <message>. Safe to stop at
any time: a half-downloaded file is kept as <name>.part and continued next
time.
"""

import hashlib
import threading
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

CHUNK = 1 << 20
LOCK = threading.Lock()
WORKERS = 4          # files fetched at the same time


def say(frac, text):
    print("PROGRESS %.4f %s" % (max(0.0, min(1.0, frac)), text), flush=True)


def gb(n):
    return n / float(1 << 30)


def target(comp, f, root, cache):
    """Where one file lives on disk."""
    if comp["dest"] == "hfcache":
        repo = "models--" + comp["repo"].replace("/", "--")
        return os.path.join(cache, repo, "snapshots", comp["revision"],
                            *f["path"].split("/"))
    return os.path.join(root, *comp["dest"].split("/"), *f["path"].split("/"))


def present(comp, f, root, cache):
    """True when the file (or what it was converted into) is on disk."""
    p = target(comp, f, root, cache)
    if f.get("patched") and os.path.isfile(p):
        return True
    if os.path.isfile(p) and os.path.getsize(p) == f["size"]:
        return True
    conv = f.get("convert_to")
    if conv:
        c = target(comp, {"path": conv}, root, cache)
        return os.path.isfile(c) and os.path.isfile(c + ".ok")
    return False


def url_of(comp, f):
    if f.get("url"):
        return f["url"]
    return "https://huggingface.co/%s/resolve/%s/%s" % (
        comp["repo"], comp["revision"], f["path"])


def sha256_of(path, done_cb=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(CHUNK * 8)
            if not b:
                break
            h.update(b)
            if done_cb:
                done_cb(len(b))
    return h.hexdigest()


class Progress:
    """Bytes done, the speed over the last few seconds and the time left."""

    def __init__(self, total, label):
        self.total = max(1, total)
        self.done = 0
        self.label = label
        self.last = 0.0
        self.hist = []          # (time, bytes done) over the last seconds

    def add(self, n, force=False):
        with LOCK:
            self.done += n
        now = time.time()
        if force or now - self.last > 0.5:
            self.last = now
            self.hist.append((now, self.done))
            while len(self.hist) > 2 and now - self.hist[0][0] > 8.0:
                self.hist.pop(0)
            t0, d0 = self.hist[0]
            speed = (self.done - d0) / (now - t0) if now - t0 > 0.5 else 0.0
            left = (self.total - self.done) / speed if speed > 1 else -1
            print("SPEED %.0f %.0f" % (speed, left), flush=True)
            say(self.done / float(self.total), "%s%.1f / %.1f GB" % (
                self.label, gb(self.done), gb(self.total)))


def fetch(url, path, size, prog):
    """Download url to path, continuing a .part file if there is one."""
    part = path + ".part"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    prog.add(have)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "OcTap-Image3D"})
            if have:
                req.add_header("Range", "bytes=%d-" % have)
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    # the server ignored the range: start this file again
                    prog.add(-have)
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                with open(part, mode) as out:
                    while True:
                        b = r.read(CHUNK)
                        if not b:
                            break
                        out.write(b)
                        have += len(b)
                        prog.add(len(b))
            if have == size:
                return part
            raise IOError("got %d of %d bytes" % (have, size))
        except Exception as exc:
            print("[download] retry %s: %s" % (os.path.basename(path), exc),
                  flush=True)
            time.sleep(min(30, 3 * (attempt + 1)))
    raise SystemExit("ERROR Could not download %s - check the internet "
                     "connection and press Download again" %
                     os.path.basename(path))


def file_issue(comp, row, root, cache, patch_dir, progress=None):
    """Check the bytes the engine actually consumes, without changing them."""
    path = target(comp, row, root, cache)
    if row.get("patched"):
        sources = dict((dst, src) for src, dst in comp.get("patches", []))
        src = os.path.join(patch_dir, sources[row["path"]])
        size, expected = os.path.getsize(src), sha256_of(src)
    elif row.get("convert_to"):
        path = target(comp, {"path": row["convert_to"]}, root, cache)
        if not os.path.isfile(path + ".ok"):
            return "转换未完成"
        size, expected = row["converted_size"], row["converted_sha256"]
    else:
        size, expected = row["size"], row.get("sha256")
    if not os.path.isfile(path):
        return "缺失"
    if os.path.getsize(path) != size or (expected and sha256_of(path, progress) != expected):
        return "内容不符"
    return ""


def patch(comp, root, patch_dir):
    for src, dst in comp.get("patches", []):
        s = os.path.join(patch_dir, *src.split("/"))
        d = os.path.join(root, *comp["dest"].split("/"), *dst.split("/"))
        if os.path.isfile(d) and sha256_of(d) == sha256_of(s):
            continue
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copyfile(s, d + ".part")
        os.replace(d + ".part", d)


def cache_ref(comp, cache):
    return os.path.join(cache, "models--" + comp["repo"].replace("/", "--"), "refs", "main")


def ref_matches(path, revision):
    try:
        with open(path, "rb") as stream:
            return stream.read(len(revision) + 3).strip() == revision.encode("ascii") and not stream.read(1)
    except FileNotFoundError:
        return False


def post(comp, root, force_convert=()):
    """Steps that need the engine's own Python (it has PyTorch)."""
    steps = comp.get("post", [])
    if not steps:
        return
    py = os.path.join(root, "env_hy" if "convert_bins" in steps else "env",
                      "Scripts", "python.exe")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "model_post.py")
    folder = os.path.join(root, *comp["dest"].split("/"))
    flag = os.path.join(folder, ".post_pending")
    if not os.path.isfile(py):
        # the engine is not installed yet: its installer finishes this
        open(flag, "w").write(",".join(steps))
        return
    for step in steps:
        say(0.995, "Preparing files")
        args = [py, "-u", script, step, folder]
        if step == "convert_bins":
            args.extend(force_convert)
        r = subprocess.run(args, capture_output=True,
                           text=True, creationflags=0x08000000
                           if os.name == "nt" else 0)
        sys.stdout.write(r.stdout[-2000:])
        if r.returncode != 0:
            raise SystemExit("ERROR Could not prepare %s: %s" % (
                comp.get("repo", "files"), (r.stdout + r.stderr)
                .strip().splitlines()[-1:] or ["unknown"]))
    if os.path.isfile(flag):
        os.remove(flag)


_HELD = []


def hold_lock(root, *, verify=False):
    """One downloader at a time per engine folder: Install Engine fetches
    the models too, and two downloads writing the same file break both."""
    lockfile = os.path.join(root, "models", ".download.lock")
    if verify:
        try:
            fh = open(lockfile, "rb")
        except FileNotFoundError:
            return
    else:
        os.makedirs(os.path.dirname(lockfile), exist_ok=True)
        fh = open(lockfile, "a+")
    told = False
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBRLCK if verify else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _HELD.append(fh)
            return
        except OSError:
            if not told:
                say(0.0, "Waiting for the other download to finish")
                told = True
            time.sleep(2.0)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    verify = "--verify" in sys.argv
    manifest, root, cache, patch_dir = a[:4]
    hold_lock(root, verify=verify)
    groups = a[4:]
    m = json.load(open(manifest, encoding="utf-8"))
    by_id = {g["id"]: g for g in m["groups"]}
    comps = []
    for gid in groups:
        for c in by_id[gid]["comps"]:
            if c not in comps:
                comps.append(c)
    name = " + ".join(by_id[g]["name"] for g in groups)

    if verify:
        rows = [(m["components"][c], row) for c in comps for row in m["components"][c]["files"]]
        prog = Progress(sum(row.get("converted_size", row["size"]) for _, row in rows), "校验文件  ")
        issues = []
        for comp, row in rows:
            issue = file_issue(comp, row, root, cache, patch_dir, prog.add)
            if issue:
                issues.append(issue + "：" + row["path"])
        for c in comps:
            comp = m["components"][c]
            if comp["dest"] == "hfcache" and not ref_matches(cache_ref(comp, cache), comp["revision"]):
                issues.append("缓存版本指向异常：" + c)
            if os.path.isfile(os.path.join(root, comp["dest"], ".post_pending")):
                issues.append("后处理未完成：" + c)
        prog.add(0, True)
        if issues:
            for issue in issues:
                print("[verify] " + issue, flush=True)
            raise SystemExit("ERROR 共 %d 项需要修复。%s" % (len(issues), issues[0]))
        print("DONE 已校验 %d 个文件" % len(rows), flush=True)
        return

    jobs = []
    force_convert = {}
    for c in comps:
        comp = m["components"][c]
        for f in comp["files"]:
            if "--repair" in sys.argv:
                if not file_issue(comp, f, root, cache, patch_dir):
                    continue
                if f.get("patched"):
                    continue  # Reapply the bundled patch below.
                if f.get("convert_to"):
                    sub = f["convert_to"].split("/")[-2]
                    force_convert.setdefault(c, []).append(sub)
                    raw = target(comp, f, root, cache)
                    if os.path.isfile(raw) and sha256_of(raw) == f["sha256"]:
                        continue
                jobs.append((c, comp, f))
            elif not present(comp, f, root, cache):
                jobs.append((c, comp, f))
    downloaded_components = {name for name, _, _ in jobs}
    total = sum(f["size"] for _, _, f in jobs)
    prog = Progress(total, "")
    say(0.0, "0 / %.1f GB" % gb(total))
    # biggest first, several at a time: one connection alone is slow
    jobs.sort(key=lambda j: -j[2]["size"])
    errors = []

    def one(job):
        c, comp, f = job
        path = target(comp, f, root, cache)
        part = fetch(url_of(comp, f), path, f["size"], prog)
        if f.get("sha256") and sha256_of(part) != f["sha256"]:
            os.remove(part)
            raise SystemExit("ERROR %s did not match the official file - "
                             "press Download to try again" %
                             os.path.basename(path))
        os.replace(part, path)

    def worker():
        while not errors:
            with LOCK:
                if not jobs:
                    return
                job = jobs.pop(0)
            try:
                one(job)
            except SystemExit as e:
                errors.append(str(e.code))
            except Exception as e:
                errors.append("ERROR %s" % e)

    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit(errors[0])
    for c in comps:
        comp = m["components"][c]
        if comp["dest"] == "hfcache":
            ref = cache_ref(comp, cache)
            if not ref_matches(ref, comp["revision"]):
                os.makedirs(os.path.dirname(ref), exist_ok=True)
                with open(ref + ".part", "w", encoding="ascii") as stream:
                    stream.write(comp["revision"])
                os.replace(ref + ".part", ref)
        patch(comp, root, patch_dir)
        flag = os.path.join(root, comp["dest"], ".post_pending")
        if "--repair" not in sys.argv or c in downloaded_components or c in force_convert or os.path.isfile(flag):
            post(comp, root, force_convert.get(c, ()))
        if "--repair" in sys.argv:
            if os.path.isfile(flag):
                raise SystemExit("ERROR 需要先安装此功能的运行环境，再修复模型：" + c)
            for row in comp["files"]:
                issue = file_issue(comp, row, root, cache, patch_dir)
                if issue:
                    raise SystemExit("ERROR " + issue + "：" + row["path"])
    say(1.0, "Downloaded")
    print("DONE " + name, flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            msg = str(e.code)
            print(msg if msg.startswith("ERROR") else "ERROR " + msg,
                  flush=True)
            sys.exit(1)
    except Exception as e:
        print("ERROR %s" % e, flush=True)
        sys.exit(1)
