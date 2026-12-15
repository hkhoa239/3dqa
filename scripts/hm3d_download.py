"""
[HM3D] Download an HM3D archive from Matterport with the API token in .env (MATTERPORT_TOKEN_ID / _SECRET), in-process
(HTTP basic auth via requests), so the secret never appears on a command line, in `ps`, or in a log. Same URLs as
habitat_sim.utils.datasets_download (which would pass the token to curl/wget as arguments).

  python scripts/hm3d_download.py --probe                      # 1-byte request: access ok? size?
  python scripts/hm3d_download.py                              # download (resumable) + safe extract
     -> data/habitat_data/versioned_data/hm3d-0.2/hm3d/val/<scene>/...   (+ symlink scene_datasets/hm3d)
"""
import argparse
import os
import re
import sys
import tarfile

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://api.matterport.com/resources/habitat/hm3d-{split}-{fmt}-v0.2.tar"


def token():
    env = {}
    for line in open(os.path.join(ROOT, ".env")):
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?([^'\"\s]*)", line)
        if m:
            env[m.group(1)] = m.group(2)
    tid, sec = env.get("MATTERPORT_TOKEN_ID"), env.get("MATTERPORT_TOKEN_SECRET")
    if not tid or not sec:
        sys.exit("MATTERPORT_TOKEN_ID / MATTERPORT_TOKEN_SECRET missing in .env")
    return tid, sec


def signed_url(s, url):
    """the S3 location the Matterport endpoint redirects to (time-limited; never printed)"""
    r = s.get(url, allow_redirects=False, timeout=60)
    assert r.status_code in (301, 302, 303, 307, 308), r.status_code
    return r.headers["Location"]


def parallel_download(s, url, pkg, conn, piece=8 << 20):
    """byte-range download over `conn` connections into a preallocated file; finished pieces are recorded in
    <pkg>.parts so a restart resumes; stalled pieces time out and are retried; the signed URL is refreshed on 403"""
    import concurrent.futures as cf
    import threading
    import time
    r = s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
    total = int(r.headers["Content-Range"].split("/")[-1])
    parts_file = pkg + ".parts"
    done = set(int(x) for x in open(parts_file).read().split()) if os.path.exists(parts_file) else set()
    if not os.path.exists(pkg) or os.path.getsize(pkg) != total:
        with open(pkg, "ab") as f:
            f.truncate(total)
    n = (total + piece - 1) // piece
    todo = [i for i in range(n) if i not in done]
    print(f"{total / 1e9:.2f} GB, {n} pieces, {len(todo)} to fetch, {conn} connections", flush=True)
    lock = threading.Lock()
    state = {"url": signed_url(s, url), "bytes": 0, "t0": time.time()}
    fd = os.open(pkg, os.O_WRONLY)

    def fetch(i):
        lo, hi = i * piece, min(total, (i + 1) * piece) - 1
        for attempt in range(30):
            try:
                with requests.get(state["url"], headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(30, 60)) as rr:
                    if rr.status_code == 403:
                        with lock:
                            state["url"] = signed_url(s, url)
                        continue
                    rr.raise_for_status()
                    buf = b"".join(rr.iter_content(1 << 16))
                if len(buf) != hi - lo + 1:
                    raise IOError("short read")
                os.pwrite(fd, buf, lo)
                with lock:
                    done.add(i)
                    state["bytes"] += len(buf)
                    with open(parts_file, "a") as pf:
                        pf.write(f"{i}\n")
                return
            except Exception:
                time.sleep(min(30, 2 + attempt * 2))
        raise RuntimeError(f"piece {i} failed")

    with cf.ThreadPoolExecutor(conn) as ex:
        futs = [ex.submit(fetch, i) for i in todo]
        last = time.time()
        for k, f in enumerate(cf.as_completed(futs)):
            f.result()
            if time.time() - last > 60 or k == len(futs) - 1:
                el = time.time() - state["t0"]
                print(f"{len(done)}/{n} pieces | {state['bytes'] / 1e6 / el:.2f} MB/s", flush=True)
                last = time.time()
    os.close(fd)
    assert len(done) == n and os.path.getsize(pkg) == total, "incomplete download"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--fmt", default="habitat")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--conn", type=int, default=32, help="parallel range connections (one S3 connection is slow from here)")
    p.add_argument("--out", default=os.path.join(ROOT, "data/habitat_data"))
    a = p.parse_args()
    url = URL.format(split=a.split, fmt=a.fmt)
    s = requests.Session()
    s.auth = token()                       # requests drops Authorization when a redirect changes host
    if a.probe:
        r = s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60)
        size = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
        print(f"status {r.status_code} | size {int(size) / 1e9:.2f} GB" if size and size.isdigit() else f"status {r.status_code}")
        return
    dl = os.path.join(a.out, "downloads")
    os.makedirs(dl, exist_ok=True)
    pkg = os.path.join(dl, os.path.basename(url))
    parallel_download(s, url, pkg, a.conn)
    ver = os.path.join(a.out, "versioned_data/hm3d-0.2/hm3d", a.split)
    os.makedirs(ver, exist_ok=True)
    with tarfile.open(pkg) as t:
        t.extractall(ver, filter="data")   # refuses absolute paths, '..', links outside, device files
    link = os.path.join(a.out, "scene_datasets/hm3d")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(a.out, "versioned_data/hm3d-0.2/hm3d")), link)
    scenes = sorted(d for d in os.listdir(ver) if os.path.isdir(os.path.join(ver, d)))
    print(f"extracted {len(scenes)} scene folders to {ver}")


if __name__ == "__main__":
    main()
