"""DEM 1차 검수 보조 — 실전용

실행:  실행.bat 더블클릭 (또는 python app.py)
  1) 입력 화면: 원시 점군(LAS/LAZ)을 고르고 [검수 시작]
  2) 처리 화면: 우리 DEM 생성 → 오류 추론 (진행 막대)
  3) 검수 보조 화면: 음영기복도 위에 오류 의심 구역, 구역 목록, 내려받기

실전 입력은 원시 점군뿐이다 (검증 DEM·채점 없음). 여러 파일을 고르면 파일마다 따로 검수한다.
파일은 복사하지 않고 PC 경로 그대로 읽는다. 이 PC 안에서만 열린다(127.0.0.1).
"""
import os, sys, json, time, glob, threading, argparse, re, io, zipfile, traceback, mimetypes, webbrowser, shutil
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dem_review.core import run_job, laz_bounds_and_crs, threshold_outputs

JOBS = os.path.join(HERE, "jobs")
MODEL = os.path.join(HERE, "model")
os.makedirs(JOBS, exist_ok=True)

STATE = {}                       # job id -> dict(state, log, stage, progress, t0)
RUN_LOCK = threading.Lock()
PICK_LOCK = threading.Lock()
THR_LOCK = threading.Lock()
MODEL_CACHE = {}
EXTS = (".las", ".laz")


def job_dir(jid):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", jid or ""):
        raise ValueError("잘못된 작업 이름")
    return os.path.join(JOBS, jid)


# ---------------------------------------------------------------- 파일 고르기 (윈도우 기본 창)
def pick(kind):
    """이 PC의 파일 선택 창을 띄워 경로를 돌려준다 (서버와 브라우저가 같은 PC)."""
    import tkinter as tk
    from tkinter import filedialog
    with PICK_LOCK:
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True); root.update()
        try:
            if kind == "folder":
                d = filedialog.askdirectory(parent=root, title="점군 폴더 선택")
                return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(EXTS)) if d else []
            fs = filedialog.askopenfilenames(parent=root, title="원시 점군 선택 (여러 개 가능)",
                                             filetypes=[("LAS/LAZ 점군", "*.las *.laz"), ("모든 파일", "*.*")])
            return [os.path.normpath(f) for f in fs]
        finally:
            root.destroy()


def inspect(paths):
    """고른 파일의 범위·점 개수·좌표계를 머리글만 읽어 미리 보여 준다."""
    out, total = [], None
    for p in paths:
        if not os.path.isfile(p) or not p.lower().endswith(EXTS):
            out.append(dict(path=p, name=os.path.basename(p), error="LAS/LAZ 파일이 아니거나 없음")); continue
        try:
            (x0, y0, x1, y1), crs, has_time, n = laz_bounds_and_crs([p])
            km2 = (x1 - x0) * (y1 - y0) / 1e6
            out.append(dict(path=p, name=os.path.basename(p), mb=round(os.path.getsize(p) / 1e6), points=n,
                            km2=round(km2, 3), density=round(n / max(km2 * 1e6, 1), 1), crs=crs or "", gps_time=has_time,
                            bounds=[x0, y0, x1, y1]))
            b = out[-1]["bounds"]
            total = b[:] if total is None else [min(total[0], b[0]), min(total[1], b[1]), max(total[2], b[2]), max(total[3], b[3])]
        except Exception as ex:
            out.append(dict(path=p, name=os.path.basename(p), error=f"읽기 실패: {ex}"))
    area = round((total[2] - total[0]) * (total[3] - total[1]) / 1e6, 3) if total else 0
    return dict(files=out, extent_km2=area)


# ---------------------------------------------------------------- 작업
def stage_of(msg, st):
    """로그 한 줄로 화면용 단계·진행률을 갱신 (DEM 0~65%, 추론 65~92%, 정리 92~100%)."""
    m = re.search(r"\[DEM (\d+)/(\d+)\]", msg)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        st.update(stage=f"DEM 생성 중 — 지면 분류·보간 (블록 {k}/{n})", progress=65 * (k - 1) / n, blk=(k, n))
        return
    if "blk" in st and st.get("progress", 0) < 65:      # 블록 안의 세부 단계
        k, n = st["blk"]
        for key, frac in (("점밀도", 0.15), ("점 ", 0.45), ("대표점", 0.6), ("PTD", 0.95)):
            if msg.split("]", 1)[-1].strip().startswith(key):
                st["progress"] = 65 * (k - 1 + frac) / n
    if "우리 DEM 완성" in msg:
        st.update(stage="오류 판단 모델 준비 중", progress=65)
    m = re.search(r"추론 (\d+)/(\d+) 조각", msg)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        st.update(stage=f"오류 의심 구역 찾는 중 (조각 {a}/{b})", progress=65 + 27 * a / b)
    elif re.search(r"\] 추론 [\d.]+초", msg):
        st.update(stage="검수 구역 정리·저장 중", progress=92)
    elif "검수 구역" in msg:
        st["progress"] = min(st.get("progress", 92) + 3, 99)


def worker(jobs):
    """파일마다 따로 검수한다 (한 번에 하나씩 차례로). jobs: [(job id, 점군 경로, 이름), ...]"""
    with RUN_LOCK:
        for jid, path, title in jobs:
            d = job_dir(jid); st = STATE[jid]

            def log(msg, st=st, title=title):
                st["log"].append(msg); stage_of(msg, st)
                print(f"[{title}] {msg}", flush=True)

            st.update(state="running", stage="점군 읽는 중", progress=1, t0=time.time())
            try:
                run_job([path], os.path.join(d, "result"), MODEL, dem=None, opts=dict(title=title), log=log, model_cache=MODEL_CACHE)
                st.update(state="done", stage="완료", progress=100)
            except Exception as ex:
                log(f"오류: {ex}"); log(traceback.format_exc())
                st.update(state="error", stage=f"오류: {ex}")


def list_jobs():
    out = []
    for d in sorted(glob.glob(os.path.join(JOBS, "*")), reverse=True):
        r = os.path.join(d, "result", "result.json")
        if not os.path.exists(r):
            continue
        try:
            j = json.load(open(r, encoding="utf-8"))
            out.append(dict(id=os.path.basename(d), title=j["name"], created=j["created"], km2=j["stats"]["valid_km2"],
                            files=j["inputs"]["points"], flagged=j["stats"]["flagged_pct"]))
        except Exception:
            pass
    return out[:30]


class H(BaseHTTPRequestHandler):
    server_version = "DEMInspector/1.0"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(b)

    def _file(self, path, download=False):
        if not os.path.isfile(path):
            return self._json({"error": "없는 파일"}, 404)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
        self.send_header("Content-Length", str(os.path.getsize(path))); self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{os.path.basename(path)}")
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._file(os.path.join(HERE, "web", "input.html"))
            if u.path == "/review":
                return self._file(os.path.join(HERE, "web", "review.html"))
            if u.path == "/api/jobs":
                return self._json(dict(jobs=list_jobs(), model_ok=os.path.isfile(os.path.join(MODEL, "model_card.json"))))
            if u.path == "/api/pick":
                try:
                    return self._json(inspect(pick(q.get("kind", ["files"])[0])))
                except ImportError:
                    return self._json({"error": "이 파이썬에는 파일 선택 창(tkinter)이 없습니다. 아래 칸에 경로를 붙여 넣어 주세요."}, 400)
            if u.path == "/api/threshold":
                jid = q["job"][0]; t = round(float(q["t"][0]), 2)
                if not 0.05 <= t <= 0.95:
                    return self._json({"error": "임계값은 0.05~0.95 사이입니다."}, 400)
                with THR_LOCK:
                    return self._json(threshold_outputs(os.path.join(job_dir(jid), "result"), t))
            if u.path == "/api/status":
                jid = q["job"][0]; st = STATE.get(jid, {})
                done = os.path.exists(os.path.join(job_dir(jid), "result", "result.json"))
                state = st.get("state") or ("done" if done else "unknown")
                el = time.time() - st["t0"] if st.get("t0") else 0
                return self._json(dict(state=state, stage=st.get("stage", ""), progress=round(st.get("progress", 0), 1),
                                       elapsed=round(el), last=(st.get("log") or [""])[-1]))
            if u.path == "/api/zip":
                d = os.path.join(job_dir(q["job"][0]), "result")
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for p in sorted(glob.glob(os.path.join(d, "*"))):
                        if os.path.isfile(p):
                            z.write(p, os.path.basename(p))
                b = buf.getvalue()
                self.send_response(200); self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{q['job'][0]}_result.zip")
                self.end_headers(); self.wfile.write(b); return
            m = re.fullmatch(r"/jobs/([A-Za-z0-9_\-]+)/(.+)", u.path)
            if m:
                base = os.path.realpath(os.path.join(job_dir(m.group(1)), "result"))
                p = os.path.realpath(os.path.join(base, unquote(m.group(2))))
                if not p.startswith(base + os.sep):
                    return self._json({"error": "잘못된 경로"}, 400)
                return self._file(p, download="dl" in q)
            return self._json({"error": "없는 주소"}, 404)
        except Exception as ex:
            return self._json({"error": str(ex)}, 400)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if u.path == "/api/inspect":      # 붙여 넣은 경로 확인 (폴더면 안의 LAS/LAZ 전부)
                paths = []
                for line in (body.get("text") or "").splitlines():
                    p = line.strip().strip('"')
                    if not p:
                        continue
                    paths += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(EXTS)) if os.path.isdir(p) else [p]
                return self._json(inspect(paths))
            if u.path == "/api/run":
                paths = [p for p in body.get("paths", []) if os.path.isfile(p)]
                if not paths:
                    return self._json({"error": "점군 파일이 없습니다."}, 400)
                if RUN_LOCK.locked():
                    return self._json({"error": "다른 검수가 처리 중입니다. 끝난 뒤 다시 시작하세요."}, 409)
                name = (body.get("name") or "").strip()[:40]
                stamp = time.strftime("%y%m%d_%H%M%S")
                jobs = []
                for k, p in enumerate(paths):         # 파일마다 따로 한 작업
                    stem = os.path.splitext(os.path.basename(p))[0]
                    title = (f"{name} · {stem}" if len(paths) > 1 else name) if name else stem
                    safe = re.sub(r"[^A-Za-z0-9\-]+", "_", stem)[:30].strip("_")
                    jid = f"{stamp}_{k + 1:02d}" + (f"_{safe}" if safe else "")
                    os.makedirs(job_dir(jid), exist_ok=True)
                    json.dump(dict(title=title, paths=[p]), open(os.path.join(job_dir(jid), "input.json"), "w", encoding="utf-8"),
                              ensure_ascii=False, indent=1)
                    STATE[jid] = dict(state="queued", log=[], stage="대기 중", progress=0)
                    jobs.append((jid, p, title))
                threading.Thread(target=worker, args=(jobs,), daemon=True).start()
                return self._json(dict(ids=[j[0] for j in jobs], titles=[j[2] for j in jobs]))
            return self._json({"error": "없는 주소"}, 404)
        except Exception as ex:
            return self._json({"error": str(ex)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}"
    print(f"DEM 1차 검수 보조 (실전용): {url}\n이 창을 닫으면 프로그램이 꺼집니다.")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
