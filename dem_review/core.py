"""DEM 1차 검수 보조 — 핵심 처리

원시 점군(LAS/LAZ, 분류 안 됨) → 솎기 → 이상치 제거 → TerraScan식 PTD 지면 분류 → TIN 1 m DEM(= 우리 DEM)
→ U-Net++ 3채널(고도·경사·곡률)로 오류 확률 → 임계값별 검수 의심 구역(래스터 + 폴리곤)

검증 DEM을 같이 주면 (채점 모드)
→ |우리 DEM − 검증 DEM| 에 final2 규칙으로 정답 마스크(mask_min2) → 칸 P/R/F1 + 덩어리(50% 이상 칠함) 채점

run_job() 하나가 두 모드를 모두 처리한다. run_pipeline.py(명령줄)와 app.py(웹 화면)가 이 함수를 부른다.
"""
import os, json, time, math, gc
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .tinlib import TIN

S8 = np.ones((3, 3), bool)

DEFAULTS = dict(
    thin=15.0,            # 목표 점밀도(점/m²). 학습 데이터와 같게. 0이면 솎지 않음
    margin=60.0,          # 블록 바깥에서 더 읽어 올 점 폭(m)
    block=1000,           # 넓은 입력은 이 크기(m) 블록으로 나눠 DEM을 만든 뒤 이어 붙임
    ptd_building=20.0, ptd_dist=2.0, ptd_angle=30.0,   # 산지용 PTD 설정(학습과 같음)
    thresholds=[0.85, 0.80],                           # 운영점: 0.85 검증 F1 최대, 0.80 미탐 쪽
    edge=60,              # 점군 바깥 끝에서 이 폭(m)은 PTD가 거칠다 → 채점 제외, 폴리곤에 표시
    blob_cover=0.5,       # 덩어리 "찾음": 정답 덩어리 칸의 50% 이상을 칠함
    crs="",               # 비우면 LAZ 머리글(GeoKey)에서 읽음
    title="",             # 결과 이름 (비우면 출력 폴더 이름)
    web_max_px=6000,      # 화면용 그림의 긴 변 최대 픽셀(넘으면 줄여서 저장)
)


class Logger:
    def __init__(self, fn=print):
        self.fn, self.t0 = fn, time.time()

    def __call__(self, msg):
        self.fn(f"[{time.time() - self.t0:6.0f}s] {msg}")


# ====================================================================== 입력
def laz_bounds_and_crs(paths):
    import laspy
    x0 = y0 = math.inf; x1 = y1 = -math.inf; crs = None; has_time = True; n = 0
    for p in paths:
        with laspy.open(p) as f:
            h = f.header
            x0, y0 = min(x0, h.mins[0]), min(y0, h.mins[1]); x1, y1 = max(x1, h.maxs[0]), max(y1, h.maxs[1])
            n += h.point_count
            has_time &= "gps_time" in h.point_format.dimension_names
            if crs is None:
                crs = _crs_from_header(h)
    return (x0, y0, x1, y1), crs, has_time, n


def _crs_from_header(h):
    """pyproj 없이 LAS 머리글에서 좌표계를 읽는다 (WKT VLR 또는 GeoKey 3072/2048)."""
    for v in h.vlrs:
        name = type(v).__name__
        if name == "WktCoordinateSystemVlr" and getattr(v, "string", ""):
            return v.string.strip("\x00")
        if name == "GeoKeyDirectoryVlr":
            for k in getattr(v, "geo_keys", []):
                if k.id in (3072, 2048) and 1024 < k.value_offset < 32767:
                    return f"EPSG:{k.value_offset}"
    return None


def read_dem(path):
    import rasterio
    with rasterio.open(path) as src:
        z = src.read(1).astype(np.float64)
        prof, nod, tr = src.profile, src.nodata, src.transform
    bad = ~np.isfinite(z)
    if nod is not None:
        bad |= z == nod
    assert abs(tr.a - 1.0) < 1e-6 and abs(tr.e + 1.0) < 1e-6 and tr.b == 0 and tr.d == 0, \
        f"검증 DEM은 1 m 북쪽 위 격자여야 합니다 (지금 transform: {tr})"
    return z, bad, prof, tr


def read_points(paths, bounds_by_file, x0, ytop, W, H, margin, thin, log):
    """블록(x0, ytop, W, H) + margin 안의 점을 읽고, 필요하면 펄스(GPS 시각) 일정 간격으로 솎는다.
    반환 좌표는 여유 포함 북서 모서리 기준 (x 오른쪽, y 아래쪽 증가)."""
    import laspy
    EX0, EYT = x0 - margin, ytop + margin
    use = [p for p in paths if _overlap(bounds_by_file[p], (x0 - margin, ytop - H - margin, x0 + W + margin, ytop + margin))]

    def inside(px, py, m):
        return (px >= x0 - m) & (px < x0 + W + m) & (py > ytop - H - m) & (py <= ytop + m)

    n_core, times, has_time = 0, [], True
    for p in use:
        with laspy.open(p) as f:
            has_time &= "gps_time" in f.header.point_format.dimension_names
            for ch in f.chunk_iterator(5_000_000):
                px, py = np.asarray(ch.x), np.asarray(ch.y)
                n_core += int(inside(px, py, 0).sum())
                if has_time and thin > 0:
                    m = inside(px, py, margin)
                    if m.any():
                        times.append(np.unique(np.asarray(ch.gps_time)[m]))
    density = n_core / (W * H)
    p = min(1.0, thin / density) if thin > 0 and density > 0 else 1.0
    keep_times = None
    if p < 1 and has_time:
        u = np.unique(np.concatenate(times)); i = np.arange(len(u))
        keep_times = u[np.floor((i + 1) * p) > np.floor(i * p)]   # 시간순 펄스를 비율 p로 일정하게 남김
        del u, i
    del times
    mode = "솎지 않음" if p >= 1 else ("펄스 일정 간격" if keep_times is not None else "점 무작위(GPS 시각 없음)")
    log(f"  점밀도 {density:.1f}점/m² → 목표 {thin:g}점/m², 남길 비율 {p * 100:.0f}% ({mode})")

    rng = np.random.default_rng(0)
    xs, ys, zs = [], [], []
    for path in use:
        with laspy.open(path) as f:
            for ch in f.chunk_iterator(5_000_000):
                px, py = np.asarray(ch.x), np.asarray(ch.y)
                m = inside(px, py, margin)
                if p < 1:
                    m &= np.isin(np.asarray(ch.gps_time), keep_times) if keep_times is not None else (rng.random(len(m)) < p)
                if not m.any():
                    continue
                xs.append((px[m] - EX0).astype(np.float32))
                ys.append((EYT - py[m]).astype(np.float32))
                zs.append(np.asarray(ch.z)[m].astype(np.float32))
    if not xs:
        return None
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    log(f"  점 {len(x):,}개 사용 (여유 {margin:g} m 포함)")
    return x, y, z, dict(density_raw=round(density, 2), thin_ratio=round(p, 4), thin_mode=mode)


def _overlap(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


# ====================================================================== 필터링 + DEM (학습 데이터 생성과 같은 방식)
def lowest_per_cell(k, z, sel):
    idx = np.nonzero(sel)[0]
    o = idx[np.lexsort((z[idx], k[idx]))]
    kk = k[o]
    return o[np.r_[True, kk[1:] != kk[:-1]]]


def remove_noise(x, y, z, EW, EH, log):
    """0.5 m 칸 최저점을 대표점으로, 주변(5 m)보다 0.5 m 넘게 낮은 점과 외톨이 점을 뺀다."""
    R5 = 0.5
    nx5, ny5 = int(EW / R5), int(EH / R5)
    k5 = np.clip((y / R5).astype(np.int64), 0, ny5 - 1) * nx5 + np.clip((x / R5).astype(np.int64), 0, nx5 - 1)
    rep = lowest_per_cell(k5, z, np.ones(len(x), bool))
    L = np.full(nx5 * ny5, np.inf, np.float32); L[k5[rep]] = z[rep]; L = L.reshape(ny5, nx5)
    rad = int(5 / R5)
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]; disk = (xx ** 2 + yy ** 2) <= rad ** 2
    ring = disk.copy(); ring[rad, rad] = False
    occ = np.isfinite(L)
    low = occ & (L < ndi.minimum_filter(L, footprint=ring, mode="constant", cval=np.inf) - 0.5)
    isolated = occ & (ndi.convolve(occ.astype(np.int32), disk.astype(np.int32), mode="constant") - 1 < 3)
    noise_cell = (low | isolated).ravel()
    ok = rep[~noise_cell[k5[rep]]]
    log(f"  대표점 {len(rep):,}개, 이상치 낮은 점 {int(low.sum())} / 외톨이 {int(isolated.sum())} 제거")
    return ok


def ptd(x, y, z, cand, building, dist, angle, log, stop=0.005, max_iter=40):
    """TerraScan식 PTD: 씨앗(building m 칸 최저점)으로 TIN을 만들고, 높이차·각도 조건을 만족하는 점을 반복 추가."""
    cx, cy, cz = x[cand].astype(np.float64), y[cand].astype(np.float64), z[cand].astype(np.float64)
    gb = (np.floor(cy / building) * 1e4 + np.floor(cx / building)).astype(np.int64)
    o = np.lexsort((cz, gb)); first = np.r_[True, gb[o][1:] != gb[o][:-1]]
    isg = np.zeros(len(cand), bool); isg[o[first]] = True
    tan_a = np.tan(np.radians(angle))
    for it in range(max_iter):
        gi = np.nonzero(isg)[0]
        tin = TIN(cx[gi], cy[gi], cz[gi])
        ci = np.nonzero(~isg)[0]
        zt, hd = tin.query(cx[ci], cy[ci])
        del tin
        out = np.isnan(zt)
        if out.any():
            dn, jn = cKDTree(np.c_[cx[gi], cy[gi]]).query(np.c_[cx[ci[out]], cy[ci[out]]])
            zt[out] = cz[gi[jn]]; hd[out] = dn
        d = cz[ci] - zt
        acc = (np.abs(d) <= dist) & (np.abs(d) <= np.maximum(hd, 1e-3) * tan_a)
        n_new = int(acc.sum())
        isg[ci[acc]] = True
        if n_new < stop * len(gi):
            break
    log(f"  PTD {it + 1}회 반복, 지면점 {int(isg.sum()):,} / 대표점 {len(cand):,}")
    return cand[isg]


def remove_small(m, k):
    lab, n = ndi.label(m, structure=S8)
    if n == 0:
        return m.copy()
    sz = ndi.sum(m, lab, np.arange(1, n + 1))
    return np.r_[False, sz >= k][lab]


def build_block_dem(paths, bounds_by_file, x0, ytop, W, H, o, log):
    """블록 하나의 우리 DEM과 '점이 빈 곳'을 만든다."""
    M = o["margin"]
    r = read_points(paths, bounds_by_file, x0, ytop, W, H, M, o["thin"], log)
    if r is None:
        log("  점이 없음 → 전부 NoData")
        return np.full((H, W), np.nan), np.ones((H, W), bool), {}, 0, np.zeros((H, W), np.int32)
    x, y, z, info = r
    EW, EH = W + 2 * M, H + 2 * M
    ok = remove_noise(x, y, z, EW, EH, log)
    gnd = ptd(x, y, z, ok, o["ptd_building"], o["ptd_dist"], o["ptd_angle"], log)
    gx, gy = np.meshgrid(M + 0.5 + np.arange(W), M + 0.5 + np.arange(H))
    dem, _ = TIN(x[gnd], y[gnd], z[gnd]).query(gx.ravel(), gy.ravel())
    dem = dem.reshape(H, W)
    core = (x >= M) & (x < M + W) & (y >= M) & (y < M + H)
    ck = np.clip((y[core] - M).astype(np.int64), 0, H - 1) * W + np.clip((x[core] - M).astype(np.int64), 0, W - 1)
    empty = np.bincount(ck, minlength=W * H).reshape(H, W) == 0
    n_g = len(gnd)
    gin = gnd[(x[gnd] >= M) & (x[gnd] < M + W) & (y[gnd] >= M) & (y[gnd] < M + H)]
    gk = np.clip((y[gin] - M).astype(np.int64), 0, H - 1) * W + np.clip((x[gin] - M).astype(np.int64), 0, W - 1)
    gcount = np.bincount(gk, minlength=W * H).reshape(H, W).astype(np.int32)   # 칸마다 PTD 지면점 수 (유형 추정용)
    del x, y, z, gx, gy, ck; gc.collect()
    return dem, empty, info, n_g, gcount


# ====================================================================== 정답 마스크 (채점 모드, make_final_masks.py와 같음)
def slope_deg(z):
    gy, gx = np.gradient(z)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def build_masks(ref, ours, nd, core_m=0.75, ring_m=0.5, slope_thr=15.0, slope_clump=4):
    v = ~nd
    d = np.where(v, ours - ref, 0.0)
    ad = np.abs(d)
    core = (ad > core_m) & v
    base = core | (ndi.binary_dilation(core, structure=S8) & (ad > ring_m) & v)
    fo = np.where(nd, np.median(ref[v]), ref); fe = np.where(nd, np.median(ours[v]), ours)
    ds = np.abs(slope_deg(fe) - slope_deg(fo))
    ds[ndi.binary_dilation(nd, structure=S8)] = 0
    s = (ds > slope_thr) & v & ~base
    final = base | (s & ndi.binary_dilation(base, structure=S8)) | remove_small(s, slope_clump)
    return remove_small(final, 2)          # mask_min2: 1칸짜리 외톨이 제외


# ====================================================================== 모델
def _conv_block(nn, cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def build_model(model_dir, device):
    """model 폴더의 가중치(.pt)와 model_card.json을 읽는다. U-Net++ / U-Net 둘 다 알아서 판별."""
    import torch, torch.nn as nn, torch.nn.functional as F
    card = json.load(open(os.path.join(model_dir, "model_card.json"), encoding="utf-8"))
    pts = sorted(f for f in os.listdir(model_dir) if f.endswith(".pt"))
    assert pts, f"{model_dir}에 .pt 가중치가 없습니다"
    wpath = os.path.join(model_dir, "unetpp_best.pt" if "unetpp_best.pt" in pts else pts[0])
    state = torch.load(wpath, map_location=device)
    cin, base = len(card["input_channels"]), card["config"]["base"]

    class UNetPlusPlus(nn.Module):   # 학습 노트북(unetpp_shizuoka_final2_3ch)과 같은 구조
        def __init__(self):
            super().__init__()
            widths = [base * 2 ** lv for lv in range(5)]
            self.encoder = nn.ModuleList(_conv_block(nn, cin if lv == 0 else widths[lv - 1], w) for lv, w in enumerate(widths))
            self.upsample, self.fuse = nn.ModuleDict(), nn.ModuleDict()
            for col in range(1, 5):
                for lv in range(5 - col):
                    k = f"{lv}_{col}"
                    self.upsample[k] = nn.ConvTranspose2d(widths[lv + 1], widths[lv], 2, 2)
                    self.fuse[k] = _conv_block(nn, (col + 1) * widths[lv], widths[lv])
            self.head = nn.Conv2d(base, 1, 1)

        def forward(self, x):
            nodes = []
            for lv, blk in enumerate(self.encoder):
                if lv:
                    x = F.max_pool2d(x, 2)
                x = blk(x); nodes.append([x])
            for col in range(1, 5):
                for lv in range(5 - col):
                    k = f"{lv}_{col}"
                    up = self.upsample[k](nodes[lv + 1][col - 1])
                    nodes[lv].append(self.fuse[k](torch.cat([*nodes[lv], up], 1)))
            return self.head(nodes[0][-1])

    class UNet(nn.Module):           # 이전 U-Net 가중치도 쓸 수 있게
        def __init__(self):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            self.enc1, self.enc2 = _conv_block(nn, cin, c[0]), _conv_block(nn, c[0], c[1])
            self.enc3, self.enc4 = _conv_block(nn, c[1], c[2]), _conv_block(nn, c[2], c[3])
            self.mid = _conv_block(nn, c[3], c[3] * 2)
            self.up4, self.dec4 = nn.ConvTranspose2d(c[3] * 2, c[3], 2, 2), _conv_block(nn, c[3] * 2, c[3])
            self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), _conv_block(nn, c[2] * 2, c[2])
            self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), _conv_block(nn, c[1] * 2, c[1])
            self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), _conv_block(nn, c[0] * 2, c[0])
            self.head = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            e1 = self.enc1(x); e2 = self.enc2(F.max_pool2d(e1, 2))
            e3 = self.enc3(F.max_pool2d(e2, 2)); e4 = self.enc4(F.max_pool2d(e3, 2))
            m = self.mid(F.max_pool2d(e4, 2))
            d4 = self.dec4(torch.cat([self.up4(m), e4], 1)); d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], 1)); d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
            return self.head(d1)

    is_pp = "encoder.0.0.weight" in state
    model = (UNetPlusPlus() if is_pp else UNet()).to(device)
    w_cin = state["encoder.0.0.weight" if is_pp else "enc1.0.weight"].shape[1]
    assert w_cin == cin, f"가중치는 {w_cin}채널용인데 model_card는 {cin}채널입니다"
    model.load_state_dict(state); model.eval()
    card["_arch"] = "U-Net++" if is_pp else "U-Net"
    card["_weights"] = os.path.basename(wpath)
    return model, card


def fill_nodata(z):
    bad = ~np.isfinite(z)
    if not bad.any():
        return z
    return z[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))]


def make_channels(dem, zero_derivs):
    """0 고도, 1 경사, 2 곡률, 3 음영기복, 4 NoData 표시 (학습 노트북과 같음)"""
    nodata = ~np.isfinite(dem)
    z = fill_nodata(dem.astype(np.float64))
    gy, gx = np.gradient(z, 1.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    curv = ndi.laplace(z)
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    sl = np.radians(slope)
    shade = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - aspect)
    slope, curv = slope / 45.0, np.clip(curv, -2, 2) / 2.0
    if zero_derivs:
        slope[nodata] = 0; curv[nodata] = 0; shade[nodata] = 0
    return np.stack([z, slope, curv, shade, nodata.astype(np.float64)]).astype(np.float32)


def hillshade(dem):
    return make_channels(dem, True)[3]


def predict(model, card, dem, device, log):
    import torch
    cfg = card["config"]
    P, S = cfg["patch"], cfg["stride"]
    H0, W0 = dem.shape
    d = dem
    if H0 < P or W0 < P:
        d = np.full((max(H0, P), max(W0, P)), np.nan); d[:H0, :W0] = dem
    x = make_channels(d, cfg.get("zero_derivs_in_nodata", True))[card["input_channels"]]
    _, H, W = x.shape

    def normalize(p):
        p = p.copy()
        if cfg["channels"][0] == 0:
            p[0] = (p[0] - p[0].mean()) / (p[0].std() + 0.1)
        return p

    rows = sorted(set(list(range(0, H - P + 1, S)) + [H - P]))
    cols = sorted(set(list(range(0, W - P + 1, S)) + [W - P]))
    prob = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    wins = [(r, c) for r in rows for c in cols]
    marks = {int(len(wins) * q / 5) for q in range(1, 6)}
    with torch.no_grad():
        for i in range(0, len(wins), 16):
            chunk = wins[i:i + 16]
            xb = torch.from_numpy(np.stack([normalize(x[:, r:r + P, c:c + P]) for r, c in chunk])).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                pb = torch.sigmoid(model(xb)).float().cpu().numpy()[:, 0]
            for (r, c), p in zip(chunk, pb):
                prob[r:r + P, c:c + P] += p; cnt[r:r + P, c:c + P] += 1
            if any(i < m <= i + 16 for m in marks):
                log(f"  추론 {min(i + 16, len(wins))}/{len(wins)} 조각")
    return (prob / np.maximum(cnt, 1))[:H0, :W0]


# ====================================================================== 채점 + 검수 구역
def score(pred, gt, blob_cover):
    """gt: 0 정상, 1 오류, 255 제외. 칸 P/R/F1 + 덩어리(정답 덩어리 칸의 blob_cover 이상을 칠해야 찾음)"""
    v = gt != 255
    p, t = pred & v, gt == 1
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t & v).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lab, n = ndi.label(t, structure=S8)
    if n:
        size = ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        hit = ndi.sum(p, lab, np.arange(1, n + 1))
        found = int((hit >= blob_cover * size).sum()); touched = int((hit > 0).sum())
    else:
        found = touched = 0
    plab, pn = ndi.label(p, structure=S8)
    pred_ok = len(np.setdiff1d(np.unique(plab[t]), [0]))
    return dict(tp=tp, fp=fp, fn=fn, precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                iou=round(tp / (tp + fp + fn), 4) if tp + fp + fn else 0.0,
                gt_objects=int(n), gt_found=found, gt_touched=touched, pred_objects=int(pn), pred_false=int(pn - pred_ok),
                error_area_pct=round(float(t[v].mean()) * 100, 2) if v.any() else 0.0,
                flagged_area_pct=round(float(p[v].mean()) * 100, 2) if v.any() else 0.0)


# 유형 추정 규칙 (검증 DEM 없이): 구역 안에 PTD 지면점이 거의 없고(빈 칸 비율 > 0.8),
# 주변보다 지면점 밀도가 크게 낮으면(주변 대비 < 0.3) 지면점이 빠져 TIN이 덮은 곳 → 깎임.
# 지면점이 충분하면(빈 칸 < 0.6 또는 주변 대비 > 0.5) 지면이 아닌 점이 지면으로 들어간 곳 → 돌출. 나머지는 불확실.
# 기준값은 SZ_NC9654_01(학습에 안 쓴 지역)에서 정함.
EST = dict(cut_ratio=0.3, cut_empty=0.8, raised_empty=0.6, raised_ratio=0.5)


def estimate_types(flag, lab, n, gcount):
    idx = np.arange(1, n + 1)
    g = gcount.astype(np.float64)
    empty = ndi.mean(g == 0, lab, idx)
    gin = ndi.mean(g, lab, idx)
    ring = ndi.binary_dilation(flag, S8, iterations=3) & ~flag
    _, ind = ndi.distance_transform_edt(~flag, return_indices=True)
    rl = np.where(ring, lab[ind[0], ind[1]], 0)
    gring = ndi.mean(g, rl, idx)
    ratio = gin / np.maximum(np.nan_to_num(gring, nan=0.0), 0.05)
    cut = (ratio < EST["cut_ratio"]) & (empty > EST["cut_empty"])
    rai = (empty < EST["raised_empty"]) | (ratio > EST["raised_ratio"])
    est = np.where(cut, "깎임", np.where(rai, "돌출", "불확실"))
    return est, empty, ratio


def review_areas(flag, prob, edge_band, transform, diff=None, gt=None, gcount=None):
    """칠한 칸을 8방향으로 이어 검수 구역(덩어리)으로 만든다. 폴리곤 + 속성."""
    from rasterio import features
    lab, n = ndi.label(flag, structure=S8)
    if n == 0:
        return [], []
    idx = np.arange(1, n + 1)
    area = ndi.sum(flag, lab, idx).astype(int)
    pmax = ndi.maximum(prob, lab, idx); pmean = ndi.mean(prob, lab, idx)
    on_edge = ndi.maximum(edge_band, lab, idx).astype(bool)
    est = estimate_types(flag, lab, n, gcount)[0] if gcount is not None else None
    if diff is not None:   # 채점 모드: 구역 안 정답 오류 칸의 평균 높이차(우리 DEM − 검증 DEM) 부호로 유형을 정함
        t1 = gt == 1
        n_err = ndi.sum(t1, lab, idx)
        s_err = ndi.sum(np.where(t1, diff, 0.0), lab, idx)
        mdiff = np.where(n_err > 0, s_err / np.maximum(n_err, 1), 0.0)
    slices = ndi.find_objects(lab)
    a, b, c, d, e, f = transform.a, transform.b, transform.c, transform.d, transform.e, transform.f
    polys = {}
    for geom, val in features.shapes(lab.astype(np.int32), mask=flag, connectivity=8, transform=transform):
        polys.setdefault(int(val), []).append(geom["coordinates"])
    rows = []
    for i in range(n):
        sl = slices[i]
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        cy, cx = (r0 + r1) / 2, (c0 + c1) / 2
        rows.append(dict(id=i + 1, area_m2=int(area[i]), max_prob=round(float(pmax[i]), 3), mean_prob=round(float(pmean[i]), 3),
                         edge=bool(on_edge[i]), est=(None if est is None else str(est[i])),
                         type=(None if diff is None else ("오탐" if n_err[i] == 0 else ("돌출" if mdiff[i] > 0 else "깎임"))),
                         dz=(None if diff is None or n_err[i] == 0 else round(float(mdiff[i]), 2)), cx=round(c + cx * a, 1), cy=round(f + cy * e, 1), bbox_px=[int(c0), int(r0), int(c1), int(r1)]))
    order = sorted(range(n), key=lambda i: (-rows[i]["max_prob"], -rows[i]["area_m2"]))
    rows = [rows[i] for i in order]
    for k, r in enumerate(rows):
        r["rank"] = k + 1
    geoms = [polys.get(r["id"], []) for r in rows]
    return rows, geoms


def write_geojson(path, rows, geoms, crs):
    feats = []
    for r, g in zip(rows, geoms):
        props = {k: r[k] for k in ("rank", "area_m2", "max_prob", "mean_prob", "edge", "est", "type", "dz", "cx", "cy") if r.get(k) is not None}
        geom = {"type": "Polygon", "coordinates": g[0]} if len(g) == 1 else {"type": "MultiPolygon", "coordinates": g}
        feats.append({"type": "Feature", "properties": props, "geometry": geom})
    fc = {"type": "FeatureCollection", "features": feats}
    if crs and str(crs).upper().startswith("EPSG:"):
        fc["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::" + str(crs).split(":")[1]}}
    json.dump(fc, open(path, "w", encoding="utf-8"), ensure_ascii=False)


def write_shp(path_noext, rows, geoms, crs_wkt):
    """pyshp가 있으면 SHP도 저장 (QGIS·ArcGIS에서 바로 열기)."""
    try:
        import shapefile
    except ImportError:
        return False

    def signed(ring):
        return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:])) / 2

    with shapefile.Writer(path_noext, shapeType=shapefile.POLYGON, encoding="utf-8") as w:
        for fld, typ, size, dec in (("rank", "N", 8, 0), ("area_m2", "N", 10, 0), ("max_prob", "N", 6, 3),
                                    ("mean_prob", "N", 6, 3), ("edge", "N", 1, 0), ("est", "C", 10, 0), ("type", "C", 10, 0), ("dz", "N", 8, 2)):
            w.field(fld, typ, size=size, decimal=dec)
        for r, g in zip(rows, geoms):
            parts = []
            for poly in g:
                for k, ring in enumerate(poly):
                    ring = [tuple(p) for p in ring]
                    cw = signed(ring) < 0
                    if (k == 0) != cw:          # 바깥 고리는 시계 방향, 구멍은 반시계
                        ring = ring[::-1]
                    parts.append(ring)
            w.poly(parts)
            w.record(r["rank"], r["area_m2"], r["max_prob"], r["mean_prob"], int(r["edge"]), r.get("est") or "", r.get("type") or "", r.get("dz"))
    if crs_wkt:
        open(path_noext + ".prj", "w").write(crs_wkt)
    return True


# ====================================================================== 화면용 그림
def _save_png(path, rgba):
    from PIL import Image
    Image.fromarray(rgba).save(path, optimize=True)


def _down(a, f):
    return a if f == 1 else a[::f, ::f]


def web_layers(out, shade, nd, prob, preds, gt, edge_band, max_px, diff=None, est_maps=None):
    """음영기복(회색) + 투명 겹침 그림들. 화면에서 겹쳐 보여 줌."""
    os.makedirs(os.path.join(out, "web"), exist_ok=True)
    H, W = shade.shape
    f = max(1, int(math.ceil(max(H, W) / max_px)))
    v = ~nd
    g = np.clip((shade + 0.2) / 1.2, 0, 1)
    gray = (g * 255).astype(np.uint8)
    rgba = np.dstack([gray, gray, gray, np.where(v, 255, 0).astype(np.uint8)])
    rgba[~v, :3] = (40, 70, 110); rgba[~v, 3] = 255                       # NoData(점 빈 곳 등) = 짙은 파랑
    _save_png(os.path.join(out, "web", "hillshade.png"), _down(rgba, f))
    # 확률 (0.3 미만 투명)
    import matplotlib
    cm = matplotlib.colormaps["inferno"]
    pr = np.where(v, prob, 0)
    col = (cm(pr)[..., :3] * 255).astype(np.uint8)
    al = np.clip((pr - 0.3) / 0.5, 0, 1) * 220
    _save_png(os.path.join(out, "web", "prob.png"), _down(np.dstack([col, al.astype(np.uint8)]), f))
    names = {}
    for t, p in preds.items():
        tag = f"{int(round(t * 100)):03d}"
        a = np.zeros((H, W, 4), np.uint8); a[p] = (255, 30, 30, 255)
        _save_png(os.path.join(out, "web", f"flag_{tag}.png"), _down(a, f)); names[tag] = f"flag_{tag}.png"
        if est_maps is not None:
            for key, col in (("raised", (240, 40, 40, 255)), ("cut", (60, 120, 255, 255)), ("unsure", (255, 215, 0, 255))):
                a = np.zeros((H, W, 4), np.uint8); a[est_maps[t] == key] = col
                _save_png(os.path.join(out, "web", f"flag_{tag}_{key}.png"), _down(a, f))
        if gt is not None:
            t1 = gt == 1; vv = gt != 255
            a = np.zeros((H, W, 4), np.uint8)
            a[t1 & p & vv] = (30, 170, 60, 255); a[t1 & ~p & vv] = (230, 30, 30, 255); a[~t1 & p & vv] = (40, 100, 240, 255)
            _save_png(os.path.join(out, "web", f"compare_{tag}.png"), _down(a, f))
    if gt is not None:
        a = np.zeros((H, W, 4), np.uint8)
        a[(gt == 1) & (diff > 0)] = (255, 170, 0, 255)       # 돌출: 주황
        a[(gt == 1) & (diff <= 0)] = (170, 70, 230, 255)     # 깎임: 보라
        _save_png(os.path.join(out, "web", "truth.png"), _down(a, f))
    a = np.zeros((H, W, 4), np.uint8); a[edge_band & v] = (255, 150, 0, 70)
    _save_png(os.path.join(out, "web", "edge.png"), _down(a, f))
    return f


def write_viewer(out, result):
    """결과 폴더에 viewer.html 하나를 만든다. 그림과 데이터를 파일 안에 넣어 두어, 더블클릭만으로(서버 없이) 열린다."""
    import base64
    web = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
    tpl = next((os.path.join(web, n) for n in ("review.html", "index.html") if os.path.exists(os.path.join(web, n))), None)
    if tpl is None:
        return
    img = {}
    for f in sorted(os.listdir(os.path.join(out, "web"))):
        if f.endswith(".png"):
            img[f] = "data:image/png;base64," + base64.b64encode(open(os.path.join(out, "web", f), "rb").read()).decode()
    data = json.dumps(dict(res=result, img=img), ensure_ascii=False).replace("</", "<\\/")
    html = open(tpl, encoding="utf-8").read()
    html = html.replace("<title>DEM 1차 검수 보조</title>", f"<title>{result['name']} — DEM 1차 검수 보조</title>", 1)
    html = html.replace("<script>\nconst $", f"<script>window.__STATIC__ = {data};</script>\n<script>\nconst $", 1)
    open(os.path.join(out, "viewer.html"), "w", encoding="utf-8").write(html)


def threshold_outputs(out, t):
    """이미 끝난 결과(추론 모드)에 새 임계값 t를 적용: 의심 칸·검수 구역·유형·그림·파일을 만든다 (모델을 다시 돌리지 않음)."""
    import rasterio
    t = round(float(t), 2); tag = f"{int(round(t * 100)):03d}"
    res = json.load(open(os.path.join(out, "result.json"), encoding="utf-8"))
    cache = os.path.join(out, f"thr_{tag}.json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    need = [os.path.join(out, n) for n in ("prob.tif", "our_dem.tif", "gcount.tif", "edge.tif")]
    if not all(os.path.exists(n) for n in need):
        raise FileNotFoundError("이 결과는 예전 버전으로 만들어져 기본 임계값(0.85·0.80)만 볼 수 있습니다. 다시 검수하면 모든 임계값을 볼 수 있습니다.")
    with rasterio.open(need[0]) as src:
        prob = src.read(1); prof = src.profile; tr = src.transform; crs = src.crs
    nd = rasterio.open(need[1]).read(1) == -9999
    gcount = rasterio.open(need[2]).read(1).astype(np.int32)
    edge_band = rasterio.open(need[3]).read(1).astype(bool)
    pred = (prob > t) & ~nd
    H, W = pred.shape
    p = dict(prof, dtype="uint8", nodata=255); p.pop("predictor", None)
    with rasterio.open(os.path.join(out, f"flag_{tag}.tif"), "w", **p) as dst:
        dst.write(np.where(nd, 255, pred.astype(np.uint8)).astype(np.uint8), 1)
    rows, geoms = review_areas(pred, np.where(nd, 0, prob), edge_band, tr, None, None, gcount)
    crs_str = res["grid"].get("crs", "")
    try:
        crs_wkt = crs.to_wkt(version="WKT1_ESRI") if crs else None
    except Exception:
        crs_wkt = None
    write_geojson(os.path.join(out, f"review_areas_{tag}.geojson"), rows, geoms, crs_str)
    write_shp(os.path.join(out, f"review_areas_{tag}"), rows, geoms, crs_wkt)
    f = res["grid"]["web_factor"]
    lab, _ = ndi.label(pred, structure=S8)
    key = {"깎임": "cut", "돌출": "raised", "불확실": "unsure"}
    lut = np.array([""] * (len(rows) + 1), dtype="<U6")
    for r in rows:
        lut[r["id"]] = key[r["est"]]
    em = lut[lab]
    a = np.zeros((H, W, 4), np.uint8); a[pred] = (255, 30, 30, 255)
    _save_png(os.path.join(out, "web", f"flag_{tag}.png"), _down(a, f))
    for k, col in (("raised", (240, 40, 40, 255)), ("cut", (60, 120, 255, 255)), ("unsure", (255, 215, 0, 255))):
        a = np.zeros((H, W, 4), np.uint8); a[em == k] = col
        _save_png(os.path.join(out, "web", f"flag_{tag}_{k}.png"), _down(a, f))
    r = dict(threshold=f"{t:.2f}", rows=rows, flagged_pct=round(float(pred[~nd].mean()) * 100, 2), n_areas=len(rows))
    json.dump(r, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    return r


# ====================================================================== 한 작업 실행
def run_job(points, out, model_dir, dem=None, opts=None, log=print, model_cache=None):
    """points: LAS/LAZ 경로 목록(한 지역), dem: 검증 DEM 경로(없으면 추론만). 결과는 out 폴더에."""
    import rasterio
    from rasterio.transform import from_origin
    o = dict(DEFAULTS, **(opts or {}))
    L = Logger(log)
    t_start = time.time()
    os.makedirs(out, exist_ok=True)
    thrs = sorted({round(float(t), 2) for t in o["thresholds"]}, reverse=True)

    # 격자 정하기: 검증 DEM이 있으면 그 격자, 없으면 점군 범위를 1 m로 맞춤
    (bx0, by0, bx1, by1), las_crs, has_time, n_all = laz_bounds_and_crs(points)
    bounds_by_file = {p: laz_bounds_and_crs([p])[0] for p in points} if len(points) > 1 else {points[0]: (bx0, by0, bx1, by1)}
    L(f"점군 {len(points)}개 파일, 점 {n_all:,}개, 범위 X {bx0:.1f}~{bx1:.1f}, Y {by0:.1f}~{by1:.1f}")
    if dem:
        ref, ref_bad, prof, tr = read_dem(dem)
        H, W = ref.shape; x0, ytop = tr.c, tr.f
        crs = prof.get("crs") or o["crs"] or las_crs
        mode = "score"
        L(f"채점 모드: 검증 DEM {W}×{H} 칸")
    else:
        x0, ytop = math.floor(bx0), math.ceil(by1)
        W, H = int(math.ceil(bx1) - x0), int(ytop - math.floor(by0))
        crs = o["crs"] or las_crs
        tr = from_origin(x0, ytop, 1.0, 1.0)
        mode = "infer"
        L(f"추론 모드: 점군 범위로 1 m 격자 {W}×{H} 칸")
    crs_str = str(crs) if crs else ""
    if not crs_str:
        L("주의: 좌표계를 찾지 못했습니다. 결과 파일에 좌표계가 비어 있습니다 (화면의 좌표계 칸에 EPSG 코드를 넣으면 해결)")

    # 1) 블록마다 우리 DEM
    B = int(o["block"])
    ours = np.full((H, W), np.nan); empty = np.zeros((H, W), bool); gcount = np.zeros((H, W), np.int32)
    blocks = [(r, c) for r in range(0, H, B) for c in range(0, W, B)]
    infos, n_ground = [], 0
    for k, (r, c) in enumerate(blocks):
        h, w = min(B, H - r), min(B, W - c)
        L(f"[DEM {k + 1}/{len(blocks)}] 블록 행 {r}~{r + h}, 열 {c}~{c + w}")
        d, e, info, ng, gcn = build_block_dem(points, bounds_by_file, x0 + c, ytop - r, w, h, o, L)
        ours[r:r + h, c:c + w] = d; empty[r:r + h, c:c + w] = e; gcount[r:r + h, c:c + w] = gcn
        infos.append(info); n_ground += ng
    empty = remove_small(empty, 4)          # 점이 하나도 없는 칸이 8방향 4칸 이상 뭉친 곳(수면 등)
    nd = empty | ~np.isfinite(ours)
    if mode == "score":
        nd |= ref_bad
    L(f"우리 DEM 완성, NoData {nd.mean() * 100:.1f}%")

    # 점군 바깥 끝 띠 (이웃 점군이 없어 PTD가 거친 곳)
    have = np.zeros((H, W), bool)
    for p, bb in bounds_by_file.items():
        c0, c1 = int(math.floor(bb[0] - x0)), int(math.ceil(bb[2] - x0))
        r0, r1 = int(math.floor(ytop - bb[3])), int(math.ceil(ytop - bb[1]))
        have[max(r0, 0):max(min(r1, H), 0), max(c0, 0):max(min(c1, W), 0)] = True
    E = int(o["edge"])
    edge_band = ~ndi.binary_erosion(have, structure=np.ones((3, 3), bool), iterations=E, border_value=0) if E > 0 else np.zeros((H, W), bool)

    # 2) 모델
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_cache is not None and model_cache.get("dir") == model_dir:
        model, card = model_cache["model"], model_cache["card"]
    else:
        model, card = build_model(model_dir, device)
        if model_cache is not None:
            model_cache.update(dir=model_dir, model=model, card=card)
    L(f"모델 {card['_arch']} ({card['_weights']}, 입력 채널 {card['input_channels']}) / {device.type}")
    t_pred = time.time()
    prob = predict(model, card, np.where(nd, np.nan, ours), device, L)
    t_pred = time.time() - t_pred
    L(f"추론 {t_pred:.1f}초")
    preds = {t: (prob > t) & ~nd for t in thrs}

    # 3) 채점 (검증 DEM이 있을 때)
    gt = None; scores = {}; diff = None
    if mode == "score":
        m2 = build_masks(np.where(nd, 0, ref), np.where(nd, 0, ours), nd)
        gt = np.where(nd, 255, m2.astype(np.uint8)).astype(np.uint8)
        diff = np.where(nd, 0.0, ours - ref)
        gt_eval = np.where(edge_band, 255, gt).astype(np.uint8)
        for t in thrs:
            s = score(preds[t], gt_eval, o["blob_cover"])
            s["edge_included"] = score(preds[t], gt, o["blob_cover"])
            v = gt_eval != 255
            for nm, m in (("cut", (gt_eval == 1) & (diff <= 0)), ("raised", (gt_eval == 1) & (diff > 0))):
                s[f"recall_{nm}"] = round(float((preds[t] & m).sum()) / max(int(m.sum()), 1), 4)
                s[f"area_{nm}_pct"] = round(float(m.sum()) / max(int(v.sum()), 1) * 100, 2)
            scores[f"{t:.2f}"] = s
            L(f"채점 @{t:.2f} (가장자리 {E} m 제외): P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} | "
              f"덩어리 {s['gt_found']}/{s['gt_objects']} 찾음({int(o['blob_cover'] * 100)}% 이상) | 표시 면적 {s['flagged_area_pct']}%")

    # 4) 저장
    prof = dict(driver="GTiff", count=1, compress="deflate", height=H, width=W, transform=tr, crs=crs or None)

    def save(name, arr, dtype, nodata):
        p = dict(prof, dtype=dtype, nodata=nodata)
        if dtype == "float32":
            p["predictor"] = 3
        with rasterio.open(os.path.join(out, name), "w", **p) as dst:
            dst.write(arr.astype(dtype), 1)

    save("our_dem.tif", np.where(nd, -9999, ours), "float32", -9999)
    save("prob.tif", np.where(nd, -1, prob), "float32", -1)
    shade = hillshade(np.where(nd, np.nan, ours))
    save("hillshade.tif", np.where(nd, 0, np.clip((shade + 0.2) / 1.2, 0, 1) * 254 + 1), "uint8", 0)
    if gt is not None:
        save("mask_min2.tif", gt, "uint8", 255)
    save("gcount.tif", np.clip(gcount, 0, 65535), "uint16", None)     # 칸별 PTD 지면점 수 (임계값을 바꿀 때 유형 추정에 씀)
    save("edge.tif", edge_band.astype(np.uint8), "uint8", None)         # 점군 끝 가장자리 띠
    crs_wkt = None
    try:
        from rasterio.crs import CRS
        crs_wkt = CRS.from_user_input(crs).to_wkt(version="WKT1_ESRI") if crs else None
    except Exception:
        crs_wkt = None
    areas = {}; est_maps = {}
    for t in thrs:
        tag = f"{int(round(t * 100)):03d}"
        save(f"flag_{tag}.tif", np.where(nd, 255, preds[t].astype(np.uint8)), "uint8", 255)
        rows, geoms = review_areas(preds[t], prob, edge_band, tr, diff, gt, gcount)
        if gt is not None:     # 채점 모드: 추정 유형이 정답 유형과 얼마나 맞는지
            dec = [r for r in rows if r["type"] in ("깎임", "돌출") and r["est"] != "불확실"]
            judged = [r for r in rows if r["type"] in ("깎임", "돌출")]
            A = lambda rs: sum(r["area_m2"] for r in rs)
            sc = scores[f"{t:.2f}"]
            sc["est_decided_area_pct"] = round(A(dec) / max(A(judged), 1) * 100, 1)
            sc["est_accuracy_area_pct"] = round(A([r for r in dec if r["est"] == r["type"]]) / max(A(dec), 1) * 100, 1)
            for k in ("깎임", "돌출"):
                tk = [r for r in judged if r["type"] == k]
                sc[f"est_{'cut' if k == '깎임' else 'raised'}_hit_area_pct"] = round(A([r for r in tk if r["est"] == k]) / max(A(tk), 1) * 100, 1)
            L(f"  유형 추정 @{t:.2f}: 판정 면적 {sc['est_decided_area_pct']}%, 맞힘(면적) {sc['est_accuracy_area_pct']}%, "
              f"깎임→깎임 {sc['est_cut_hit_area_pct']}%, 돌출→돌출 {sc['est_raised_hit_area_pct']}%")
        write_geojson(os.path.join(out, f"review_areas_{tag}.geojson"), rows, geoms, crs_str)
        shp = write_shp(os.path.join(out, f"review_areas_{tag}"), rows, geoms, crs_wkt)
        areas[tag] = rows
        em = np.full((H, W), "", dtype="<U6")
        lab_t, _ = ndi.label(preds[t], structure=S8)
        if rows:
            key = {"깎임": "cut", "돌출": "raised", "불확실": "unsure"}
            lut = np.array([""] + [""] * len(rows), dtype="<U6")
            for r in rows:
                lut[r["id"]] = key[r["est"]]
            em = lut[lab_t]
        est_maps[t] = em
        v = ~nd
        L(f"@{t:.2f}: 검수 구역 {len(rows):,}개, 표시 면적 {preds[t][v].mean() * 100:.2f}% (유효 {v.sum() / 1e6:.2f} km²)"
          + ("" if shp else " — SHP는 pyshp 미설치로 건너뜀(GeoJSON만)"))
    f = web_layers(out, shade, nd, prob, preds, gt, edge_band, o["web_max_px"], diff, est_maps)

    result = dict(
        name=o["title"] or os.path.basename(os.path.normpath(out)), mode=mode, created=time.strftime("%Y-%m-%d %H:%M:%S"),
        inputs=dict(points=[os.path.basename(p) for p in points], dem=os.path.basename(dem) if dem else None),
        grid=dict(x0=x0, ytop=ytop, width=W, height=H, cell=1.0, crs=crs_str, web_factor=f),
        options={k: o[k] for k in ("thin", "margin", "block", "ptd_building", "ptd_dist", "ptd_angle", "edge", "blob_cover")},
        thresholds=[f"{t:.2f}" for t in thrs],
        type_rule=dict(EST, note="검증 DEM 없이 구역 안 PTD 지면점 밀도로 깎임·돌출을 추정"),
        model=dict(arch=card["_arch"], weights=card["_weights"], input_channels=card["input_channels"],
                   val_threshold=card.get("threshold"), best_epoch=card.get("best_epoch")),
        thinning=infos, ground_points=n_ground,
        stats=dict(valid_km2=round(float((~nd).sum()) / 1e6, 3), nodata_pct=round(float(nd.mean()) * 100, 2),
                   flagged_pct={f"{t:.2f}": round(float(preds[t][~nd].mean()) * 100, 2) for t in thrs},
                   n_areas={f"{t:.2f}": len(areas[f'{int(round(t * 100)):03d}']) for t in thrs}),
        scores=scores, seconds=round(time.time() - t_start, 1), predict_seconds=round(t_pred, 1), device=device.type,
        areas=areas,
    )
    json.dump(result, open(os.path.join(out, "result.json"), "w", encoding="utf-8"), ensure_ascii=False)
    write_viewer(out, result)
    L(f"완료: {out} ({result['seconds']:.0f}초)")
    return result
