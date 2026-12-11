"""빠른 TIN: triangle(Shewchuk)로 삼각망 + numba 버킷 격자로 점 위치 찾기·선형 보간."""
import numpy as np
import numba as nb
import triangle as tr


def triangulate(px, py):
    P = np.c_[px, py].astype(np.float64)
    return tr.triangulate({"vertices": P}, "Q")["triangles"].astype(np.int64)


@nb.njit(cache=True)
def _build_buckets(px, py, T, x0, y0, g, nxb, nyb):
    nt = T.shape[0]
    cnt = np.zeros(nxb * nyb + 1, np.int64)
    for t in range(nt):
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        xmin = min(px[a], px[b], px[c]); xmax = max(px[a], px[b], px[c])
        ymin = min(py[a], py[b], py[c]); ymax = max(py[a], py[b], py[c])
        i0 = max(int((xmin - x0) / g), 0); i1 = min(int((xmax - x0) / g), nxb - 1)
        j0 = max(int((ymin - y0) / g), 0); j1 = min(int((ymax - y0) / g), nyb - 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                cnt[j * nxb + i + 1] += 1
    for k in range(1, nxb * nyb + 1):
        cnt[k] += cnt[k - 1]
    idx = np.empty(cnt[-1], np.int64)
    pos = cnt[:-1].copy()
    for t in range(nt):
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        xmin = min(px[a], px[b], px[c]); xmax = max(px[a], px[b], px[c])
        ymin = min(py[a], py[b], py[c]); ymax = max(py[a], py[b], py[c])
        i0 = max(int((xmin - x0) / g), 0); i1 = min(int((xmax - x0) / g), nxb - 1)
        j0 = max(int((ymin - y0) / g), 0); j1 = min(int((ymax - y0) / g), nyb - 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                k = j * nxb + i
                idx[pos[k]] = t; pos[k] += 1
    return cnt, idx


@nb.njit(parallel=True, cache=True)
def _query(qx, qy, px, py, pz, T, cnt, idx, x0, y0, g, nxb, nyb):
    n = qx.shape[0]
    zout = np.full(n, np.nan)
    dmin = np.full(n, np.nan)
    for q in nb.prange(n):
        i = int((qx[q] - x0) / g); j = int((qy[q] - y0) / g)
        if i < 0 or j < 0 or i >= nxb or j >= nyb:
            continue
        k = j * nxb + i
        for s in range(cnt[k], cnt[k + 1]):
            t = idx[s]
            a, b, c = T[t, 0], T[t, 1], T[t, 2]
            x1, y1, x2, y2, x3, y3 = px[a], py[a], px[b], py[b], px[c], py[c]
            det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
            if det == 0.0:
                continue
            l1 = ((y2 - y3) * (qx[q] - x3) + (x3 - x2) * (qy[q] - y3)) / det
            l2 = ((y3 - y1) * (qx[q] - x3) + (x1 - x3) * (qy[q] - y3)) / det
            l3 = 1.0 - l1 - l2
            if l1 >= -1e-9 and l2 >= -1e-9 and l3 >= -1e-9:
                zout[q] = l1 * pz[a] + l2 * pz[b] + l3 * pz[c]
                d1 = (qx[q] - x1) ** 2 + (qy[q] - y1) ** 2
                d2 = (qx[q] - x2) ** 2 + (qy[q] - y2) ** 2
                d3 = (qx[q] - x3) ** 2 + (qy[q] - y3) ** 2
                dmin[q] = np.sqrt(min(d1, d2, d3))
                break
    return zout, dmin


class TIN:
    def __init__(self, px, py, pz, g=2.0):
        self.px = np.ascontiguousarray(px, np.float64); self.py = np.ascontiguousarray(py, np.float64)
        self.pz = np.ascontiguousarray(pz, np.float64)
        self.T = triangulate(self.px, self.py)
        self.x0, self.y0 = self.px.min(), self.py.min()
        self.g = g
        self.nxb = int((self.px.max() - self.x0) / g) + 1; self.nyb = int((self.py.max() - self.y0) / g) + 1
        self.cnt, self.idx = _build_buckets(self.px, self.py, self.T, self.x0, self.y0, g, self.nxb, self.nyb)

    def query(self, qx, qy):
        """(보간 높이, 가장 가까운 꼭짓점까지 수평거리). 망 밖이면 NaN."""
        return _query(np.ascontiguousarray(qx, np.float64), np.ascontiguousarray(qy, np.float64),
                      self.px, self.py, self.pz, self.T, self.cnt, self.idx, self.x0, self.y0, self.g, self.nxb, self.nyb)
