import cv2
import numpy as np
import logging
from scipy.spatial import cKDTree

def decode(img):
    file_bytes = np.frombuffer(img, dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

def to_rgb(decoded_img):
    return cv2.cvtColor(decoded_img, cv2.COLOR_BGR2RGB)

def preprocess(decoded_img):
    h, w = decoded_img.shape[:2]
    small = cv2.resize(decoded_img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)

    return cv2.divide(decoded_img, bg, scale=255)


def split_colors(norm, s_min=70, v_min=40, v_black=110):
    H, S, V = cv2.split(cv2.cvtColor(norm, cv2.COLOR_BGR2HSV))

    colored = (S > s_min) & (V > v_min)
    red   = colored & ((H < 10) | (H > 170))
    blue  = colored & (H > 95) & (H < 135)
    black = (V < v_black) & ~colored

    to_u8 = lambda m: m.astype(np.uint8) * 255
    return to_u8(red), to_u8(blue), to_u8(black)

def binarize_ink(norm, strong_k=0.8, weak_k=1.05, close_size=5):
    g = cv2.GaussianBlur(cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Hiszterézises küszöbölés: erős és gyenge maszkok meghatározása az Otsu küszöb alapján
    strong = g < t * strong_k
    weak   = (g < t * weak_k).astype(np.uint8)

    # connectedComponents megkeresi az egybefüggő pixelcsoportokat és felcímkézi őket
    # visszatér a címkék számával és a kép méretű mátrixszal, amiben a 0:háttér és 1+: címkézett pixelek vannak
    num, labels = cv2.connectedComponents(weak, connectivity=8)
    # Kiszűrjük azokat a pixelcsoportokat amelyek tartalmaznak pixelt az erős maszkból (unique az ismétléseket szűnteti meg)
    # A keep egy 1D-s lista, kiszűrjük a 0-kat is (háttér)
    keep = np.zeros(num, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    ink = keep[labels].astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)

def printed_layer(ink, red, blue, dilate=3):
    # A tintamaszkból kivágjuk a színes toll nyomát
    col = cv2.dilate(cv2.bitwise_or(red, blue), np.ones((dilate, dilate), np.uint8))
    return cv2.bitwise_and(ink, cv2.bitwise_not(col))


def find_symbols(printed):
    """Szimbólumjelöltek keresése felbontásfüggetlenül: a méretsávok a kép területéhez,
    a tipikus szimbólumméret pedig a jelöltek log-terület hisztogramjának csúcsához viszonyított.
    Visszatér: ids, súlypontok (N, 2), stat sorok, s0 (becsült szimbólum-oldalhossz px-ben, vagy None)."""
    H, W = printed.shape
    total = H * W

    # n: foltok száma, lab: címkemátrix,
    # stat: [x, y, szélesség, magasság, terület] sorok, cen: a foltok súlypontja [x, y]
    n, lab, stat, cen = cv2.connectedComponentsWithStats(printed, connectivity=8)
    x, y, w, h, a = (stat[1:, i] for i in range(5))

    # 1. Durva szűrés: a folt területe a kép méretének kis töredéke, körvonal-jellegű (nem kitöltött folt)
    fill = a / np.maximum(w * h, 1)
    rough = ((a > total * 0.00002) & (a < total * 0.01) & (w >= 5) & (h >= 5)
             & (fill > 0.2) & (fill < 0.8))
    if rough.sum() < 30:
        return np.array([], int), np.empty((0, 2)), np.empty((0, 5), int), None

    # 2. Tipikus szimbólumterület: a log-terület hisztogram csúcsa (robusztusabb a mediánnál)
    la = np.log(a[rough])
    bins = np.arange(la.min(), la.max() + 0.08, 0.08)
    hist, edges = np.histogram(la, bins=bins)
    hist = np.convolve(hist, np.ones(3), mode="same")
    typ = np.exp(edges[hist.argmax()] + 0.04)

    # 3. Végső szűrés a tipikus területhez és az oldalarányhoz képest
    ar = w / h
    ok = rough & (a > 0.4 * typ) & (a < 2.0 * typ) & (ar > 0.4) & (ar < 2.5)
    ids = np.flatnonzero(ok) + 1
    return ids, cen[ids], stat[ids], float(np.sqrt(typ))


def keep_regular(pts, lo=0.7, hi=1.4, min_nb=2):
    d, _ = cKDTree(pts).query(pts, k=2)
    pitch = np.median(d[:, 1])
    tree = cKDTree(pts)
    cnt = np.array([sum(lo*pitch < np.linalg.norm(pts[j]-pts[i]) < hi*pitch
                        for j in tree.query_ball_point(pts[i], hi*pitch)) for i in range(len(pts))])
    return cnt >= min_nb, pitch

# nem használt
# def grid_angle(pts, pitch):
#     d, idx = cKDTree(pts).query(pts, k=5)
#     v = pts[idx[:, 1:]] - pts[:, None, :]
#     dist = np.linalg.norm(v, axis=-1)
#     ang = np.arctan2(v[..., 1], v[..., 0])[dist < 1.4*pitch]
#     return np.angle(np.exp(4j*ang).mean()) / 4


def _cluster_1d(vals, gap):
    order = np.argsort(vals)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if vals[i] - vals[cur[-1]] > gap: groups.append(cur); cur = [i]
        else: cur.append(i)
    groups.append(cur)
    return groups


def fit_grid(pts, pitch, n_cols=20, min_row=10):
    """Sor- és oszlopegyenesek illesztése; perspektívatűrő (oszlopok nem párhuzamosak).
    Visszaadja a (n_rows, n_cols, 2) cellaközéppont-tömböt."""
    rows = [r for r in _cluster_1d(pts[:, 1], gap=pitch*0.4) if len(r) >= min_row]
    rows = sorted(rows, key=lambda r: pts[r, 1].mean())

    clean = []
    for r in rows:
        r = np.array(sorted(r, key=lambda k: pts[k, 0]))
        if len(r) > 1 and pts[r[1], 0] - pts[r[0], 0] > 1.5*pitch:   # sorszám a bal szélen
            r = r[1:]
        clean.append(r)

    def fitline(u, v):
        return cv2.fitLine(np.c_[u, v].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()

    full = [r for r in clean if len(r) == n_cols]          # teljes sorok: az oszlopindex = sorrend
    C = [fitline(np.array([pts[r[j], 1] for r in full]), np.array([pts[r[j], 0] for r in full]))
         for j in range(n_cols)]
    R = [fitline(pts[r, 0], pts[r, 1]) for r in clean]

    cells = np.zeros((len(clean), n_cols, 2))
    for i, (vx, vy, x0, y0) in enumerate(R):
        for j, (wy, wx, y1, x1) in enumerate(C):
            t = np.linalg.solve([[vx, -wx], [vy, -wy]], [x1 - x0, y1 - y0])[0]
            cells[i, j] = [x0 + t*vx, y0 + t*vy]
    return cells, len(full)

# ---------------

def to_working(img, long_side=2576):
    s = long_side / max(img.shape[:2])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=s, fy=s, interpolation=interp), s

def detect_grid(decoded_img):
    img, s = to_working(decoded_img)
    norm = preprocess(img)
    red, blue, black = split_colors(norm)
    ink = binarize_ink(norm)
    printed = printed_layer(ink, red, blue)

    ids, pts, st, s0 = find_symbols(printed)
    logging.debug("Szimbólumjelöltek: %d, s0=%s", len(pts), s0)
    if s0 is None or len(pts) < 100:
        return None
    m, pitch = keep_regular(pts)
    cells, n_full = fit_grid(pts[m], pitch)
    if cells.shape[0] != 20 or n_full < 5:      # nem 20 sor vagy kevés teljes sor
        return None
    return dict(img=img, norm=norm, red=red, blue=blue, ink=ink,
                cells=cells / s,
                cells_work=cells,
                scale=s, pitch=pitch / s, n_full=n_full,
                symbol_px_orig=s0 / s)    # szimbólumméret az eredeti képen (minőségi kapuhoz)

def draw_grid(img, cells, r=3):
    vis = img.copy()
    for x, y in cells.reshape(-1, 2):
        cv2.circle(vis, (int(x), int(y)), r, (0, 0, 255), -1)
    return vis