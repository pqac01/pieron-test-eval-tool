import cv2
import numpy as np
from scipy.spatial import cKDTree

N_ROWS, N_COLS = 20, 20
BODY = 24
PATCH = 2 * round(1.2 * BODY) + 1


SYMBOLS = {"T": (0, -1), "TR": (1, -1), "R": (1, 0), "BR": (1, 1),
           "B": (0, 1), "BL": (-1, 1), "L": (-1, 0), "TL": (-1, -1)}
NAMES = list(SYMBOLS)
DEFAULT_TARGETS = ["L", "B", "BL", "TR"]    


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)




def darkness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    bg = cv2.resize(bg, g.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return 255 - cv2.divide(g, bg, scale=255)


def square_template(b):
    t, m = max(1, round(0.18 * b)), round(0.3 * b)
    tpl = np.zeros((b + 2 * m, b + 2 * m), np.float32)
    cv2.rectangle(tpl, (m + t // 2,) * 2, (m + b - 1 - t // 2,) * 2, 1.0, t)
    return tpl


def square_map(dark, b, blur=1.5):
    tpl = cv2.GaussianBlur(square_template(round(b)), (0, 0), blur)
    r = cv2.matchTemplate(cv2.GaussianBlur(dark, (0, 0), blur).astype(np.float32), tpl, cv2.TM_CCOEFF_NORMED)
    h, w = tpl.shape
    return cv2.copyMakeBorder(r, h // 2, h - 1 - h // 2, w // 2, w - 1 - w // 2, cv2.BORDER_CONSTANT, value=0)


def local_max(r, k, thr):
    mx = cv2.dilate(r, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((r == mx) & (r > thr))
    return np.c_[xs, ys].astype(float), r[ys, xs]


def normalize(img, probe_side=1600):
    s0 = probe_side / max(img.shape[:2])
    small = darkness(cv2.resize(img, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA))

    def score(b):   
        _, v = local_max(square_map(small, b), b, 0.2)
        return np.sort(v)[-N_ROWS * N_COLS:].mean() if len(v) else 0

    b = max(np.geomspace(8, 48, 12).round().astype(int), key=score)   
    b = max(range(b - 2, b + 3), key=score)                           
    f = [score(b - 1), score(b), score(b + 1)]                        
    b += 0.5 * (f[0] - f[2]) / (f[0] - 2 * f[1] + f[2])
    s = s0 * BODY / b
    work = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return work, s




def find_squares(dark, thr=0.5):
    pts, _ = local_max(square_map(dark, BODY), BODY, thr)
    return pts




def lattice_axes(pts):
    d, idx = cKDTree(pts).query(pts, k=5)
    v = (pts[idx[:, 1:]] - pts[:, None]).reshape(-1, 2)
    v = v[d[:, 1:].ravel() < 1.5 * np.median(d[:, 1])]
    
    theta = np.angle(np.exp(4j * np.arctan2(v[:, 1], v[:, 0])).mean()) / 4
    ex = np.array([np.cos(theta), np.sin(theta)])       
    ey = np.array([-ex[1], ex[0]])                      
    horiz = np.abs(v @ ex) > np.abs(v @ ey)
    return np.median(np.abs(v[horiz] @ ex)) * ex, np.median(np.abs(v[~horiz] @ ey)) * ey


def apply_h(H, p):
    return cv2.perspectiveTransform(np.asarray(p, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def fit_lattice(pts, tol=0.3):
    u, w = lattice_axes(pts)
    tree = cKDTree(pts)
    seed = pts[np.argmax([len(n) for n in tree.query_ball_point(pts, 2.2 * np.linalg.norm(u))])]
    H = np.array([[u[0], w[0], seed[0]], [u[1], w[1], seed[1]], [0, 0, 1]])
    tol_px = tol * np.linalg.norm(u)

    def snap(H):    
        lat = np.round(apply_h(np.linalg.inv(H), pts))
        return lat, np.linalg.norm(apply_h(H, lat) - pts, axis=1) < tol_px

    for radius in (2, 4, 8, 16, 32):
        lat, ok = snap(H)
        ok &= np.abs(lat).max(axis=1) <= radius
        if ok.sum() < 8:
            return None
        H, _ = cv2.findHomography(lat[ok], pts[ok])

    lat, ok = snap(H)
    a, b = lat[ok].T.astype(int)
    
    ca, na = np.unique(a, return_counts=True)
    ca = ca[na >= 5]
    cols = max(np.split(ca, np.flatnonzero(np.diff(ca) != 1) + 1), key=len)
    
    inside = np.isin(a, cols)
    cb, nb = np.unique(b[inside], return_counts=True)
    rows = cb[nb >= 5]
    if len(cols) != N_COLS or len(rows) != N_ROWS:
        return None

    sel = inside & np.isin(b, rows)
    H, _ = cv2.findHomography(np.c_[a, b][sel].astype(float), pts[ok][sel])
    return dict(H=H, cols=cols, rows=rows)




def rectify(img, lattice):
    H, cols, rows = lattice["H"], lattice["cols"], lattice["rows"]
    a0, b0 = cols[0], rows[0]
    c = apply_h(H, [[a0 + 9.5, b0 + 11], [a0 + 10.5, b0 + 11], [a0 + 9.5, b0 + 12]])
    cw, ch = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[0])
    
    S = np.array([[cw, 0, cw * (0.5 - a0)], [0, ch, ch * (0.5 - b0)], [0, 0, 1]])
    size = (round(cw * N_COLS), round(ch * (rows[-1] - b0 + 1)))
    rect = cv2.warpPerspective(img, S @ np.linalg.inv(H), size, flags=cv2.INTER_LINEAR)
    centers = np.array([[((a - a0 + 0.5) * cw, (b - b0 + 0.5) * ch) for a in cols] for b in rows])
    return rect, centers


def refine_centers(dark_rect, centers, search=6):
    r = square_map(dark_rect, BODY)
    out = np.zeros(centers.shape, int)
def best_in_window(r, centers, search):
    pos, val = np.zeros(centers.shape, int), np.zeros(centers.shape[:2])
    for i, j in np.ndindex(centers.shape[:2]):
        x, y = np.round(centers[i, j]).astype(int)
        x0, y0 = max(x - search, 0), max(y - search, 0)
        win = r[y0:y + search + 1, x0:x + search + 1]
        dy, dx = np.unravel_index(win.argmax(), win.shape)
        pos[i, j], val[i, j] = (x0 + dx, y0 + dy), win[dy, dx]
    return pos, val

    return max(range(BODY - 4, BODY + 3),
               key=lambda b: best_in_window(square_map(dark_rect, b), centers, search)[1].mean())


def refine_centers(dark_rect, centers, body, search=6):
    return best_in_window(square_map(dark_rect, body), centers, search)[0]


def cut_cells(img, centers):
    h = PATCH // 2
    pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT, value=0)
    return np.array([[pad[y:y + PATCH, x:x + PATCH] for x, y in row] for row in centers])




def line_kernel(deg, length):
    k = np.zeros((length, length), np.uint8)
    r = (length - 1) / 2
    dx, dy = np.cos(np.radians(deg)) * r, -np.sin(np.radians(deg)) * r
    cv2.line(k, (round(r - dx), round(r - dy)), (round(r + dx), round(r + dy)), 1, 1)
    return k


def strike_layer(dark_rect, length=1.1, ink_factor=0.6):
    thr, _ = cv2.threshold(dark_rect, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr *= ink_factor
    ink = cv2.morphologyEx(((dark_rect > thr) * 255).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    L = round(length * BODY) | 1
    angles = [30, 40, 50, 60, 120, 130, 140, 150]
    return np.max([cv2.morphologyEx(ink, cv2.MORPH_OPEN, line_kernel(a, L)) for a in angles], axis=0)


def strike_scores(line_cells):
    """Cellánként: a négyzet területének mekkora részét fedi áthúzó vonal (0..1)."""
    c, h = PATCH // 2, BODY // 2
    return (line_cells[:, :, c - h:c + h, c - h:c + h] > 0).mean(axis=(2, 3))




def symbol_templates(body):
    c, t = np.array([PATCH // 2, PATCH // 2]), round(0.18 * body)
    half = (body - t) / 2
    out = []
    for d in map(np.array, SYMBOLS.values()):
        tpl = np.zeros((PATCH, PATCH), np.float32)
        cv2.rectangle(tpl, tuple(np.round(c - half).astype(int)), tuple(np.round(c + half).astype(int)), 1.0, t)
        start = c + d * half
        end = start + d * (0.39 if d.all() else 0.51) * body
        cv2.line(tpl, tuple(np.round(start).astype(int)), tuple(np.round(end).astype(int)), 1.0, t)
        out.append(cv2.GaussianBlur(tpl, (0, 0), 1.5))
    return np.array(out)


def classify(cells, line_cells, body):
    x = np.array([cv2.GaussianBlur(c, (0, 0), 1.5) for c in cells.reshape(-1, PATCH, PATCH).astype(np.float32)])
    w = (line_cells.reshape(-1, PATCH, PATCH) == 0).astype(np.float32)
    x, w, t = x[:, None], w[:, None], symbol_templates(body)[None]      # (400,1,P,P), (400,1,P,P), (1,8,P,P)

    def centered(a):    
        return a - (a * w).sum((2, 3), keepdims=True) / w.sum((2, 3), keepdims=True)

    xc, tc = centered(x), centered(t)
    ncc = (w * xc * tc).sum((2, 3)) / (np.sqrt((w * xc ** 2).sum((2, 3)) * (w * tc ** 2).sum((2, 3))) + 1e-6)
    score = ncc.reshape(N_ROWS, N_COLS, -1)
    return score.argmax(axis=2), score


NORMS = {
    "Általános iskola":            {"n": [158, 200, 295, 375], "T%": [90.3, 95.7, 98.5, 99.4]},
    "Gimnázium":                   {"n": [200, 255, 344, 395], "T%": [93.5, 97.0, 98.9, 99.6]},
}
CATEGORIES = ["I.", "II.", "III.", "IV.", "V."]
TARGETS_PER_ROW = 10        # a szabványos lap minden sorában ennyi célszimbólum van


def category(value, upper):
    return CATEGORIES[int(np.searchsorted(upper, value, side="left"))]


def evaluate(labels, struck, targets, group=None):
    is_target = np.isin(labels, [NAMES.index(t) for t in targets])
    marked = np.flatnonzero(struck.ravel())
    n = marked[-1] + 1 if len(marked) else 0
    done = (np.arange(N_ROWS * N_COLS) < n).reshape(N_ROWS, N_COLS)
    hit, wrong, miss = is_target & struck, ~is_target & struck, is_target & ~struck & done
    errors = int(wrong.sum() + miss.sum())
    accuracy = 100 * (n - errors) / n if n else 0.0

    n_cat = t_cat = None
    if group and n:
        n_cat, t_cat = category(n, NORMS[group]["n"]), category(round(accuracy, 1), NORMS[group]["T%"])
    bad_rows = []
    if set(targets) == set(DEFAULT_TARGETS):
        counts = is_target.sum(axis=1)
        bad_rows = [i for i in range(N_ROWS) if done[i].any() and counts[i] != TARGETS_PER_ROW]

    return dict(n=int(n), hits=int(hit.sum()), wrong=int(wrong.sum()), missed=int(miss.sum()),
                errors=errors, accuracy=accuracy, n_category=n_cat, accuracy_category=t_cat,
                bad_rows=bad_rows, targets_per_row=is_target.sum(axis=1),
                hit=hit, wrong_mask=wrong, miss_mask=miss, done=done, is_target=is_target)




def analyze(img):
    work, scale = normalize(img)
    dark = darkness(work)
    squares = find_squares(dark)
    lattice = fit_lattice(squares)
    if lattice is None:
        return None
    rect, centers = rectify(work, lattice)
    dark_rect = darkness(rect)
    body = measure_body(dark_rect, centers)
    centers = refine_centers(dark_rect, centers, body)
    lines = strike_layer(dark_rect)
    line_cells = cut_cells(lines, centers)
    labels, scores = classify(cut_cells(dark_rect, centers), line_cells, body)
    return dict(work=work, dark=dark, squares=squares, lattice=lattice, rect=rect, centers=centers, body=body,
                lines=lines, strike=strike_scores(line_cells), labels=labels, scores=scores)


GREEN, RED, YELLOW, GRAY, ORANGE = (40, 170, 40), (40, 40, 220), (0, 200, 240), (170, 170, 170), (0, 120, 255)


def draw_overlay(rect, centers, labels, res):
    vis = rect.copy()
    h = round(0.8 * BODY)
    for i, j in np.ndindex(N_ROWS, N_COLS):
        x, y = centers[i, j]
        if res["hit"][i, j]:
            color, th = GREEN, 3
        elif res["wrong_mask"][i, j]:
            color, th = RED, 3
        elif res["miss_mask"][i, j]:
            color, th = YELLOW, 3
        elif res["done"][i, j]:
            color, th = GRAY, 1
        else:
            continue
        cv2.rectangle(vis, (x - h, y - h), (x + h, y + h), color, th)
    for i in res["bad_rows"]:
        x0, y0 = centers[i, 0] - h - 5
        x1, y1 = centers[i, -1] + h + 5
        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), ORANGE, 2)
    for i, j in np.ndindex(N_ROWS, N_COLS):     # a szimbólum felismert típusa kis betűkkel
        x, y = centers[i, j]
        cv2.putText(vis, NAMES[labels[i, j]], (x - h, y + h + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                    (200, 60, 0) if res["is_target"][i, j] else GRAY, 1, cv2.LINE_AA)
    return vis


def draw_points(img, pts, color=(0, 0, 255), r=5):
    vis = img.copy()
    for x, y in pts:
        cv2.circle(vis, (int(x), int(y)), r, color, -1)
    return vis


def grid_points(lattice):
    g = [[a, b] for b in lattice["rows"] for a in lattice["cols"]]
    return apply_h(lattice["H"], np.array(g, float))
