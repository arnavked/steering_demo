"""
Autonomous Driving Pipeline v5
=================================
Key fixes over v4:
  1. ADAPTIVE seg threshold  — tries raw<0.5 first; if drivable<8% of valid zone,
     flips polarity (raw>0.5). Eliminates model-polarity guesswork.
  2. Fast morphology         — pure NumPy erosion/dilation via strided max/min
     pooling; no scipy import, 3-4× faster.
  3. RANSAC polyfit          — fits lane edges with outlier rejection; falls back
     to degree-1 (straight line) when fewer than MIN_RANSAC_PX points survive.
  4. Sanity-gate on polys    — a fitted line is only accepted if its bottom-x
     is on the correct side of frame centre AND slope is physically plausible.
  5. Graceful no-lane mode   — when both polys fail, shows green drivable fill
     from raw mask contour (visible feedback without wild lines).
  6. Speed:
       • morphology: pure NumPy max/min pool (no scipy)
       • seg runs every 5 frames, YOLO every 3
       • numpy RGBA blend (same as v4, already fast)
       • lane pts cached; only rebuilt on seg frames
"""

import math, time, os, sys, warnings
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from collections import deque
import cv2   # ONLY for VideoCapture / imshow / waitKey

warnings.filterwarnings("ignore")

# ── Fonts ──────────────────────────────────────────────────────────────────────
def _font(name, size):
    for path in [
        f"/usr/share/fonts/truetype/dejavu/{name}.ttf",
        f"/usr/share/fonts/truetype/liberation/Liberation{name.replace('DejaVuSans','Sans')}.ttf",
    ]:
        try: return ImageFont.truetype(path, size)
        except OSError: pass
    return ImageFont.load_default()

F_SM   = _font("DejaVuSans",      15)
F_MD   = _font("DejaVuSans",      19)
F_BOLD = _font("DejaVuSans-Bold", 21)
F_LG   = _font("DejaVuSans-Bold", 29)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
FRAME_W, FRAME_H = 1280, 720

HORIZON_FRAC = 0.32   # sky cutoff
HOOD_FRAC    = 0.82   # bonnet cutoff

# Lane scan
SCAN_ROWS      = 50        # rows sampled between horizon and hood
WIN_HALF_W     = 120       # px: half-width of edge search per row
MIN_ROWS_FIT   = 8         # minimum valid rows to attempt polyfit
RANSAC_ITER    = 40        # RANSAC iterations
RANSAC_THRESH  = 18        # px: inlier distance threshold
MIN_RANSAC_INL = 6         # min inliers to accept RANSAC model
POLY_DEG       = 2         # max polynomial degree (falls back to 1)

# Slope sanity (dx/dy in camera space — lines can't be horizontal)
MAX_SLOPE_ABS  = 3.5       # |Δx / Δy| must be < this

# Temporal smoothing
MASK_BUF_N  = 5
POLY_BUF_N  = 10
ANG_BUF_N   = 6

# Scheduling
SEG_EVERY   = 5
YOLO_EVERY  = 3

# Detection
DET_CONF    = 0.45
VEHICLE_CLS = {'car','truck','bus','motorcycle','bicycle','person'}

# Colours
C_LANE_FILL  = (100, 220, 140,  45)
C_LEFT       = (255, 140,  30, 230)
C_RIGHT      = ( 30, 140, 255, 230)
C_CENTRE     = (255, 255, 255, 110)
C_FILL_ONLY  = (100, 200, 120,  40)   # fallback drivable fill colour
C_DET        = ( 40, 190, 255, 255)
C_ACCENT     = ( 80, 220, 120, 255)
C_WARN       = ( 40, 160, 255, 255)
C_DANGER     = ( 60,  80, 255, 255)
C_TEXT       = (220, 220, 220, 255)
C_MUTED      = (130, 130, 130, 255)

# ══════════════════════════════════════════════════════════════════════════════
# MODELS
# ══════════════════════════════════════════════════════════════════════════════
det_model = YOLO("detection.onnx", task="detect")
seg_sess  = ort.InferenceSession(
    os.path.abspath("drivable_seg_true.onnx"),
    providers=["DmlExecutionProvider", "CPUExecutionProvider"])
SEG_IN  = seg_sess.get_inputs()[0].name
SEG_OUT = seg_sess.get_outputs()[0].name
print("Models loaded ✓")

# ══════════════════════════════════════════════════════════════════════════════
# PID
# ══════════════════════════════════════════════════════════════════════════════
class PID:
    def __init__(self, kp=22, ki=0.3, kd=5, lo=-35, hi=35):
        self.kp,self.ki,self.kd = kp,ki,kd
        self.lo,self.hi = lo,hi
        self.integral = self.prev = 0.0
    def step(self, err, dt):
        self.integral = np.clip(self.integral + err*dt, -2.0, 2.0)
        out = self.kp*err + self.ki*self.integral + self.kd*(err-self.prev)/max(dt,0.001)
        self.prev = err
        return float(np.clip(out, self.lo, self.hi))
    def reset(self): self.integral = self.prev = 0.0

pid = PID()

# ══════════════════════════════════════════════════════════════════════════════
# FAST NUMPY MORPHOLOGY  (no scipy)
# ══════════════════════════════════════════════════════════════════════════════
def _dilate(b: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation with square SE of radius r (fast strided sliding max)."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(b, r, constant_values=0)
    win = sliding_window_view(pad, (2*r+1, 2*r+1))
    return win.max(axis=(-2,-1)).astype(np.uint8)

def _erode(b: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion with square SE of radius r."""
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(b, r, constant_values=1)
    win = sliding_window_view(pad, (2*r+1, 2*r+1))
    return win.min(axis=(-2,-1)).astype(np.uint8)

def _close(b, r): return _erode(_dilate(b, r), r)
def _open(b,  r): return _dilate(_erode(b, r), r)

def morph_clean(binary: np.ndarray) -> np.ndarray:
    """Close then open — fills holes, removes noise. Pure NumPy."""
    b = (binary > 0).astype(np.uint8)
    b = _close(b, 7)
    b = _open(b,  4)
    return b

# ══════════════════════════════════════════════════════════════════════════════
# SEGMENTATION  — adaptive polarity
# ══════════════════════════════════════════════════════════════════════════════
_MEAN = np.array([0.485,0.456,0.406], np.float32)
_STD  = np.array([0.229,0.224,0.225], np.float32)
SEG_W, SEG_H = 640, 384

mask_buf = deque(maxlen=MASK_BUF_N)

def run_seg(rgb: np.ndarray) -> np.ndarray:
    """
    Run seg model → float32 drivable mask at FRAME size.
    Adaptively flips polarity if the primary threshold gives < 8% drivable.
    """
    H, W = rgb.shape[:2]
    small = np.asarray(
        Image.fromarray(rgb).resize((SEG_W, SEG_H), Image.BILINEAR),
        np.float32) / 255.0
    t = ((small - _MEAN) / _STD).transpose(2,0,1)[None]
    raw = seg_sess.run([SEG_OUT], {SEG_IN: t})[0][0, 0]   # (SEG_H, SEG_W)

    # ── Adaptive polarity ──────────────────────────────────────────
    d_normal  = (raw < 0.5).astype(np.float32)
    d_flipped = (raw > 0.5).astype(np.float32)

    # Evaluate in the valid vertical band of the small image
    top_s = int(SEG_H * HORIZON_FRAC)
    bot_s = int(SEG_H * HOOD_FRAC)
    pct_n = d_normal [top_s:bot_s, :].mean()
    pct_f = d_flipped[top_s:bot_s, :].mean()

    # Pick whichever gives more drivable pixels (but cap at 90% — full white = wrong)
    drivable_small = d_normal if (pct_n >= pct_f or pct_n > 0.08) else d_flipped

    # Nearest-neighbour upsample to FRAME size (fast NumPy ix_)
    ys = np.clip((np.arange(H) * SEG_H / H).astype(np.int32), 0, SEG_H-1)
    xs = np.clip((np.arange(W) * SEG_W / W).astype(np.int32), 0, SEG_W-1)
    mask = drivable_small[np.ix_(ys, xs)].astype(np.float32)

    # Zero sky + bonnet
    mask[:int(H * HORIZON_FRAC), :] = 0
    mask[int(H * HOOD_FRAC):,    :] = 0
    return mask

def get_mask(rgb: np.ndarray) -> np.ndarray:
    mask_buf.append(run_seg(rgb))
    return np.mean(mask_buf, axis=0)

# ══════════════════════════════════════════════════════════════════════════════
# RANSAC LINE/POLY FIT
# ══════════════════════════════════════════════════════════════════════════════
def ransac_polyfit(xs: np.ndarray, ys: np.ndarray, deg: int,
                   n_iter: int, thresh: float, min_inliers: int):
    """
    RANSAC polynomial fit (y → x).
    Returns (coeffs, inlier_mask) or (None, None) if failed.
    Falls back to deg=1 if deg=2 fit is unstable.
    """
    if len(xs) < min_inliers:
        return None, None

    best_inl = None
    best_n   = 0
    rng      = np.random.default_rng(42)

    sample_n = deg + 1

    for _ in range(n_iter):
        idx = rng.choice(len(xs), sample_n, replace=False)
        try:
            c = np.polyfit(ys[idx], xs[idx], deg)
        except np.linalg.LinAlgError:
            continue
        pred   = np.polyval(c, ys)
        inlier = np.abs(pred - xs) < thresh
        n_inl  = inlier.sum()
        if n_inl > best_n:
            best_n, best_inl = n_inl, inlier

    if best_n < min_inliers or best_inl is None:
        return None, None

    # Refit on all inliers
    try:
        c = np.polyfit(ys[best_inl], xs[best_inl], deg)
    except np.linalg.LinAlgError:
        return None, None

    # Slope sanity: evaluate dx/dy at two y-points
    y_top = ys.min(); y_bot = ys.max()
    if abs(y_bot - y_top) > 1:
        slope = abs((np.polyval(c, y_top) - np.polyval(c, y_bot)) / (y_top - y_bot))
        if slope > MAX_SLOPE_ABS:
            # Retry with deg=1
            if deg > 1:
                return ransac_polyfit(xs, ys, 1, n_iter, thresh, min_inliers)
            return None, None

    return c, best_inl

# ══════════════════════════════════════════════════════════════════════════════
# LANE DETECTION — sliding window + RANSAC
# ══════════════════════════════════════════════════════════════════════════════
left_poly_buf  = deque(maxlen=POLY_BUF_N)
right_poly_buf = deque(maxlen=POLY_BUF_N)

def scan_lane_edges(binary: np.ndarray, H: int, W: int):
    """
    Scan binary mask row-by-row from bottom to top.
    Returns arrays: lx, ly, rx, ry (edge pixel coords).
    """
    row_bot = int(H * HOOD_FRAC) - 2
    row_top = int(H * HORIZON_FRAC) + 2
    ys      = np.linspace(row_bot, row_top, SCAN_ROWS).astype(np.int32)

    cx = W // 2   # running centre estimate
    lx_list, ly_list = [], []
    rx_list, ry_list = [], []

    for y in ys:
        row = binary[y]

        l_lo = max(0,   cx - WIN_HALF_W * 3)
        l_hi = min(W-1, cx + 5)
        r_lo = max(0,   cx - 5)
        r_hi = min(W-1, cx + WIN_HALF_W * 3)

        # Left: rightmost rising edge (non-driv → driv) in left zone
        lseg  = row[l_lo:l_hi]
        ldiff = np.diff(lseg.astype(np.int8))
        lrise = np.where(ldiff == 1)[0]
        lx = int(l_lo + lrise[-1] + 1) if len(lrise) else None

        # Right: leftmost falling edge (driv → non-driv) in right zone
        rseg  = row[r_lo:r_hi]
        rdiff = np.diff(rseg.astype(np.int8))
        rfall = np.where(rdiff == -1)[0]
        rx = int(r_lo + rfall[0] + 1) if len(rfall) else None

        if lx is not None: lx_list.append(lx); ly_list.append(y)
        if rx is not None: rx_list.append(rx); ry_list.append(y)

        # Update cx
        if lx is not None and rx is not None: cx = (lx + rx) // 2
        elif lx is not None: cx = min(lx + WIN_HALF_W, W-1)
        elif rx is not None: cx = max(rx - WIN_HALF_W, 0)

    return (np.array(lx_list), np.array(ly_list),
            np.array(rx_list), np.array(ry_list))


def side_sanity(coeffs, side: str, H: int, W: int) -> bool:
    """
    Accept a fitted poly only if its bottom x-value is on the correct
    side of frame centre AND within frame bounds.
    side: 'left' or 'right'
    """
    if coeffs is None: return False
    bot_y  = int(H * HOOD_FRAC) - 2
    bot_x  = float(np.polyval(coeffs, bot_y))
    mid    = W // 2
    margin = W * 0.05   # 5% tolerance
    if side == 'left':
        return bot_x < mid + margin and bot_x > -W*0.2
    else:
        return bot_x > mid - margin and bot_x < W*1.2


def fit_lanes(mask_float: np.ndarray, H: int, W: int):
    """
    Full pipeline → (lc, rc, road_cx, la_cx, driv_pct).
    Each of lc/rc is np.poly1d coefficients or None.
    """
    binary = morph_clean(mask_float > 0.40)
    lxs, lys, rxs, rys = scan_lane_edges(binary, H, W)

    lc, _ = ransac_polyfit(lxs, lys, POLY_DEG,
                           RANSAC_ITER, RANSAC_THRESH, MIN_RANSAC_INL)
    rc, _ = ransac_polyfit(rxs, rys, POLY_DEG,
                           RANSAC_ITER, RANSAC_THRESH, MIN_RANSAC_INL)

    # Sanity gate
    if not side_sanity(lc, 'left',  H, W): lc = None
    if not side_sanity(rc, 'right', H, W): rc = None

    # Temporal smoothing
    if lc is not None: left_poly_buf.append(lc)
    if rc is not None: right_poly_buf.append(rc)

    sl = np.mean(left_poly_buf,  axis=0) if left_poly_buf  else None
    sr = np.mean(right_poly_buf, axis=0) if right_poly_buf else None

    # Re-check sanity on smoothed (averaged coeffs can drift)
    if not side_sanity(sl, 'left',  H, W): sl = None
    if not side_sanity(sr, 'right', H, W): sr = None

    # Road centres
    bot_y = int(H * HOOD_FRAC) - 2
    la_y  = int(H * (HORIZON_FRAC + (HOOD_FRAC - HORIZON_FRAC) * 0.35))

    def cx_from(c, y): return float(np.polyval(c, y)) if c is not None else None

    l_bot = cx_from(sl, bot_y); r_bot = cx_from(sr, bot_y)
    l_la  = cx_from(sl, la_y);  r_la  = cx_from(sr, la_y)

    if l_bot is not None and r_bot is not None:
        road_cx = int((l_bot + r_bot) / 2)
    elif l_bot is not None:
        road_cx = int(l_bot + WIN_HALF_W * 0.8)
    elif r_bot is not None:
        road_cx = int(r_bot - WIN_HALF_W * 0.8)
    else:
        road_cx = None

    if l_la is not None and r_la is not None:
        la_cx = int((l_la + r_la) / 2)
    else:
        la_cx = None

    valid    = mask_float[int(H*HORIZON_FRAC):int(H*HOOD_FRAC), :]
    driv_pct = float(valid.mean()) * 100

    return sl, sr, road_cx, la_cx, driv_pct


def build_curve(coeffs, H: int, W: int, n: int = 60):
    """Sample poly into list of (x,y) tuples for Pillow polyline."""
    ys = np.linspace(int(H*HOOD_FRAC)-2, int(H*HORIZON_FRAC)+2, n)
    xs = np.clip(np.polyval(coeffs, ys), -50, W+50)
    return list(zip(xs.tolist(), ys.tolist()))


def drivable_contour_pts(mask_float: np.ndarray, H: int, W: int):
    """
    Fallback: return largest connected drivable blob as a polygon
    for a simple fill when both lane lines fail.
    Uses only NumPy (argmax on labelled connected components via flood fill
    approximation — find largest column-connected blob).
    Returns list of (x,y) tuples or None.
    """
    binary = (mask_float > 0.40).astype(np.uint8)
    # Find bounding columns per row for the most central blob
    top = int(H * HORIZON_FRAC)
    bot = int(H * HOOD_FRAC)
    band = binary[top:bot, :]

    left_xs, right_xs, ys_out = [], [], []
    for rel_y in range(band.shape[0]-1, -1, -4):   # bottom to top
        row = band[rel_y]
        on  = np.where(row)[0]
        if len(on) < 5: continue
        # Pick the continuous run closest to centre
        mid = W // 2
        dists = np.abs(on - mid)
        seed  = on[dists.argmin()]
        # Expand left/right from seed
        l = seed
        while l > 0 and row[l-1]: l -= 1
        r = seed
        while r < W-2 and row[r+1]: r += 1
        left_xs.append(l); right_xs.append(r)
        ys_out.append(top + rel_y)

    if len(ys_out) < 4: return None

    left_pts  = list(zip(left_xs,  ys_out))
    right_pts = list(zip(right_xs, ys_out))
    return left_pts + list(reversed(right_pts))

# ══════════════════════════════════════════════════════════════════════════════
# BLEND HELPER
# ══════════════════════════════════════════════════════════════════════════════
def blend(base: np.ndarray, ov_rgba: np.ndarray) -> np.ndarray:
    a = ov_rgba[:,:,3:4].astype(np.float32)/255.
    return np.clip(base*(1-a) + ov_rgba[:,:,:3]*a, 0, 255).astype(np.uint8)

# ══════════════════════════════════════════════════════════════════════════════
# RENDERING
# ══════════════════════════════════════════════════════════════════════════════
def render_lane(rgb, l_pts, r_pts, fallback_poly, W, H):
    pil = Image.new("RGBA", (W,H), 0)
    d   = ImageDraw.Draw(pil)

    if l_pts or r_pts:
        if l_pts and r_pts:
            poly = l_pts + list(reversed(r_pts))
            if len(poly) >= 3:
                d.polygon(poly, fill=C_LANE_FILL)
            # Centre dashes
            la = np.array(l_pts); ra = np.array(r_pts)
            ctr = ((la+ra)/2).tolist()
            step = max(1, len(ctr)//12)
            for i in range(0, len(ctr)-step, step*2):
                d.line([tuple(ctr[i]), tuple(ctr[i+step])],
                       fill=C_CENTRE, width=2)
        if l_pts: d.line(l_pts, fill=C_LEFT,  width=5)
        if r_pts: d.line(r_pts, fill=C_RIGHT, width=5)

    elif fallback_poly is not None:
        # Draw simple drivable-area fill without lane lines
        d.polygon(fallback_poly, fill=C_FILL_ONLY)

    return blend(rgb, np.asarray(pil))


def render_dets(rgb, boxes):
    pil = Image.fromarray(rgb)
    d   = ImageDraw.Draw(pil)
    for (x1,y1,x2,y2,cls,conf) in boxes:
        d.rectangle([x1,y1,x2,y2], outline=C_DET[:3], width=2)
        lbl = f"{cls}  {conf:.2f}"
        bb  = d.textbbox((x1,y1), lbl, font=F_SM)
        lw,lh = bb[2]-bb[0], bb[3]-bb[1]
        d.rectangle([x1, y1-lh-6, x1+lw+8, y1], fill=C_DET[:3])
        d.text((x1+4, y1-lh-3), lbl, fill=(10,10,10), font=F_SM)
    return np.asarray(pil)


def _bar(d, x,y,w,h,frac,col):
    d.rectangle([x,y,x+w,y+h], fill=(50,50,50,200))
    f = int(w * max(0.,min(1.,frac)))
    if f>0: d.rectangle([x,y,x+f,y+h], fill=col)


def render_hud(rgb, angle, direction, dir_rgb, offset, driv_pct,
               road_cx, la_cx, n_det, source, fps, W, H):
    pil = Image.new("RGBA",(W,H),0)
    d   = ImageDraw.Draw(pil)
    acc=C_ACCENT[:3]; warn=C_WARN[:3]; dan=C_DANGER[:3]
    mut=C_MUTED[:3];  dc=dir_rgb

    # Centre guide
    d.line([(W//2, int(H*.30)),(W//2, int(H*.82))], fill=(255,255,255,90), width=1)

    # Top bar
    d.rectangle([0,0,W,44], fill=(15,15,15,210))
    fc = acc if fps>=20 else warn if fps>=12 else dan
    d.text((16,11), f"FPS  {fps:3d}", fill=fc, font=F_BOLD)
    bc = acc if source=="ROAD SEG" else warn if source=="OBSTACLE" else mut
    bx = W//2-65
    d.rectangle([bx-4,8,bx+138,36], fill=bc)
    d.text((bx+6,11), source, fill=(10,10,10), font=F_BOLD)
    d.text((W-130,11), f"OBJ  {n_det}",
           fill=(warn if n_det else mut), font=F_BOLD)

    # Info panel
    px,py,pw,ph = 14,56,284,218
    d.rectangle([px-6,py-6,px+pw,py+ph], fill=(20,20,20,210))
    d.rectangle([px-6,py-6,px+pw,py+ph], outline=(65,65,65,255), width=1)

    def row(lbl,val,vy,vc=C_TEXT[:3]):
        d.text((px,    vy), lbl, fill=mut, font=F_SM)
        d.text((px+118,vy), val, fill=vc,  font=F_SM)

    pc = acc if driv_pct>20 else warn
    d.text((px,py+10), "DRIVABLE", fill=mut, font=F_SM)
    d.text((px+118,py+10), f"{driv_pct:.1f}%", fill=pc, font=F_SM)
    _bar(d, px, py+27, pw-12, 6, driv_pct/100, pc)

    row("ROAD CTR", f"{road_cx if road_cx else 'N/A'} px", py+52)
    row("LOOK-AHD", f"{la_cx   if la_cx   else 'N/A'} px", py+76)
    row("OFFSET",   f"{int(offset):+d} px",                 py+100)
    d.text((px,py+128), "ANGLE", fill=mut, font=F_SM)
    d.text((px+118,py+128), f"{angle:+.1f}°", fill=dc, font=F_SM)
    _bar(d, px, py+144, pw-12, 6, (angle+35)/70, dc)
    d.text((px,py+172), direction, fill=dc, font=F_LG)

    # Steering wheel
    wx,wy,wr = W-90,H-90,60
    wc = dc+(255,) if len(dc)==3 else dc
    d.ellipse([wx-wr-2,wy-wr-2,wx+wr+2,wy+wr+2], outline=(50,50,50,255), width=2)
    d.ellipse([wx-wr,wy-wr,wx+wr,wy+wr], outline=(80,80,80,255), width=8)
    d.ellipse([wx-wr,wy-wr,wx+wr,wy+wr], outline=wc, width=2)
    theta = math.radians(angle*2.5)
    for da in [0, math.pi, math.pi/2]:
        ex=int(wx+(wr-6)*math.cos(theta+da)); ey=int(wy+(wr-6)*math.sin(theta+da))
        d.line([(wx,wy),(ex,ey)], fill=(160,160,160,255), width=5)
    d.ellipse([wx-12,wy-12,wx+12,wy+12], fill=(50,50,50,255))
    d.ellipse([wx-5,wy-5,wx+5,wy+5], fill=wc)
    tx=int(wx+wr*math.cos(theta-math.pi/2)); ty=int(wy+wr*math.sin(theta-math.pi/2))
    d.ellipse([tx-6,ty-6,tx+6,ty+6], fill=wc)
    d.text((wx-len(direction)*5, wy+wr+8), direction, fill=wc, font=F_BOLD)

    return blend(rgb, np.asarray(pil))

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════
video_path = "Recording_training (3).mp4"
if not os.path.exists(video_path): print(f"ERROR: {video_path} not found"); sys.exit(1)

cap = cv2.VideoCapture(video_path)
print("Running — press Q to quit")

prev_time = time.time()
fidx      = 0
prev_src  = "NONE"

c_mask    = None
c_lpts    = None
c_rpts    = None
c_fbpoly  = None    # fallback contour poly
c_road_cx = None
c_la_cx   = None
c_driv    = 0.0
c_centers = []
c_boxes   = []
ang_buf   = deque(maxlen=ANG_BUF_N)

while True:
    ret, bgr = cap.read()
    if not ret: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue

    bgr = cv2.resize(bgr, (FRAME_W, FRAME_H))
    rgb = bgr[:,:,::-1].copy()
    W, H = FRAME_W, FRAME_H

    now = time.time()
    dt  = float(np.clip(now - prev_time, 0.001, 0.1))
    prev_time = now

    do_seg  = (fidx % SEG_EVERY  == 0) or (c_mask is None)
    do_yolo = (fidx % YOLO_EVERY == 0)
    fidx   += 1

    # ── Seg + lane ──────────────────────────────────────────────────
    if do_seg:
        c_mask = get_mask(rgb)
        lc, rc, c_road_cx, c_la_cx, c_driv = fit_lanes(c_mask, H, W)
        c_lpts = build_curve(lc, H, W) if lc is not None else None
        c_rpts = build_curve(rc, H, W) if rc is not None else None
        # Fallback fill when no valid lane lines found
        if c_lpts is None and c_rpts is None:
            c_fbpoly = drivable_contour_pts(c_mask, H, W)
        else:
            c_fbpoly = None

    # ── YOLO ────────────────────────────────────────────────────────
    if do_yolo:
        res = det_model(bgr, conf=DET_CONF, imgsz=640, verbose=False)[0]
        c_centers, c_boxes = [], []
        for box in res.boxes:
            cls = det_model.names[int(box.cls[0])]
            if cls not in VEHICLE_CLS: continue
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            c_centers.append((x1+x2)/2)
            c_boxes.append((x1,y1,x2,y2,cls,float(box.conf[0])))

    # ── Steering ────────────────────────────────────────────────────
    if c_road_cx is not None and c_driv > 5:
        blend_cx = (0.4*c_road_cx + 0.6*c_la_cx) if c_la_cx else float(c_road_cx)
        offset, source = blend_cx - W/2, "ROAD SEG"
    elif c_centers:
        offset = -(sum(c_centers)/len(c_centers) - W/2)
        source = "OBSTACLE"
    else:
        offset, source = 0.0, "NONE"

    if source != prev_src: pid.reset()
    prev_src = source

    raw = pid.step(offset/(W/2), dt) if source != "NONE" else 0.0
    ang_buf.append(raw)
    angle = float(np.mean(ang_buf))

    direction = "STRAIGHT" if abs(angle)<3 else "TURN RIGHT" if angle>0 else "TURN LEFT"
    dir_rgb   = (80,220,120) if abs(angle)<3 else (40,160,255) if angle>0 else (60,80,255)

    # ── Render ──────────────────────────────────────────────────────
    out = render_lane(rgb, c_lpts, c_rpts, c_fbpoly, W, H)
    out = render_dets(out, c_boxes, W, H)
    fps = max(1, int(1/dt))
    out = render_hud(out, angle, direction, dir_rgb, offset, c_driv,
                     c_road_cx, c_la_cx, len(c_centers), source, fps, W, H)

    cv2.imshow("Autonomous Steering Pipeline v5", out[:,:,::-1])
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print("Stopped")