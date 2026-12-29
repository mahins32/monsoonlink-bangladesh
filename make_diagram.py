"""Draw figures/system_model.drawio (editable) and figures/system_model.png from real data."""
import base64, io, json, subprocess, sys
from datetime import datetime
import numpy as np
from PIL import Image
from monsoonlink import fields as FI, policy as P, table as T
from monsoonlink.drawing import Board
from make_demo import BOX, SIZE, veil

INK, SOFT, HAIR, LASER, RADIO, NONE, BLUE, LAND = "#1b2430", "#5b6a7b", "#d3dbe4", "#d97706", "#0f9d8a", "#c8324a", "#4361c2", "#24384d"
WHEN = datetime(2025, 7, 5, 6, 0)
MAIN = sys.argv[1] if len(sys.argv) > 1 else "mix"


def png(rgba):
    f = io.BytesIO()
    Image.fromarray(rgba).save(f, "PNG", optimize=True)
    return base64.b64encode(f.getvalue()).decode()


def panel(b, x, y, w, h, tag, title):
    b.rect(x, y, w, h, "#ffffff", HAIR, 1.2, 10)
    b.text(x + 16, y + 22, f"<b>{tag}</b>  {title}", 15.5, INK)


def satellite(b, x, y, color, s=1.0):
    for k in (-1, 1):
        b.rect(x + k * 19 * s - 10 * s, y - 6 * s, 20 * s, 12 * s, color, "#ffffff", 0.8)
    b.rect(x - 7 * s, y - 9 * s, 14 * s, 18 * s, LAND, "#ffffff", 0.8, 2)


def puff(b, x, y, s, color, edge):
    for dx, dy, r in ((-16, 3, 10), (-5, -5, 13), (9, -2, 12), (20, 4, 8)):
        b.oval(x + dx * s, y + dy * s, r * s, None, color, "none")
    b.rect(x - 25 * s, y + 3 * s, 52 * s, 10 * s, color, "none", 0, 5 * s)


def outline(border, X, Y):
    return [[(X(p[0]), Y(p[1])) for p in r] for r in border]


def main():
    W, H = 1120, 1046
    b = Board(W, H, "#f5f7fa")
    o = np.load(f"results/runs/{WHEN.year}.npz")
    k = T.row(WHEN)
    i = int(np.flatnonzero(o["k"] + T.AGE == k)[0])
    sites = o["sites"]
    net = P.Network(len(sites), 2)
    on = net.sets[o[f"{MAIN}_2_set"][i]]
    z = np.load("work/towns.npz")["db"][k][sites]
    border = json.load(open("data/bangladesh.json"))

    # (a) map
    panel(b, 16, 16, 420, 560, "(a)", "Eight sites, two laser links, one radio")
    mx, my, mh = 32, 54, 482
    sc = mh / (BOX[3] - BOX[2])
    kx = np.cos(np.radians(23.6)) * sc
    X, Y = (lambda l: mx + (l - BOX[0]) * kx), (lambda a: my + (BOX[3] - a) * sc)
    for r in outline(border, X, Y):
        b.polygon(r, "#e3eadf", "none")
    v = np.clip(veil(WHEN.replace(hour=0))[k], 0, 1)
    pic = np.zeros((SIZE[1], SIZE[0], 4), "u1")
    pic[..., :3] = (122, 142, 166)
    pic[..., 3] = np.rint(np.clip(v * 0.78, 0, 1) * 255) // 12 * 12
    b.image(mx, my, (BOX[1] - BOX[0]) * kx, mh, png(pic), True)
    for r in outline(border, X, Y):
        b.polygon(r, "none", LAND, 1.4)
    sx, sy = 392, 322
    gx, gy = X(90.38), Y(23.99)
    b.line([(gx, gy), (sx - 14, sy + 4)], RADIO, 2, "6,4", True)
    for s in on:
        x, y = X(T.LON[sites[s]]), Y(T.LAT[sites[s]])
        b.line([(x, y), (sx - 14, sy - 4)], LASER, 8, None, False, 0.18)
        b.line([(x, y), (sx - 14, sy - 4)], LASER, 2.4, None, True)
    satellite(b, sx, sy, BLUE, 1.0)
    b.text(sx + 24, sy + 24, "satellite\n119.1° E", 12.5, INK, "end", halo=True)
    left = {"Jashore", "Satkhira", "Dinajpur", "Tetulia", "Saidpur", "Madaripur", "Bogura", "Rajshahi", "Rangamati"}
    for n, s in enumerate(sites):
        x, y, free = X(T.LON[s]), Y(T.LAT[s]), z[n] <= T.MARGIN
        b.oval(x, y, 7 if n in on else 5.5, None, "#2f9e5b" if free else NONE, LASER if n in on else "#ffffff", 3 if n in on else 1.5)
        sgn = -1 if T.NAMES[s] in left else 1
        b.text(x + sgn * 12, y, T.NAMES[s], 13, INK, "end" if sgn < 0 else "start", n in on, halo=True)
    b.rect(gx - 5, gy - 5, 10, 10, RADIO, "#ffffff", 1.5)
    b.text(gx + 10, gy - 9, "Gazipur radio", 13, INK, halo=True)
    for q, (c, s) in enumerate((("#2f9e5b", "path free from space"), (NONE, "path blocked"), ("#8b9db4", "cloud on the path"))):
        yy = 486 + 18 * q
        b.oval(44, yy, 5, None, c) if q < 2 else b.rect(38, yy - 5, 12, 10, c)
        b.text(56, yy, s, 12.5, SOFT, halo=True)
    loc = WHEN.hour + 6
    b.text(410, 522, f"{WHEN.day} {WHEN:%B %Y}, {loc}:00", 12.5, SOFT, "end", halo=True)

    # (b) what the satellite misses
    panel(b, 452, 16, 652, 300, "(b)", "Low cloud hides under thin ice cloud")
    g = 276
    b.rect(470, g, 616, 22, "#dfe6da", "none")
    b.line([(470, g), (1086, g)], LAND, 1.5)
    for y, s in ((g - 178, "12 km"), (g - 34, "1 km")):
        b.text(486, y, s, 12, SOFT)
        b.line([(526, y), (548, y)], HAIR, 1.2)
    b.oval(772, g - 178, 208, 15, "#c9d6ea", "#9db3d3", 1, 0.85)
    puff(b, 760, g - 44, 1.25, "#8d9bad", "none")
    puff(b, 560, g - 62, 0.8, "#aab5c3", "none")
    puff(b, 1010, g - 40, 0.8, "#aab5c3", "none")
    ang = np.radians(47.4)
    x0 = 722
    P0, P1 = (x0, g - 6), (x0 + 200, g - 6 - 200 * np.tan(ang))
    xc = x0 + 34 / np.tan(ang)
    b.line([(x0 + 34 / np.tan(ang) + 8, g - 48), (P1[0], P1[1])], LASER, 2.4, "7,5", True)
    b.line([P0, (xc, g - 40)], LASER, 2.8)
    b.polygon([(x0 - 12, g), (x0 + 12, g), (x0, g - 15)], LAND, "none")
    b.text(x0, g + 11, "laser site", 12.5, INK, "middle")
    b.line([(1084, g - 212), (946, g - 190)], BLUE, 2.2, None, True)
    b.text(1080, g - 138, "Himawari sees thin ice\nand calls the path free", 13, INK, "end", halo=False)
    b.oval(600, g - 21, 4.5, None, INK)
    b.line([(600, g - 16), (600, g - 7)], INK, 2.4)
    b.line([(600, g - 7), (595, g)], INK, 2)
    b.line([(600, g - 7), (605, g)], INK, 2)
    b.line([(608, g - 24), (716, g - 46)], RADIO, 2, "5,4", True)
    b.text(600, g + 11, "weather observer", 12.5, INK, "middle")
    b.text(540, g - 122, "A person on the ground still sees\nlow water cloud, which stops the beam", 13, INK)
    b.text(818, g - 88, "laser path, 47°", 13, INK)

    # (c) timeline
    panel(b, 452, 332, 652, 244, "(c)", "What is known when a slot is planned")
    tx = lambda m: 492 + m * 9.35
    y0 = 482
    b.line([(tx(-2), y0), (tx(63), y0)], INK, 1.6, None, True)
    for m in range(0, 61, 10):
        b.line([(tx(m), y0 - 4), (tx(m), y0 + 4)], INK, 1.4)
        b.text(tx(m), y0 + 18, f"06:{m:02d}" if m < 60 else "07:00", 12.5, SOFT, "middle")
    b.rect(tx(0), y0 - 44, tx(22) - tx(0), 30, "#e8edfb", BLUE, 1.4, 6)
    b.text(tx(11), y0 - 29, "image taken and processed", 13, INK, "middle")
    b.rect(tx(30), y0 - 44, tx(50) - tx(30), 30, "#fdf0dc", LASER, 1.4, 6)
    b.text(tx(40), y0 - 29, "planned slot", 13, INK, "middle")
    b.line([(tx(25), y0 - 78), (tx(25), y0 - 6)], INK, 2, None, True)
    b.text(tx(25), y0 - 92, "decision: sites and radio", 13.5, INK, "middle", True)
    b.line([(tx(20), y0 + 62), (tx(20), y0 + 32)], "#2f9e5b", 2, None, True)
    b.text(tx(20), y0 + 74, "own links seen live", 13, INK, "middle")
    b.line([(tx(40), y0 + 50), (tx(63), y0 + 50)], BLUE, 2, None, True)
    b.text(tx(51.5), y0 + 68, "forecast reaches 3 hours", 13, INK, "middle")

    # (d) chain
    panel(b, 16, 592, 1088, 190, "(d)", "From an image to a connection, every 20 minutes")
    boxes = [("Path model", "follows the slanted beam\nthrough cloud top height\nand ice cloud depth\n<b>loss above 6 dB: blocked</b>", "#e8edfb", BLUE),
             ("Upstream network", "reads the maps at the site\nand where its next\nclouds come from\n<b>chance blocked, 8 slots</b>", "#e8edfb", BLUE),
             ("Low cloud correction", "ground reports tell how\nmuch of a free path is\nlost to hidden cloud\n<b>expected laser service</b>", "#e2f3ea", "#2f9e5b"),
             ("Site planner", "weighs service over\n8 slots against 2 minutes\nfor every move\n<b>two sites for the slot</b>", "#fdf0dc", LASER),
             ("Radio booking", "books 20 GHz radio when\nthe laser is expected to\nfall short\n<b>rain sets what it carries</b>", "#dff3f0", RADIO)]
    bw, gap, x = 194, 22, 30
    for n, (t, s, f, c) in enumerate(boxes):
        b.rect(x, 632, bw, 134, f, c, 1.5, 10)
        b.text(x + bw / 2, 652, t, 14.5, INK, "middle", True)
        b.text(x + bw / 2, 682, s, 13, INK, "middle")
        if n < 4:
            b.line([(x + bw + 2, 699), (x + bw + gap - 2, 699)], INK, 2, None, True)
        x += bw + gap

    # (e) looking upstream
    panel(b, 16, 798, 1088, 232, "(e)", "How the network looks upstream")
    d = np.load("work/blocked.npy", mmap_mode="r")
    mot = np.load("work/motion.npy")[k - 2]
    s0 = sites[on[0]]
    r, c = FI.cell(T.LAT[s0], T.LON[s0])
    px = 176
    hw, hh = 34, 56                                         # half window in pixels: about 280 km each way
    def view(q):
        m = np.unpackbits(d[q], axis=-1).reshape(400, 400)[int(r) - hh:int(r) + hh, int(c) - hw:int(c) + hw].astype("f4")
        a = np.zeros(m.shape + (4,), "u1")
        a[..., :3] = np.where(m[..., None] > 0, (150, 166, 187), (238, 242, 247))
        a[..., 3] = 255
        return png(a)
    for n in range(4):
        x, y = 34 + 15 * n, 838 + 6 * n
        b.image(x, y, 150, 150, view(k - 2 - (3 - n)))
        b.rect(x, y, 150, 150, "none", "#ffffff" if n < 3 else LAND, 1.4)
    b.text(132, 1018, "last four images", 13, INK, "middle")
    b.line([(238, 930), (262, 930)], INK, 2, None, True)
    b.rect(268, 852, 148, 152, "#e8edfb", BLUE, 1.5, 10)
    b.text(342, 874, "Feature maps", 14.5, INK, "middle", True)
    for n, (w, col) in enumerate(((92, "#b9c6ee"), (70, "#93a6e2"), (50, "#6d86d4"), (34, BLUE))):
        b.rect(342 - w / 2, 894 + 25 * n, w, 19, col, "none", 0, 3)
    b.line([(420, 930), (444, 930)], INK, 2, None, True)
    # view with upstream points
    vx, vy, vs = 452, 838, 172
    b.image(vx, vy, vs, vs, view(k - 2))
    b.rect(vx, vy, vs, vs, "none", LAND, 1.4)
    cx, cy = vx + vs / 2, vy + vs / 2
    step = np.array([mot[1] * 4 / (2 * hw), mot[0] * 4 / (2 * hh)]) * vs
    pts = [(cx - step[0] * l, cy - step[1] * l) for l in T.LEADS]
    b.line([pts[-1], (cx, cy)], LASER, 1.6, None, True)
    for q in pts:
        b.oval(q[0], q[1], 4.2, None, LASER, "#ffffff", 1.2)
    b.oval(cx, cy, 6.5, None, "#2f9e5b", "#ffffff", 1.8)
    b.text(vx + vs + 16, 852, T.NAMES[s0], 13.5, INK, "start", True)
    b.oval(vx + vs + 22, 879, 5.5, None, "#2f9e5b")
    b.text(vx + vs + 36, 879, "the site itself", 13, INK)
    b.oval(vx + vs + 22, 903, 4.5, None, LASER)
    b.text(vx + vs + 36, 903, "where the cloud of each\nplanned slot is now", 13, INK)
    b.text(vx + vs + 16, 948, "The motion is measured from\ntwo images. The network may\nbend each point a little.", 13, SOFT)
    b.line([(838, 930), (862, 930)], INK, 2, None, True)
    # real forecast bars
    b.text(872, 852, "Chance of a blocked path", 13.5, INK, "start", True)
    f = np.load(f"work/pred_{'net' if MAIN == 'mix' else MAIN}_{WHEN.year}.npz")
    p = f["p"][1][np.flatnonzero(f["k"] == k - 2)[0], :, s0].astype(float)
    bx, by, bh = 884, 986, 108
    b.line([(bx - 6, by), (bx + 202, by)], SOFT, 1.2)
    b.line([(bx - 6, by - bh), (bx + 202, by - bh)], HAIR, 1)
    b.text(bx + 206, by - bh - 9, "100%", 12, SOFT, "end")
    for n, q in enumerate(p):
        h = max(bh * q, 1.5)
        b.rect(round(bx + n * 25, 1), round(by - h, 1), 18, round(h, 1), LASER, "none", 0, 2)
    b.text(bx + 9, by + 13, "40", 12, SOFT, "middle")
    b.text(bx + 7 * 25 + 9, by + 13, "180", 12, SOFT, "middle")
    b.text(bx + 98, by + 13, "minutes ahead", 12, SOFT, "middle")
    b.save("figures/system_model")
    subprocess.run(["google-chrome", "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2.4", f"--window-size={W},{H}",
                    "--screenshot=figures/system_model.png", "figures/system_model.svg"], check=True, capture_output=True)


if __name__ == "__main__":
    main()
