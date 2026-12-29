"""All result figures of the report and the README, drawn from the files in results/."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np, pandas as pd
from monsoonlink import policy as P, table as T
from summarize import NAMES, load

INK, SOFT, HAIR = "#1b2430", "#5b6a7b", "#dde3ea"
LASER, RADIO, NONE, BLUE, MUTE = "#d97706", "#0f9d8a", "#c8324a", "#4361c2", "#a9b5c2"
MAIN = "mix"
for f in fm.findSystemFonts():
    if "/inter/Inter-" in f.replace("\\", "/"):
        fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.titlesize": 11, "axes.titleweight": "semibold",
                     "axes.titlelocation": "left", "axes.titlepad": 12, "savefig.dpi": 260, "savefig.facecolor": "white", "axes.grid": False, "legend.frameon": True, "legend.edgecolor": "none", "legend.framealpha": 1.0, "legend.facecolor": "white", "lines.solid_capstyle": "round"})


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=HAIR, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"figures/{name}.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def low_cloud():
    d = json.load(open("results/low_cloud.json"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), width_ratios=[1.12, 1], gridspec_kw=dict(wspace=0.42))
    a = ax[0]
    rows = [("clear", "Free, no cloud loss"), ("thin ice", "Free, thin ice cloud"), ("blocked", "Blocked")]
    for i, (k, n) in enumerate(rows):
        q = d["mean low cloud"][k]
        a.barh(-i, 100 * q["mean"], height=0.42, color=BLUE if k != "blocked" else MUTE)
        a.plot([100 * q["low"], 100 * q["high"]], [-i, -i], color=INK, lw=1.4)
        for v in q["years"].values():
            a.plot(100 * v, -i - 0.33, "o", ms=4.5, color=SOFT, mec="white", mew=0.7)
        a.text(100 * q["high"] + 1.2, -i, f"{100 * q['mean']:.0f}%", va="center", fontweight="semibold")
    a.set_yticks([0, -1, -2], [n for _, n in rows], color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 50), a.set_ylim(-2.6, 0.5), a.set_xlabel("Sky covered by low cloud, seen from the ground (%)")
    a.set_title("(a) What observers see when the satellite says:")
    a.spines["left"].set_visible(False), grid(a, "x")
    a = ax[1]
    t = pd.DataFrame(d["test"])
    names = ["constant", "satellite", "+ weather model", "+ last ground report", "+ habit of the town"]
    lab = ["Same value\neverywhere", "Satellite,\nclock", "+ weather\nmodel", "+ last\nground report", "+ mean of\nthe town"]
    for unseen, c, n in ((False, BLUE, "new monsoon, known towns"), (True, LASER, "new monsoon and new towns")):
        v = [t[(t.model == m) & (t.unseen_towns == unseen)].rmse.mean() * 100 for m in names]
        a.plot(range(5), v, "-o", color=c, lw=2, ms=7, mec="white", mew=1.3, label=n)
    a.set_xticks(range(5), lab, fontsize=8.2), a.set_ylabel("Typical error (% of the sky)"), a.set_ylim(0, 16)
    a.legend(loc="lower left"), a.set_title("(b) Can the hidden cloud be predicted?"), grid(a)
    save(fig, "low_cloud")


def methods():
    d = pd.read_csv("results/summary.csv")
    order = [k for k in NAMES if k in set(d.key)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, links in zip(ax, (1, 2)):
        q = d[d.links == links].set_index("key")
        for i, k in enumerate(order):
            r = q.loc[k]
            y = -i
            a.plot([100 * r.true, 100 * r.sat], [y, y], color=HAIR, lw=5, zorder=1)
            a.plot(100 * r.sat, y, "o", ms=9, mfc="white", mec=BLUE, mew=2, zorder=3)
            a.plot(100 * r.true, y, "o", ms=9, color=LASER, zorder=4)
            a.plot([100 * r.true_lo, 100 * r.true_hi], [y, y], color=INK, lw=1.5, zorder=5)
            if k in ("fixed", MAIN, "perfect"):
                a.text(100 * r.true, y + 0.36, f"{100 * r.true:.0f}", ha="center", fontsize=9, fontweight="semibold")
                a.text(100 * r.sat, y + 0.36, f"{100 * r.sat:.0f}", ha="center", fontsize=9, color=SOFT)
        a.axhspan(-order.index(MAIN) - 0.45, -order.index(MAIN) + 0.62, color="#fdf3e2", zorder=0)
        a.set_title(f"({'ab'[links - 1]}) {['One laser link', 'Two laser links'][links - 1]}")
        a.set_xlim(20, 100), a.set_ylim(-len(order) + 0.4, 0.8), a.set_xlabel("Monsoon time with a working laser (%)"), grid(a, "x")
        a.spines["left"].set_visible(False), a.tick_params(axis="y", length=0)
    ax[0].set_yticks([-i for i in range(len(order))], [NAMES[k] for k in order], color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", ms=9, mfc="white", mec=BLUE, mew=2), plt.Line2D([], [], marker="o", ls="", ms=9, color=LASER, mec="white")]
    fig.legend(h, ["as the satellite sees it", "with hidden low cloud"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    save(fig, "methods")


def years():
    r = load()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for a, (v, n) in zip(ax, (("fixed", "Two fixed sites and radio"), (MAIN, "Our planner and radio"))):
        for i, (y, o) in enumerate(r.items()):
            s = o[f"{v}_2_true"]
            l, c = 100 * np.nanmean(s), 100 * np.nanmean(P.connect(s, o["radio"], 1.0))
            a.bar(i, l, 0.56, color=LASER), a.bar(i, c - l - 0.6, 0.56, bottom=l + 0.6, color=RADIO)
            a.text(i, l - 4.5, f"{l:.0f}", ha="center", color="white", fontweight="semibold")
            a.text(i, l + (c - l) / 2, f"{c - l:.0f}", ha="center", va="center", color="white", fontweight="semibold")
        a.set_xticks(range(len(r)), r.keys(), color=INK), a.set_title(f"({'ab'[v != 'fixed']}) {n}"), a.set_ylim(0, 104), grid(a)
        a.tick_params(axis="x", length=0)
    ax[0].set_ylabel("Share of the monsoon (%)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (LASER, RADIO)], ["laser at 10 Gbit/s", "radio at 1 Gbit/s"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    save(fig, "years")


def booking():
    d, t = pd.read_csv("results/booking.csv"), pd.read_csv("results/radio_time.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(wspace=0.25))
    a = ax[0]
    kinds = [("fixed, no forecast", MUTE, "fixed sites, no forecast"), ("fixed, our forecast", BLUE, "fixed sites, our forecast"), (MAIN, LASER, "planned sites, our forecast")]
    for i, (k, c, n) in enumerate(kinds):
        q = t[(t.links == 2) & (t.method == k)].sort_values("goal")
        x = np.arange(len(q)) + (i - 1) * 0.27
        a.bar(x, 100 * q.booked, 0.245, color=c, label=n)
        for u, v in zip(x, q.booked):
            a.text(u, 100 * v + 1.5, f"{100 * v:.0f}", ha="center", fontsize=9, fontweight="semibold" if k == MAIN else "regular")
    a.set_xticks(range(3), [f"{100 * g:.0f}%" for g in sorted(t.goal.unique())], color=INK), a.tick_params(axis="x", length=0)
    a.set_ylim(0, 128), a.set_yticks(range(0, 101, 20)), a.set_xlabel("Connection that must be reached, two laser links"), a.set_ylabel("Radio booked (% of the time)")
    a.set_title("(a) Radio time that a target needs"), a.legend(loc="upper left", fontsize=9), grid(a)
    a = ax[1]
    a.plot([50, 100], [50, 100], color=SOFT, lw=1.5, ls=(0, (6, 4)))
    for kind, c, n in (("expect_sat", BLUE, "trusts the satellite"), ("expect", LASER, "corrects for hidden low cloud")):
        q = d[(d.links == 2) & (d.operator == kind)].sort_values("promised")
        a.plot(100 * q.promised, 100 * q.delivered, color=c, lw=2.4, label=n)
    a.plot([], [], color=SOFT, lw=1.5, ls=(0, (6, 4)), label="promise kept exactly")
    a.set_xlim(75, 100), a.set_ylim(70, 101), a.set_xlabel("Connection the operator promises (%)"), a.set_ylabel("Connection delivered (%)"), a.set_title("(b) Does the promise hold?"), a.legend(loc="lower right"), grid(a)
    save(fig, "booking")


def skill():
    d = pd.read_csv("results/skill.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(wspace=0.27))
    a = ax[0]
    col = {"last": MUTE, "motion": SOFT, "trees": BLUE, "net": RADIO, "mix": LASER}
    for k, c in col.items():
        q = d[(d.method == k) & (d.year == 0)].sort_values("lead")
        if len(q):
            a.plot(q.lead, q.brier, "-o", color=c, lw=2, ms=6, mec="white", mew=1, label=NAMES[k])
    a.set_xlabel("Minutes after the newest image"), a.set_ylabel("Forecast error (Brier score)"), a.set_title("(a) Error of the forecast"), a.set_ylim(0.075, 0.232), a.legend(fontsize=9, loc="lower right"), grid(a), a.set_xticks(range(40, 181, 20))
    a = ax[1]
    c = pd.read_csv("results/calibration.csv")
    a.plot([0, 100], [0, 100], color=SOFT, lw=1.5, ls=(0, (6, 4)))
    a.plot(100 * c.said, 100 * c.happened, "-o", color=LASER, lw=2, ms=7, mec="white", mew=1.2)
    a.set_xlabel("Forecast chance of a blocked path (%)"), a.set_ylabel("How often it was blocked (%)"), a.set_title("(b) Can the chance be taken at face value?"), grid(a), a.set_xlim(0, 100), a.set_ylim(0, 100)
    save(fig, "skill")


def sites():
    import rasterio
    s = pd.read_csv("results/site_facts.csv")
    r = load()
    n = np.zeros(len(s))
    for o in r.values():
        n[o["sites"]] += 1
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=[1, 0.95], gridspec_kw=dict(wspace=0.3))
    a = ax[0]
    with rasterio.open("work/maps/data/BGD/jrc_floods/floodMapGL_rp100y__BGD.tif") as f:
        z, b = f.read(1).astype(float), f.bounds
    with rasterio.open("work/maps/data/BGD/aqueduct_flood/inuncoast_historical_wtsub_hist_rp0100_0__BGD.tif") as f:
        zc, bc = f.read(1).astype(float), f.bounds
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("w", ["#dbe6f6", "#8fb0de", "#4a74b4"])
    from matplotlib.path import Path
    land = [np.array(q) for q in json.load(open("data/bangladesh.json"))]
    clip = Path(np.concatenate(land), np.concatenate([[Path.MOVETO] + [Path.LINETO] * (len(q) - 2) + [Path.CLOSEPOLY] for q in land]))
    for v, e in ((z, b), (zc, bc)):
        im = a.imshow(np.where((v > 0.3) & (v < 100), np.minimum(v, 5), np.nan), extent=(e.left, e.right, e.bottom, e.top), cmap=cm, vmin=0, vmax=5, interpolation="nearest", aspect=1 / np.cos(np.radians(23.7)))
        im.set_clip_path(clip, a.transData)
    for q in land:
        a.plot(q[:, 0], q[:, 1], color=INK, lw=0.9)
    for i in range(len(s)):
        k = n[i]
        if not s.candidate[i]:
            a.plot(s.lon[i], s.lat[i], "x", ms=5.5, color=NONE, mew=1.6)
        else:
            a.plot(s.lon[i], s.lat[i], "o", ms=5 + 1.05 * k, color=LASER if k else "white", mec=INK if not k else "white", mew=1.1)
        if k >= 3:
            left = s.town[i] in ("Dinajpur", "Tetulia", "Jashore", "Satkhira", "Saidpur", "Bogura")
            a.annotate(s.town[i], (s.lon[i], s.lat[i]), (-9 if left else 9, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9, fontweight="semibold",
                       path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.6, foreground="white")])
    a.set_xlim(87.35, 93.05), a.set_ylim(20.55, 26.75), a.axis("off"), a.set_title("(a) Where a site can stand")
    h = [plt.Line2D([], [], marker="o", ls="", ms=10, color=LASER, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK), plt.Line2D([], [], marker="x", ls="", ms=6, color=NONE, mew=1.6), plt.Rectangle((0, 0), 1, 1, color="#8fb0de")]
    a.legend(h, ["chosen (larger: in more years)", "suitable, not chosen", "ruled out by the test", "100-year flood"], loc="upper left", bbox_to_anchor=(-0.06, 0.0), ncol=2, fontsize=8.8, columnspacing=1.2, handletextpad=0.5)
    a = ax[1]
    d = pd.read_csv("results/stress.csv")
    q = d[(d.kind == "sites") | (d.kind == "base")].copy()
    q["n"] = [8 if k == "base" else int(l) for k, l in zip(q.kind, q.label)]
    q = q.sort_values("n")
    ends = {}
    for links, ls in ((2, "-"), (1, "--")):
        a.plot(q.n, 100 * q[f"perfect_{links}"], ls, color=MUTE, lw=2)
        a.plot(q.n, 100 * q[f"{MAIN}_{links}"], ls, color=LASER, lw=2.4, marker="o", ms=6, mec="white", mew=1)
        a.text(12.25, 100 * q[f"{MAIN}_{links}"].iloc[-1], ["", "one link", "two links"][links], va="center", fontsize=9)
        a.text(12.25, 100 * q[f"perfect_{links}"].iloc[-1], "perfect\nforesight", va="center", fontsize=9, color=SOFT)
    a.set_xlim(2, 13.8), a.set_xticks([2, 4, 6, 8, 10, 12]), a.set_xlabel("Number of sites"), a.set_ylabel("Monsoon time with a working laser (%)"), a.set_title("(b) How many sites are worth building"), grid(a)
    save(fig, "sites")


def stress():
    d = pd.read_csv("results/stress.csv")
    base = d[d.kind == "base"].iloc[0]
    groups = [("low cloud", "Hidden low cloud", ["none", "half", "full cover"]), ("margin", "Ice cloud loss the laser can carry", ["1.0 dB", "3.0 dB", "10.0 dB", "15.0 dB"]),
              ("delay", "Age of the image at the slot", ["60 min", "80 min"]), ("move", "Time lost by a move", ["0 min", "5 min", "10 min"]), ("sites", "Number of sites", ["4", "6", "10", "12"])]
    fig, a = plt.subplots(figsize=(9.2, 5.4))
    y, yt, yl = 0, [], []
    ref = 100 * base[f"{MAIN}_2"]
    a.axvline(ref, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    usual = {"low cloud": "as measured", "margin": "6 dB", "delay": "40 min", "move": "2 min", "sites": "8"}
    for k, name, labels in groups:
        a.text(37.2, y + 0.05, f"{name}", ha="right", va="center", fontweight="semibold", fontsize=9.6)
        a.text(38.2, y + 0.05, f"(usual: {usual[k]})", va="center", fontsize=8.8, color=SOFT)
        y -= 0.85
        for l in labels:
            v = 100 * d[(d.kind == k) & (d.label == l)][f"{MAIN}_2"].iloc[0]
            a.barh(y, v - ref, left=ref, height=0.55, color=LASER if v > ref else BLUE)
            a.text(v + (0.6 if v > ref else -0.6), y, f"{v:.0f}", va="center", ha="left" if v > ref else "right", fontsize=9.2)
            a.text(37.2, y, l.replace(".0 dB", " dB").replace("full cover", "blocks like its cover"), va="center", ha="right", fontsize=9.2, color=INK)
            y -= 0.72
        y -= 0.4
    a.text(ref, 0.75, f"usual case {ref:.0f}%", ha="center", fontsize=9.2, color=SOFT)
    a.set_yticks([]), a.spines["left"].set_visible(False), a.set_xlim(38, 100), a.set_ylim(y + 0.4, 0.6), a.set_xlabel("Monsoon time with a working laser, two links (%)"), grid(a, "x")
    save(fig, "stress")


if __name__ == "__main__":
    for f in (low_cloud, methods, years, booking, skill, sites, stress):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
            print(f.__name__)
