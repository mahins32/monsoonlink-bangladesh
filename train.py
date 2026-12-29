"""Train the nowcast with one monsoon left out.   python train.py --leave 2021"""
import argparse, copy, json, time
import numpy as np, torch, torch.nn.functional as F
from monsoonlink import fields as FI, table as T
from monsoonlink.network import Upstream

LEAD = np.array(T.LEADS)
CH, CW = FI.R1 - FI.R0, FI.C1 - FI.C0
BOX = (20.7, 26.55, 88.05, 92.65)                         # places for training: the country and its edges


class Data:
    def __init__(self, folder="work"):
        self.blocked, self.top, self.thin = (np.load(f"{folder}/{v}.npy", mmap_mode="r") for v in ("blocked", "top", "thin"))
        z = np.load(f"{folder}/towns.npz")
        self.seen = z["seen"]
        self.x = np.where(np.isnan(z["db"]), np.nan, z["db"] > T.MARGIN).astype("f4")
        self.src, self.age = FI.newest(self.seen)
        self.motion = np.load(f"{folder}/motion.npy")            # coarse cells per step (row, column)
        self.weather = FI.Weather(folder)
        self.town_rc = np.stack(FI.cell(T.LAT, T.LON), -1)

    def times(self, years):
        k = np.arange(T.ROWS)
        return k[np.isin(T.year_of(k), years) & self.seen[self.src] & (self.age <= 2) & (k % T.SEASON >= 5) & (k % T.SEASON < T.SEASON - T.LEADS[-1])]

    def field(self, k):
        out = np.empty((len(k), 18, CH, CW), "f4")
        for n, q in enumerate(k):
            s = self.src[q - np.arange(4)]
            for l in range(4):
                b = np.unpackbits(self.blocked[s[l]], axis=-1).reshape(100, 4, 100, 4)[FI.R0:FI.R1, :, FI.C0:FI.C1]
                if l < 2:
                    c = b.reshape(CH, 2, 2, CW, 2, 2).mean((2, 5), dtype="f4").transpose(1, 3, 0, 2).reshape(4, CH, CW)
                    out[n, 4 * l:4 * l + 4] = c
                else:
                    out[n, 6 + l] = b.mean((1, 3), dtype="f4")
                out[n, 10 + l] = self.top[s[l], FI.R0:FI.R1, FI.C0:FI.C1]
                out[n, 14 + l] = self.thin[s[l], FI.R0:FI.R1, FI.C0:FI.C1]
        out[:, 10:] /= 255
        return out

    def state(self, k, rc):
        """Blocked (1) or free (0) at pixel places rc (batch, points, 2) for the rows k, nan when there was no image."""
        r, c = np.rint(rc[..., 0]).astype(int), np.rint(rc[..., 1]).astype(int)
        out = np.empty(r.shape, "f4")
        for n, q in enumerate(k):
            row = self.blocked[q]
            out[n] = (row[r[n], c[n] >> 3] >> (7 - (c[n] & 7))) & 1 if self.seen[q] else np.nan
        return out

    @staticmethod
    def xy(rc):
        """Pixel places to [-1, 1] in the cropped coarse map, (x, y)."""
        r, c = (rc[..., 0] + 0.5) / 4 - FI.R0, (rc[..., 1] + 0.5) / 4 - FI.C0
        return np.stack([2 * c / CW - 1, 2 * r / CH - 1], -1).astype("f4")

    def tab(self, k, rc, lat, lon, now, known):
        """now: (batch, points, 4) states in the last four images. known: (batch, points, 2) live state of the own link."""
        B, P = rc.shape[:2]
        w = np.stack([self.weather.at([q], la, lo)[0] for q, la, lo in zip(k, lat, lon)])
        miss = np.isnan(w[..., :1])
        clock = np.broadcast_to(T.clock(k)[:, None], (B, P, 6))
        m = np.broadcast_to(self.motion[k][:, None] / 3, (B, P, 2))
        place = np.stack([(lat - 23.6) / 3, (lon - 90.4) / 2.5], -1)
        return np.concatenate([np.nan_to_num(now, nan=1.0), known, np.nan_to_num(w, nan=0.6), miss, clock, m, place], -1).astype("f4")

    def shift(self, k):
        m = self.motion[k]
        return np.stack([2 * m[:, 1] / CW, 2 * m[:, 0] / CH], -1).astype("f4")


TAB = 4 + 2 + 9 + 1 + 6 + 2 + 2


def sample(d, k, rng, points):
    """One training batch: random places in the country, with the live state of some of them."""
    B = len(k)
    lat, lon = rng.uniform(BOX[0], BOX[1], (B, points)), rng.uniform(BOX[2], BOX[3], (B, points))
    rc = np.stack(FI.cell(lat, lon), -1)
    now = np.stack([d.state(d.src[k - l], rc) for l in range(4)], -1)
    live = d.state(k + 1, rc)
    show = (rng.random((B, points)) < 0.4) & ~np.isnan(live)
    known = np.stack([np.where(show, np.nan_to_num(live) - 0.5, 0), show], -1)
    y = np.stack([d.state(k + l, rc) for l in T.LEADS], -1)
    return [torch.from_numpy(a) for a in (d.field(k), d.xy(rc), d.shift(k), d.tab(k, rc, lat, lon, now, known))], torch.from_numpy(y)


def towns(net, d, k, batch=64):
    """Chance of a blocked path at every town: (2, rows, slots, towns), without and with the live state of the own link."""
    net.eval()
    out = np.empty((2, len(k), len(LEAD), len(T.TOWNS)), "f4")
    rc = d.town_rc
    with torch.no_grad():
        for i in range(0, len(k), batch):
            q = k[i:i + batch]
            B = len(q)
            rcb, la, lo = np.broadcast_to(rc, (B,) + rc.shape), np.broadcast_to(T.LAT, (B, len(rc))), np.broadcast_to(T.LON, (B, len(rc)))
            now = np.stack([d.x[d.src[q - l]] for l in range(4)], -1)
            live = d.x[q + 1]
            see = ~np.isnan(live)
            f = torch.from_numpy(d.field(q))
            maps, xy, m = net.maps(f), torch.from_numpy(d.xy(rcb)), torch.from_numpy(d.shift(q))
            t = d.tab(q, rcb, la, lo, now, np.zeros((B, len(rc), 2)))
            for use in (0, 1):
                if use:
                    t = t.copy()
                    t[..., 4], t[..., 5] = np.where(see, np.nan_to_num(live) - 0.5, 0), see
                out[use, i:i + B] = torch.sigmoid(net.points(f, maps, xy, m, torch.from_numpy(t))).numpy().transpose(0, 2, 1)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--leave", type=int, required=True)
    a.add_argument("--epochs", type=int, default=6)
    a.add_argument("--stride", type=int, default=3, help="use every n-th image in an epoch, with a new start in each epoch")
    a.add_argument("--batch", type=int, default=48)
    a.add_argument("--points", type=int, default=64)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--width", type=int, default=20)
    a.add_argument("--no-look", action="store_true", help="ablation: do not read the maps upstream")
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--name", default="")
    a.add_argument("--limit", type=int, default=0)
    a = a.parse_args()
    torch.set_num_threads(a.threads), torch.manual_seed(a.leave)
    rng = np.random.default_rng(a.leave)
    d = Data()
    years = [y for y in T.YEARS if y != a.leave]
    tr, te = d.times(years), d.times([a.leave])
    net = Upstream(18, a.width, TAB, look=not a.no_look).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net)
    per = len(tr) // a.stride // a.batch if not a.limit else a.limit
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=per * a.epochs, pct_start=0.2)
    name = f"{a.leave}{a.name}"
    print(name, sum(p.numel() for p in net.parameters()), "weights,", len(tr), "training rows,", per, "batches per epoch", flush=True)
    log, t0, step = [], time.time(), 0
    for e in range(a.epochs):
        net.train()
        order, run = rng.permutation(tr[(e * 2) % a.stride::a.stride]), 0.0
        for b in range(per):
            (f, xy, m, t), y = sample(d, np.sort(order[b * a.batch:(b + 1) * a.batch]), rng, a.points)
            z = net(f.to(memory_format=torch.channels_last), xy, m, t)
            ok = ~torch.isnan(y)
            loss = F.binary_cross_entropy_with_logits(z[ok], y[ok])
            opt.zero_grad(), loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(), sched.step()
            step += 1
            w = min(0.995, (step + 1) / (step + 20))
            with torch.no_grad():
                for u, v in zip(ema.state_dict().values(), net.state_dict().values()):
                    u.lerp_(v, 1 - w) if u.is_floating_point() else u.copy_(v)
            run += float(loss.detach())
            if b % 25 == 24:
                print(f"  {e} {b + 1}/{per} {run / (b + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        q = te[::29]
        p, y = towns(ema, d, q)[0], np.stack([d.x[q + l] for l in T.LEADS], 1)
        log.append(dict(epoch=e + 1, loss=round(run / per, 4), left_out_brier=round(float(np.nanmean((p - y) ** 2)), 4), seconds=round(time.time() - t0)))
        print(log[-1], flush=True)
    torch.save({"state": ema.state_dict(), "args": vars(a), "log": log}, f"results/net_{name}.pt")
    np.savez_compressed(f"work/pred_net_{name}.npz", k=te, p=towns(ema, d, te).astype("f2"))
    print("done", name, round(time.time() - t0), "s", flush=True)
