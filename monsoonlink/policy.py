"""Choice of ground stations, one or two laser links at a time, and booking of the radio backup."""
from itertools import combinations
import numpy as np


class Network:
    """Moves between n sites with one or two laser links. `cost` is the share of a slot that a moving link loses."""

    def __init__(self, n, links=1, cost=0.1):
        self.n, self.links, self.cost = n, links, cost
        self.sets = np.array(list(combinations(range(n), links)))
        m = len(self.sets)
        self.kept, self.which = np.zeros((m, m), int), np.zeros((m, m), int)
        for a, x in enumerate(self.sets):
            for b, y in enumerate(self.sets):
                c = set(x) & set(y)
                self.kept[a, b], self.which[a, b] = len(c), min(c) if c else 0

    def gains(self, s):
        """s: expected service of every site (..., n). Returns the expected service of every move (..., old, new)."""
        c = self.cost
        if self.links == 1:
            return s[..., None, :] * (np.eye(self.n) * c + 1 - c)
        i, j = self.sets.T
        up = 1 - (1 - s[..., i]) * (1 - s[..., j])
        alone = np.where(self.kept == 1, s[..., self.which], 0)
        return np.where(self.kept == 2, up[..., None, :], (1 - c) * up[..., None, :] + c * alone)

    def plan(self, forecast, rows, chunk=100):
        """forecast(slice, sites on duty) -> expected service (rows, slots, n). Returns a table (rows, old) -> new."""
        out = np.empty((rows, len(self.sets)), int)
        for a in range(0, rows, chunk):
            cut = slice(a, min(a + chunk, rows))
            for o, on in enumerate(self.sets):
                s = forecast(cut, on)
                v = 0.0
                for l in range(s.shape[1] - 1, 0, -1):
                    v = (self.gains(s[:, l]) + np.expand_dims(v, -2) if l < s.shape[1] - 1 else self.gains(s[:, l])).max(-1)
                q = self.first(s[:, 0], o) + v
                q[:, o] += 1e-6                       # no move without a reason
                out[cut, o] = q.argmax(-1)
        return out

    def first(self, s, o):
        c = self.cost
        if self.links == 1:
            g = (1 - c) * s
            g[:, o] = s[:, o]
            return g
        i, j = self.sets.T
        up = 1 - (1 - s[:, i]) * (1 - s[:, j])
        alone = np.where(self.kept[o] == 1, s[:, self.which[o]], 0)
        return np.where(self.kept[o] == 2, up, (1 - c) * up + c * alone)

    def follow(self, table, start=0):
        a, out = start, np.empty(len(table), int)
        for t in range(len(table)):
            a = table[t, a]
            out[t] = a
        return out

    def oracle(self, s):
        """Best schedule when the whole future is known. s: (rows, n), nan counts as no service."""
        s = np.nan_to_num(s)
        v, arg = np.zeros(len(self.sets)), np.empty((len(s), len(self.sets)), int)
        for t in range(len(s) - 1, -1, -1):
            q = self.gains(s[t]) + v + 1e-9 * np.eye(len(self.sets))
            arg[t] = q.argmax(-1)
            v = q.max(-1)
        return self.follow(arg, int(v.argmax()))

    def service(self, choice, s):
        """Served share of every slot (nan where the sky was not observed) and links moved."""
        prev, t = np.concatenate([choice[:1], choice[:-1]]), np.arange(len(choice))
        c = self.cost
        if self.links == 1:
            return s[t, choice] * np.where(choice != prev, 1 - c, 1.0), (choice != prev).astype(int)
        i, j = self.sets[choice].T
        up, k = 1 - (1 - s[t, i]) * (1 - s[t, j]), self.kept[prev, choice]
        alone = np.where(k == 1, s[t, self.which[prev, choice]], 0)
        return np.where(k == 2, up, (1 - c) * up + c * alone), 2 - k


def connect(laser, radio, booked):
    """Share of a slot with a connection when the radio fills the gaps of the laser."""
    return laser + (1 - laser) * booked * radio
