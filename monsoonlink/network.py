"""Nowcast network that looks upstream.

A cloud that will cover a station in one hour is somewhere else now. The network therefore reads its
feature maps at two places: at the station, and at the point from which the measured cloud motion
arrives. It may correct that point, separately for every planned slot. All stations share the same
weights, so it can be trained on random places in the country and used for any site.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .table import LEADS


def block(a, b, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, dil, dil, bias=False), nn.BatchNorm2d(b), nn.SiLU())


def read(maps, xy):
    """maps: list of (batch, channel, h, w). xy: (batch, points, 2) in [-1, 1]. Returns (batch, points, all channels)."""
    g = xy[:, :, None]
    return torch.cat([F.grid_sample(m, g, padding_mode="border", align_corners=False)[..., 0] for m in maps], 1).transpose(1, 2)


class Upstream(nn.Module):
    def __init__(self, channels=18, width=20, tab=23, hidden=128, look=True):
        super().__init__()
        w = width
        self.a = nn.Sequential(block(channels, w), block(w, w))
        self.b = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.c = nn.Sequential(block(2 * w, 3 * w, 2), block(3 * w, 3 * w))
        self.d = nn.Sequential(block(3 * w, 4 * w, 2), block(4 * w, 4 * w, 1, 2))
        self.look = look
        self.lead = nn.Embedding(len(LEADS), 16)
        self.site = nn.Sequential(nn.Linear(10 * w + tab, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, 96), nn.SiLU())
        self.bend = nn.Linear(96 + 16, 2)
        nn.init.zeros_(self.bend.weight), nn.init.zeros_(self.bend.bias)
        self.head = nn.Sequential(nn.Linear(96 + 16 + (10 * w + channels) * look, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))
        self.register_buffer("steps", torch.tensor(LEADS, dtype=torch.float32))

    def maps(self, field):
        a = self.a(field)
        b = self.b(a)
        c = self.c(b)
        return [a, b, c, self.d(c)]

    def points(self, field, maps, xy, motion, tab):
        """xy: (batch, points, 2). motion: (batch, 2) shift of the clouds per step in the same units. tab: (batch, points, features)."""
        B, P, L = len(xy), xy.shape[1], len(self.steps)
        s = self.site(torch.cat([read(maps, xy), tab], -1))
        s = s[:, :, None].expand(B, P, L, 96)
        e = self.lead.weight[None, None].expand(B, P, L, 16)
        h = torch.cat([s, e], -1)
        if self.look:
            up = xy[:, :, None] - motion[:, None, None] * self.steps[None, None, :, None] + 0.5 * torch.tanh(self.bend(h))
            f = read(maps + [field], up.reshape(B, P * L, 2)).view(B, P, L, -1)
            h = torch.cat([h, f], -1)
        return self.head(h)[..., 0]                              # (batch, points, slots): logit of a blocked path

    def forward(self, field, xy, motion, tab):
        return self.points(field, self.maps(field), xy, motion, tab)
