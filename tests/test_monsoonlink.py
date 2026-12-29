from datetime import datetime
from itertools import product
import numpy as np, pytest, torch
from monsoonlink import clouds as C, geometry as G, policy as P, radio as R, table as T
from monsoonlink.network import Upstream


def test_look_angles():
    el, az = G.elevation_azimuth(23.99, 90.38, G.BSAT)
    assert el == pytest.approx(47.4, abs=0.1) and az == pytest.approx(126.5, abs=0.1)
    assert G.elevation_azimuth(0.0, 100.0, 100.0)[0] == pytest.approx(90, abs=1e-3)


def test_pixel_grid_and_projection_are_inverse():
    la, lo = C.pixel_grid()
    r, c = G.pixel(G.ecef(la[::50, ::50], lo[::50, ::50]))
    rr, cc = np.meshgrid(np.arange(1400, 1800, 50), np.arange(400, 800, 50), indexing="ij")
    assert np.abs(r - rr).max() < 1e-6 and np.abs(c - cc).max() < 1e-6


def sky(top_km, depth, where):
    m, h, c = np.zeros((400, 400), "i1"), np.zeros((400, 400), "u1"), np.zeros((400, 400), "u1")
    m[where], h[where], c[where] = 3, int(top_km * 10), int(depth * 10)
    return m, h, c


def test_cloud_blocks_only_where_the_path_crosses_it():
    p = C.PathLoss([23.99], [90.38])
    r, c = np.rint(G.path_pixels(23.99, 90.38, [0.0, 12.0])).astype(int)
    r, c = r - 1400, c - 400
    here = sky(12, 5, (slice(r[0] - 1, r[0] + 2), slice(c[0], c[0] + 1)))
    there = sky(12, 5, (slice(r[1] - 1, r[1] + 2), slice(c[1], c[1] + 1)))
    assert p(*here)[0] == 0 and p(*there)[0] > 25


def test_thin_ice_passes_and_low_cloud_blocks():
    p, all_ = C.PathLoss([23.99], [90.38]), (slice(None), slice(None))
    assert p(*sky(13, 0.5, all_))[0] == pytest.approx(0.5 * 4.343 / np.sin(np.radians(47.4)), rel=0.01)
    assert p(*sky(2, 0.5, all_))[0] == C.MAX_DB


def test_table_rows_and_times():
    for t in (datetime(2020, 6, 1), datetime(2023, 9, 30, 23, 40), datetime(2026, 7, 15, 12, 20)):
        assert T.when(T.row(t)) == t
    assert T.row(datetime(2024, 5, 31, 23, 40)) == -1 and T.row(datetime(2026, 9, 30, 23, 40)) == T.ROWS - 1


def test_rain_model_gives_back_the_monthly_model():
    """One hour of the month after the other must add up to ITU-R P.837-7 for the whole month."""
    from scipy.stats import norm
    rng, r = np.random.default_rng(0), R.monthly_rate(28.5)
    rain = rng.exponential(1.0, 720) * (rng.random(720) < 0.1)
    rain = np.minimum(rain, r)
    p0 = rain.sum() / (720 * r)
    for rate in (5.0, 20.0, 60.0):
        assert R.chance_above(rain, rate).mean() == pytest.approx(p0 * norm.sf((np.log(rate) + 0.7938 - np.log(r)) / 1.26), rel=1e-9)
    assert R.chance_above(0.0, 1.0) == 0 and np.all(np.diff(R.chance_above(np.linspace(0, 60, 50), 16.0)) >= 0)


def test_rain_loss_grows_with_rate_and_frequency():
    r = np.array([1, 5, 20, 60.0])
    a, b = R.loss(r, 12.0, 47.4), R.loss(r, 20.0, 47.4)
    assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0) and np.all(b > a)
    assert R.loss(R.limit_rate(10, 20.0, 47.4), 20.0, 47.4) == pytest.approx(10, abs=0.05)


@pytest.mark.parametrize("links", [1, 2])
def test_oracle_is_the_best_schedule(links):
    rng = np.random.default_rng(1)
    net, s = P.Network(4, links, 0.1), rng.random((5, 4)).round(1)
    best = max(np.nansum(net.service(np.array(c), s)[0]) for c in product(range(len(net.sets)), repeat=5))
    assert net.service(net.oracle(s), s)[0].sum() == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize("links", [1, 2])
def test_plan_with_a_perfect_forecast_reaches_the_oracle(links):
    rng = np.random.default_rng(2)
    n, h = 5, 8
    s = (rng.random((60 + h, n)) < 0.5).astype(float)
    net = P.Network(n, links, 0.1)
    look = np.stack([s[l:60 + l] for l in range(h)], 1)
    a = net.follow(net.plan(lambda cut, on: look[cut], 60), 0)
    assert net.service(a, s[:60])[0].mean() >= net.service(net.oracle(s[:60]), s[:60])[0].mean() - 0.02


def test_two_links_never_serve_less_than_one():
    rng = np.random.default_rng(3)
    s = rng.random((200, 5))
    one, two = P.Network(5, 1), P.Network(5, 2)
    assert two.service(two.oracle(s), s)[0].mean() > one.service(one.oracle(s), s)[0].mean()


def test_radio_fills_only_the_gaps():
    l, r = np.array([1.0, 0.4, 0.0]), np.array([0.9, 0.9, 0.9])
    assert np.allclose(P.connect(l, r, np.ones(3)), [1.0, 0.94, 0.9]) and np.allclose(P.connect(l, r, np.zeros(3)), l)


def test_network_treats_all_places_alike():
    """The answer for a place must not depend on which other places are asked."""
    torch.manual_seed(0)
    net = Upstream(18, 8, 26).eval()
    f, xy, m, t = torch.rand(1, 18, 100, 72), torch.rand(1, 6, 2) - 0.5, torch.rand(1, 2) / 20, torch.rand(1, 6, 26)
    with torch.no_grad():
        assert torch.allclose(net(f, xy, m, t)[:, 2:4], net(f, xy[:, 2:4], m, t[:, 2:4]), atol=1e-5)


def test_low_cloud_blocks_more_of_a_slanted_path():
    s = np.linspace(0, 1, 9)
    up, slant = C.hidden_share(s, 90.0), C.hidden_share(s, 47.4)
    assert up[0] == 0 and abs(up[-1] - 1) < 1e-9 and np.all(np.diff(slant) > 0) and np.all(slant >= up - 1e-9)
    assert abs(up[4] - 0.3125) < 1e-9                       # half covered sky, straight up: s (1 + 3 s) / 4


def test_equal_low_cloud_everywhere_does_not_move_a_single_link():
    g = np.random.default_rng(3)
    s = g.random((200, 8, 5))
    net = P.Network(5, 1)
    a = net.plan(lambda cut, on: s[cut], 200)
    b = net.plan(lambda cut, on: 0.7 * s[cut], 200)
    assert (a == b).all()


def test_booking_the_weakest_slots_is_best():
    from itertools import combinations
    a, q = np.array([0.2, 0.9, 0.5, 0.7, 0.4]), 0.98
    rule = P.connect(a, q, (a < 0.45).astype(float)).sum()
    assert rule >= max(P.connect(a, q, np.isin(np.arange(5), c).astype(float)).sum() for c in combinations(range(5), 2)) - 1e-12
