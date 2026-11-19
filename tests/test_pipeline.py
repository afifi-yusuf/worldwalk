"""End-to-end on synthetic panoramas: graph -> plan -> journey -> render."""

import numpy as np
import pytest

from worldwalk.graph import PlanRequest, load_graph, plan_with_unique_panos
from worldwalk.journey import build_journey
from worldwalk.render import METHODS, JourneyRenderer, Options


@pytest.fixture(scope="module")
def journey(synthetic_store):
    g = load_graph("tiny")
    start, end = g.pano_ids[0], g.pano_ids[-1]
    pl = plan_with_unique_panos(g, PlanRequest(start=start, end=end, degrees=900, rot_min=90))
    return build_journey(synthetic_store, g, pl, width=60, lead=120)


def test_graph_is_sane(synthetic_store):
    g = load_graph("tiny")
    assert g.n_edges > 0
    v = g.n_views
    assert np.all(g.src // v != g.dst // v), "edges must connect different panoramas"
    assert np.all((g.quality >= 0) & (g.quality <= 1))


def test_plan_hits_endpoints_and_alternates(synthetic_store, journey):
    segs = journey["segments"]
    g = load_graph("tiny")
    assert segs[0]["pano"] == g.pano_ids[0]
    assert segs[-1]["pano"] == g.pano_ids[-1]
    assert len(journey["transitions"]) == len(segs) - 1
    assert len({s["pano"] for s in segs}) == len(segs), "panoramas should not repeat"


def test_layout_is_continuous(journey):
    """At each transition centre both panoramas sit at their matched yaw."""
    segs, trans = journey["segments"], journey["transitions"]
    centers = [t["center"] for t in trans]
    assert all(b > a for a, b in zip(centers, centers[1:]))
    for i, t in enumerate(trans):
        la = (t["center"] + segs[i]["offset"]) % 360
        lb = (t["center"] + segs[i + 1]["offset"]) % 360
        assert abs(((la - t["yaw_a"]) + 180) % 360 - 180) < 1e-6
        assert abs(((lb - t["yaw_b"]) + 180) % 360 - 180) < 1e-6
    for a, b in zip(trans, trans[1:]):
        assert b["center"] - a["center"] >= (a["width"] + b["width"]) / 2


@pytest.mark.parametrize("method", METHODS)
def test_every_method_renders(journey, method):
    r = JourneyRenderer(journey)
    c = journey["transitions"][0]["center"]
    img = r.render_strip(c - 50, c + 50, ppd=1.5, pitch_lo=-30, pitch_hi=30,
                         opt=Options(method=method, align="flow"))
    assert img.shape == (90, 150, 3)
    assert img.dtype == np.uint8 and img.std() > 1


def test_blend_matches_sources_outside_window(journey):
    """Left of the window we see pano A, right of it pano B (no colour drift with colour off)."""
    from worldwalk.store import load_pano
    from worldwalk.geometry import sample_equirect

    r = JourneyRenderer(journey)
    t = journey["transitions"][0]
    opt = Options(method="cosine", align="similarity", color=False, linear_light=False)
    for side, x, pano, yaw in (("A", -50.0, t["a"], t["yaw_a"]), ("B", 50.0, t["b"], t["yaw_b"])):
        out = r.render_dirs(np.array([[t["center"] + x]]), np.array([[5.0]]), opt)
        ref = sample_equirect(load_pano(pano).astype(np.float32) / 255, np.array([[yaw + x]]), np.array([[5.0]]))
        assert np.abs(out[0, 0] / 255.0 - ref[0, 0]).max() < 0.02, side


def test_view_render(journey):
    r = JourneyRenderer(journey)
    img = r.render_view(journey["transitions"][0]["center"], 0, 90, 64, 40)
    assert img.shape == (40, 64, 3)


def test_gradient_domain_blend_is_identity_on_equal_inputs():
    from worldwalk.render import _poisson_blend, _pyramid_blend

    a = np.random.default_rng(0).random((60, 80, 3))
    x = np.tile(np.linspace(-40, 40, 80), (60, 1))
    assert np.abs(_poisson_blend(a, a, x, 0 * x, 60.0) - a).max() < 1e-9
    assert np.abs(_pyramid_blend(a, a, (x > 0).astype(np.float32), 5) - a).max() < 1e-5
