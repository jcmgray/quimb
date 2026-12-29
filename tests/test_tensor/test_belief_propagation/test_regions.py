import itertools
from collections import Counter

import pytest

from quimb.tensor.belief_propagation import RegionGraph, gen_region_counts
from quimb.tensor.tn3d.core import gen_3d_plaquettes


def inclusion_exclusion(regions):
    # independently count intersections of every nonempty subset
    counts = Counter()
    for n in range(1, len(regions) + 1):
        for group in itertools.combinations(regions, n):
            overlap = frozenset.intersection(*group)
            if overlap:
                counts[overlap] += (-1) ** (n + 1)
    return dict(counts)


@pytest.mark.parametrize(
    "regions",
    [
        (),
        ("xab", "xbc", "xac"),
        ("xab", "xbc", "xac", "yz", "xab"),
        ("xabc", "xabd", "xacd", "xbcd"),
        ("xyzu", "xywv", "xyzw", "xzt", "xk"),
    ],
)
def test_intersection_counts(regions):
    regions = tuple(map(frozenset, regions))
    expected = inclusion_exclusion(regions)
    rg = RegionGraph(regions, autoprune=False)
    rg.check()
    assert rg.isbalanced()
    assert {r: rg.get_count(r) for r in rg.regions} == expected
    assert dict(gen_region_counts(iter(regions), autoprune=False)) == expected
    assert dict(gen_region_counts(reversed(regions))) == {
        r: c for r, c in expected.items() if c
    }


def test_no_autocomplete():
    regions = [frozenset("xa"), frozenset("xb")]
    rg = RegionGraph(regions, autocomplete=False)
    assert not rg.isbalanced()
    assert dict(gen_region_counts(regions, autocomplete=False)) == {
        r: 1 for r in regions
    }
    rg.autocomplete()
    assert rg.isbalanced()
    assert rg.get_count(frozenset("x")) == -1


def test_cube_plaquette_counts():
    # each corner occurs in three faces but no pair meets at just the corner
    faces = gen_3d_plaquettes(3, 3, 3, tiling="full")
    counts = dict(gen_region_counts(faces))
    for site in itertools.product(range(3), repeat=3):
        assert sum(c for r, c in counts.items() if site in r) == 1


def test_prune_preserves_immediate_parents():
    rg = RegionGraph(["xyzu", "xywv", "xyzw", "xzt", "xk"])
    # removing xy must not add xyz -> x alongside xyz -> xz -> x
    assert frozenset("xy") not in rg.regions
    assert rg.get_parents(frozenset("x")) == {
        frozenset("xz"),
        frozenset("xyw"),
        frozenset("xk"),
    }
    rg.check()


def test_prune_preserves_connectivity():
    # the pair intersections balance x but leave xd isolated
    regions = ["xab", "xbc", "xac", "xd", "xa", "xb", "xc"]
    rg = RegionGraph(regions, autocomplete=False)
    assert rg.isbalanced()
    assert not rg.isbalanced(check_connected=True)
    rg.autocomplete()
    rg.autoprune()
    assert rg.isbalanced(check_connected=True)
    assert rg.get_count(frozenset("x")) == 0
    assert frozenset("x") not in dict(gen_region_counts(regions))


def test_multiple_messages_from_one_parent():
    a, b, x, y = map(frozenset, ("axy", "bxy", "x", "y"))
    rg = RegionGraph([a, b, x, y], autocomplete=False)
    assert set(rg.get_coparent_pairs(a)) == {(b, x), (b, y)}
    assert rg.get_message_parts((a, x)) == (a - x, {(b, y)}, set())
