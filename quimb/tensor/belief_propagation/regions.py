"""Region graph functionality - for GBP and cluster expansions."""

import functools
import itertools


def _gen_intersections(regions):
    """Generate nonempty intersections of any number of regions."""
    seen = set()
    lookup = {}
    for r in regions:
        if r in seen:
            continue
        seen.add(r)

        # the previous regions are already closed under intersection
        overlaps = set()
        for node in r:
            others = lookup.setdefault(node, [])
            overlaps.update(others)
            others.append(r)

        # index new intersections too, so later regions can intersect them
        for other in overlaps:
            sub = r & other
            if sub not in seen:
                seen.add(sub)
                for node in sub:
                    lookup[node].append(sub)
                yield sub


def cached_region_property(name):
    """Decorator for caching information about regions."""

    def wrapper(meth):
        @functools.wraps(meth)
        def getter(self, region):
            try:
                return self.info[region][name]
            except KeyError:
                region_info = self.info.setdefault(region, {})
                region_info[name] = value = meth(self, region)
                return value

        return getter

    return wrapper


class RegionGraph:
    """A graph of regions, where each region is a set of nodes. For generalized
    belief propagation or cluster expansion methods.

    Parameters
    ----------
    regions : Iterable[Sequence[Hashable]]
        Generating regions.
    autocomplete : bool, optional
        Add all nonempty intersections so each node has total count 1.
    autoprune : bool, optional
        Remove zero-count regions unless they are needed to enforce
        consistency between their parents.
    """

    def __init__(
        self,
        regions=(),
        autocomplete=True,
        autoprune=True,
    ):
        regions = tuple(map(frozenset, regions))

        if not regions:
            self.base_nodes = frozenset()
        else:
            self.base_nodes = frozenset.intersection(*regions)

        self.lookup = {}
        self.parents = {}
        self.children = {}
        self.info = {}

        for region in regions:
            self.add_region(region)
        if autocomplete:
            self.autocomplete()
        if autoprune:
            self.autoprune()

    def reset_info(self):
        """Remove all cached region properties."""
        self.info.clear()

    @property
    def regions(self):
        """Return a tuple of all regions in the graph."""
        return tuple(self.children)

    def get_maximal_regions(self):
        """Get all maximal regions, i.e. those with no parents."""
        return {r for r in self.regions if not self.parents[r]}

    def get_minimal_regions(self):
        """Get all minimal regions, i.e. those with no children."""
        return {r for r in self.regions if not self.children[r]}

    def get_overlapping(self, region):
        """Get all regions that intersect with the given region."""
        region = frozenset(region)

        if self.base_nodes:
            # all regions are overlapping
            return {
                other_region
                for other_region in self.regions
                if other_region != region
            }
        else:
            return {
                other_region
                for node in region
                for other_region in self.lookup[node]
                if other_region != region
            }

    def add_region(self, region):
        """Add a new region and update parent-child relationships.

        Parameters
        ----------
        region : Sequence[Hashable]
            The new region to add.
        """
        region = frozenset(region)

        if region in self.parents:
            # already added
            return

        # populate data structures
        self.parents[region] = set()
        self.children[region] = set()
        for node in region:
            # collect regions that contain nodes for fast neighbor lookup
            self.lookup.setdefault(node, set()).add(region)

        # add parent-child relationships
        for other in self.get_overlapping(region):
            if region.issubset(other):
                self.parents[region].add(other)
                self.children[other].add(region)
            elif other.issubset(region):
                self.children[region].add(other)
                self.parents[other].add(region)

        # prune redundant parents and children
        children = sorted(self.children[region], key=len)
        for i, c in enumerate(children):
            if any(c.issubset(cc) for cc in children[i + 1 :]):
                # child is a subset of larger child -> remove
                self.children[region].remove(c)
                self.parents[c].remove(region)

        parents = sorted(self.parents[region], key=len, reverse=True)
        for i, p in enumerate(parents):
            if any(p.issuperset(pp) for pp in parents[i + 1 :]):
                # parent is a superset of smaller parent -> remove
                self.parents[region].remove(p)
                self.children[p].remove(region)

            for c in self.children[region]:
                if p.issuperset(c):
                    # parent is a superset of child -> ensure no link
                    self.parents[c].discard(p)
                    self.children[p].discard(c)

        self.reset_info()

    def remove_region(self, region):
        """Remove a region and update parent-child relationships."""
        # remove from lookup
        for node in region:
            self.lookup[node].remove(region)

        # reconnect only immediate parents and children, since another
        # path between them may still exist
        parents = self.parents.pop(region)
        children = self.children.pop(region)
        for c in children:
            self.parents[c].remove(region)
        for p in parents:
            self.children[p].remove(region)
            for c in children:
                if not any(c < other for other in self.children[p]):
                    self.children[p].add(c)
                    self.parents[c].add(p)

        self.reset_info()

    def autocomplete(self):
        """Add all missing nonempty intersections of regions."""
        for r in _gen_intersections(self.regions):
            self.add_region(r)

    def _is_connected(self, regions):
        """Check connectivity using only edges within ``regions``."""
        remaining = set(regions)
        if len(remaining) < 2:
            return True
        queue = [remaining.pop()]
        while queue and remaining:
            r = queue.pop()
            for neighbors in (self.parents[r], self.children[r]):
                found = remaining.intersection(neighbors)
                remaining.difference_update(found)
                queue.extend(found)
        return not remaining

    def autoprune(self):
        """Remove zero-count regions with connected ancestors. Paths through
        strict supersets already enforce agreement on the whole region.
        """
        # decide before removing anything, while the ancestor cache is valid
        redundant = [
            r
            for r in self.regions
            if self.get_count(r) == 0
            and self._is_connected(self.get_ancestors(r))
        ]
        for r in redundant:
            self.remove_region(r)

    def autoextend(self, regions=None):
        """Extend this region graph upwards by adding in all pairwise unions of
        regions. If regions is specified, take this as one set of pairs.
        """
        if regions is None:
            regions = self.regions

        neighbors = {}
        for r in regions:
            for other in self.get_overlapping(r):
                neighbors.setdefault(r, []).append(other)

        for r, others in neighbors.items():
            for other in others:
                self.add_region(r | other)

    def get_parents(self, region):
        """Get the immediate strict supersets of ``region``."""
        return self.parents[region]

    def get_children(self, region):
        """Get all regions that are contained by the given region, but are not
        contained by any other descendents of the given region.
        """
        return self.children[region]

    @cached_region_property("ancestors")
    def get_ancestors(self, region):
        """Get all regions that contain the given region, not just direct
        parents.
        """
        seen = set()
        queue = [region]
        while queue:
            r = queue.pop()
            for rp in self.parents[r]:
                if rp not in seen:
                    seen.add(rp)
                    queue.append(rp)
        return seen

    @cached_region_property("maximal_ancestors")
    def get_maximal_ancestors(self, region):
        """Get all maximal regions (top level regions not contained in any
        other region) that contain the given region.
        """
        return {r for r in self.get_ancestors(region) if not self.parents[r]}

    @cached_region_property("descendents")
    def get_descendents(self, region):
        """Get all regions that are contained by the given region, not just
        direct children.
        """
        seen = set()
        queue = [region]
        while queue:
            r = queue.pop()
            for rc in self.children[r]:
                if rc not in seen:
                    seen.add(rc)
                    queue.append(rc)
        return seen

    @cached_region_property("coparent_pairs")
    def get_coparent_pairs(self, region):
        """Get all message edges entering the region or its descendants
        from outside that set (Yedidia et al., 2005, Eq. 113). A parent
        can send separate messages to several descendants.
        """
        interior = {region, *self.get_descendents(region)}
        return [
            (p, r)
            for r in interior
            for p in self.parents[r]
            if p not in interior
        ]

    @cached_region_property("count")
    def get_count(self, region):
        """Get the count of the given region, i.e. the correct weighting to
        apply when summing over all regions to avoid overcounting.
        """
        return 1 - sum(self.get_count(a) for a in self.get_ancestors(region))

    def get_total_count(self):
        """Get the total count of all regions. For a region graph to be
        'totally balanced', this should equal 1.
        """
        return sum(map(self.get_count, self.regions))

    @cached_region_property("level")
    def get_level(self, region):
        """Get the level of the given region, i.e. the distance to an ancestor
        with no parents.
        """
        if not self.parents[region]:
            return 0
        else:
            return min(self.get_level(p) for p in self.get_parents(region)) - 1

    @cached_region_property("message_parts")
    def get_message_parts(self, pair):
        """Get the factors and messages for a parent-to-child GBP update
        (Yedidia et al., 2005, Eq. 114).

        Parameters
        ----------
        pair : tuple[Region, Region]
            The (source, target) pair of parent and child regions.

        Returns
        -------
        factors : Region
            The difference of `source` and `target`, which will include the
            factors to appear in the numerator of the update equation.
        pairs_mul : set[(Region, Region)]
            The messages that appear in the numerator of the update equation,
            after cancelling out those that appear in the denominator.
        pairs_div : set[(Region, Region)]
            The messages that appear in the denominator of the update equation,
            after cancelling out those that appear in the numerator.
        """
        source, target = pair
        factors = source - target

        # we want to cancel out messages that appear in both of:
        # the messages that go into the belief of region `source`
        source_pairs = set(self.get_coparent_pairs(source))
        # the messages that go into the belief of region `target`
        target_pairs = set(self.get_coparent_pairs(target))
        # the current message to be updated by defn appears directly in the
        # update numerator, but also target belief region, so can be cancelled
        target_pairs.remove((source, target))

        pairs_mul = source_pairs - target_pairs
        pairs_div = target_pairs - source_pairs

        return factors, pairs_mul, pairs_div

    def isbalanced(self, *, check_connected=False) -> bool:
        """Check that each node has total count 1.

        Parameters
        ----------
        check_connected : bool, optional
            Also require the regions containing each node to be connected.
        """
        for regions in self.lookup.values():
            if not regions:
                continue
            if sum(map(self.get_count, regions)) != 1:
                return False
            if check_connected and not self._is_connected(regions):
                return False
        return True

    def istotallybalanced(self) -> bool:
        """Check if the region graph is totally balanced, i.e. the total count
        of all regions is 1.
        """
        return self.get_total_count() == 1

    def check(self):
        """Run some basic consistency checks on the region graph."""
        for r, rps in self.parents.items():
            for rp in rps:
                assert r.issubset(rp)
                assert r in self.get_children(rp)

        for r in self.regions:
            for rd in self.get_descendents(r):
                assert r.issuperset(rd)
                assert r in self.get_ancestors(rd)

            for ra in self.get_ancestors(r):
                assert r.issubset(ra)
                assert r in self.get_descendents(ra)

            rps = self.get_parents(r)
            for rpa, rpb in itertools.combinations(rps, 2):
                assert not rpa.issubset(rpb)
                assert not rpb.issubset(rpa)

            rcs = self.get_children(r)
            for rca, rcb in itertools.combinations(rcs, 2):
                assert not rca.issubset(rcb)
                assert not rcb.issubset(rca)

    def draw(self, pos=None, scale=1.0, radius=0.1, **drawing_opts):
        from quimb.schematic import Drawing, hash_to_color

        if pos is None:
            pos = {node: node for node in self.lookup}

        def get_draw_pos(coo):
            return tuple(scale * s for s in pos[coo])

        sizes = {len(r) for r in self.regions}
        levelmap = {s: i for i, s in enumerate(sorted(sizes))}
        centers = {}

        d = Drawing(**drawing_opts)
        for region in sorted(self.regions, key=len, reverse=True):
            # level = self.get_level(region)
            # level = len(region)
            level = levelmap[len(region)]

            coos = [(*get_draw_pos(coo), 2.0 * level) for coo in region]

            average_coo = tuple(map(sum, zip(*coos)))
            centers[region] = tuple(c / len(coos) for c in average_coo)

            d.patch_around(
                coos,
                radius=radius,
                # edgecolor=hash_to_color(str(region)),
                facecolor=hash_to_color(str(region)),
                alpha=1 / 3,
                linestyle="",
                linewidth=3,
            )

        for region in self.regions:
            for child in self.get_children(region):
                d.line(
                    centers[region],
                    centers[child],
                    linewidth=0.5,
                    linestyle="-",
                    color=(0.5, 0.5, 0.5),
                    alpha=0.5,
                    arrowhead={},
                )

        return d.fig, d.ax

    def __repr__(self):
        return (
            f"<RegionGraph(regions={len(self.regions)}, "
            f"total_count={self.get_total_count()})>"
        )


def trie_add(trie, region):
    """Add a region to a trie data structure. This will create a nested
    dictionary structure where each node in the region corresponds to a
    key in the dictionary. The final leaf node will have a special key
    "__leaf__" that contains the original region.
    """
    try:
        canonical_ordered = sorted(region)
    except TypeError:
        canonical_ordered = sorted(region, key=repr)

    t = trie
    for node in canonical_ordered:
        t = t.setdefault(node, {})
    t["__leaf__"] = region


def trie_gen_subsets(trie, region):
    """Given a trie of regions, lazily generate all strict subsets
    (descendants) of the given region.
    """
    regionset = set(region)
    queue = [trie]
    while queue:
        t = queue.pop()
        rsub = t.get("__leaf__", None)
        if rsub is not None and rsub != region:
            yield rsub
        queue.extend(t for node, t in t.items() if node in regionset)


def gen_region_counts(regions, autocomplete=True, autoprune=True):
    """Generate regions and their counts using a trie to find subsets
    without constructing the full region graph.

    Parameters
    ----------
    regions : Iterable[Sequence[Hashable]]
        Generating regions.
    autocomplete : bool, optional
        Add all nonempty intersections of the generating regions.
    autoprune : bool, optional
        Whether to automatically remove all regions with a count of zero.
        Default is True.

    Yields
    ------
    region : frozenset
        The region for which the count is being calculated.
    count : int
        The count of the region, which is the correct weighting to apply when
        summing over all regions to avoid overcounting.
    """
    # remove redundant nodes that appear in all regions
    # (we just re-add these when yielding)
    regions = tuple(map(frozenset, regions))

    if not regions:
        return

    base_region = frozenset.intersection(*regions)
    if base_region:
        regions = tuple(r - base_region for r in regions)

    counts = dict.fromkeys(regions, 0)
    if autocomplete:
        # after stripping the common nodes, the intersection of all the
        # regions is represented by the empty set
        if base_region:
            counts[frozenset()] = 0
        for r in _gen_intersections(regions):
            counts[r] = 0

    trie = {}
    for r in counts:
        trie_add(trie, r)

    # by ordering by size, we ensure visiting all ancestors first
    for ri in sorted(counts, key=len, reverse=True):
        # finalize current level (1 - count of all ancestors)
        ci = 1 - counts[ri]
        if ci == 0 and autoprune:
            # redundant node, contributes no more
            continue

        yield ri | base_region, ci

        for rj in trie_gen_subsets(trie, ri):
            counts[rj] += ci
