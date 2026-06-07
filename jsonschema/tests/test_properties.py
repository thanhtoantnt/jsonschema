"""Property-based tests using Hypothesis."""
from math import nan
from urllib.parse import urlsplit

from hypothesis import given, settings, example
from hypothesis import strategies as st

from jsonschema._utils import equal, uniq, URIDict, format_as_index


# --- Strategies ---

# JSON-compatible scalars (excluding NaN, which has special handling)
json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(),
)

# Recursive JSON values (limited depth to stay fast)
json_values = st.recursive(
    json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(), children, max_size=5),
    ),
    max_leaves=10,
)


# --- equal() properties ---

class TestEqualProperties:
    @given(json_values)
    @example(True)
    @example(1)
    @example([])
    @example({})
    def test_reflexive(self, x):
        """equal(x, x) is always True."""
        assert equal(x, x)

    @given(json_values, json_values)
    def test_symmetric(self, x, y):
        """equal(x, y) == equal(y, x)."""
        assert equal(x, y) == equal(y, x)

    @given(json_values, json_values, json_values)
    def test_transitive(self, x, y, z):
        """If equal(x,y) and equal(y,z), then equal(x,z)."""
        if equal(x, y) and equal(y, z):
            assert equal(x, z)

    @given(st.integers(), st.booleans())
    @example(1, True)
    @example(0, False)
    def test_bool_not_equal_to_int(self, n, b):
        """Booleans and integers are never equal, even when Python says True==1."""
        assert not equal(n, b)
        assert not equal(b, n)


# --- uniq() properties ---

class TestUniqProperties:
    @given(st.lists(json_scalars.filter(lambda x: x == x), max_size=10))
    @example([])
    @example([1])
    @example([1, 2, 3])
    def test_deduplicated_list_is_uniq(self, xs):
        """A list with all duplicates removed is always uniq."""
        # Build a deduplicated version using equal-semantics
        seen = []
        for x in xs:
            if not any(equal(x, s) for s in seen):
                seen.append(x)
        assert uniq(seen)

    @given(json_values)
    def test_single_element_is_uniq(self, x):
        """A single-element list is always unique."""
        assert uniq([x])

    @given(st.lists(json_scalars, min_size=2, max_size=2).filter(
        lambda xs: not equal(xs[0], xs[1])
    ))
    def test_two_unequal_elements_are_uniq(self, pair):
        """Two elements that are not equal according to equal() are uniq."""
        assert uniq(pair)

    @given(json_values)
    def test_duplicated_element_not_uniq(self, x):
        """[x, x] is never uniq (unless x is NaN, handled separately)."""
        if x != x:  # NaN
            return
        assert not uniq([x, x])

    def test_bool_int_are_uniq(self):
        """True and 1, False and 0 are treated as distinct values."""
        assert uniq([True, 1])
        assert uniq([False, 0])


# --- URIDict.normalize() properties ---

class TestURIDictNormalize:
    def setup_method(self):
        self.d = URIDict()

    @given(st.from_regex(r"https?://[a-z]{1,20}(\.[a-z]{1,10}){0,2}(/[a-z]{0,10})*", fullmatch=True))
    def test_normalize_idempotent(self, uri):
        """Normalizing a URI twice gives the same result as normalizing once."""
        once = self.d.normalize(uri)
        twice = self.d.normalize(once)
        assert once == twice

    @given(
        st.from_regex(r"https?://[a-z]{1,20}(\.[a-z]{1,10}){0,2}(/[a-z]{0,10})*", fullmatch=True),
        st.text(max_size=20),
    )
    def test_setget_roundtrip(self, uri, value):
        """Value stored under a URI can be retrieved under any equivalent normalized form."""
        self.d[uri] = value
        assert self.d[uri] == value
        # Retrieving with the already-normalized key also works
        assert self.d[self.d.normalize(uri)] == value


# --- format_as_index() properties ---

class TestFormatAsIndex:
    @given(st.text(), st.lists(st.one_of(st.integers(), st.text()), max_size=10))
    @example("instance", [])
    @example("instance", [0])
    @example("root", [1, "foo", 2])
    def test_contains_container(self, container, indices):
        """Output always starts with the container name."""
        result = format_as_index(container, indices)
        assert result.startswith(container)

    @given(st.text(), st.lists(st.one_of(st.integers(), st.text()), min_size=1, max_size=5))
    def test_each_index_repr_appears_in_output(self, container, indices):
        """repr() of each index value appears somewhere in the output."""
        result = format_as_index(container, indices)
        for index in indices:
            assert repr(index) in result

    @given(st.text())
    def test_empty_indices_returns_container(self, container):
        """No indices returns the container unchanged."""
        assert format_as_index(container, []) == container
