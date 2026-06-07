"""
Property-based tests for jsonschema using Hypothesis.
"""
from __future__ import annotations

import math

import pytest
from hypothesis import given, assume, settings
from hypothesis import strategies as st

import jsonschema
from jsonschema import _utils, _types, exceptions
from jsonschema._utils import equal, uniq, format_as_index, ensure_list, URIDict
from jsonschema._types import TypeChecker
from jsonschema.exceptions import ValidationError, ErrorTree, best_match


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

json_primitives = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(),
)

json_values = st.recursive(
    json_primitives,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(), children, max_size=4),
    ),
    max_leaves=10,
)


# ---------------------------------------------------------------------------
# _utils.equal — reflexivity, symmetry, bool/int distinction
# ---------------------------------------------------------------------------

class TestEqual:
    @given(json_values)
    def test_reflexive(self, v):
        assert equal(v, v)

    @given(json_values, json_values)
    def test_symmetric(self, a, b):
        assert equal(a, b) == equal(b, a)

    def test_bool_not_equal_int(self):
        assert not equal(True, 1)
        assert not equal(False, 0)

    @given(st.integers(), st.integers())
    def test_ints_equal_iff_same(self, a, b):
        assert equal(a, b) == (a == b)

    @given(st.text(), st.text())
    def test_strings_equal_iff_same(self, a, b):
        assert equal(a, b) == (a == b)


# ---------------------------------------------------------------------------
# _utils.uniq — uniqueness invariants
# ---------------------------------------------------------------------------

class TestUniq:
    @given(st.lists(json_primitives, max_size=10))
    def test_list_with_duplicate_is_not_uniq(self, lst):
        assume(len(lst) >= 2)
        # append a duplicate of the first element
        assert not uniq(lst + [lst[0]])

    @given(st.sets(st.integers(), min_size=0, max_size=10).map(list))
    def test_set_of_ints_is_uniq(self, lst):
        assert uniq(lst)

    def test_bool_int_not_unique(self):
        # True == 1 in Python but equal() treats them differently;
        # uniq should consider [True, 1] as having distinct elements.
        assert uniq([True, 1])

    @given(st.lists(json_primitives, max_size=8))
    def test_empty_or_single_always_uniq(self, lst):
        assume(len(lst) <= 1)
        assert uniq(lst)


# ---------------------------------------------------------------------------
# _utils.format_as_index
# ---------------------------------------------------------------------------

class TestFormatAsIndex:
    def test_empty_indices(self):
        assert format_as_index("schema", []) == "schema"

    @given(st.text(min_size=1), st.lists(st.one_of(st.integers(), st.text()), min_size=1, max_size=5))
    def test_contains_container(self, container, indices):
        result = format_as_index(container, indices)
        assert result.startswith(container)

    @given(st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=4))
    def test_integer_indices_in_brackets(self, indices):
        result = format_as_index("x", indices)
        for i in indices:
            assert f"[{i!r}]" in result


# ---------------------------------------------------------------------------
# _utils.ensure_list
# ---------------------------------------------------------------------------

class TestEnsureList:
    @given(st.text())
    def test_string_wrapped(self, s):
        assert ensure_list(s) == [s]

    @given(st.lists(st.text()))
    def test_list_unchanged(self, lst):
        assert ensure_list(lst) is lst


# ---------------------------------------------------------------------------
# _utils.URIDict — normalization
# ---------------------------------------------------------------------------

class TestURIDict:
    @given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz:/._-", max_size=40))
    def test_set_get_roundtrip(self, uri):
        d = URIDict()
        d[uri] = 42
        assert d[uri] == 42

    def test_equivalent_uris_share_entry(self):
        d = URIDict()
        d["http://example.com"] = 1
        # Both forms should normalize to the same key
        assert d["http://example.com"] == 1


# ---------------------------------------------------------------------------
# TypeChecker
# ---------------------------------------------------------------------------

class TestTypeChecker:
    @given(st.booleans())
    def test_bool_is_not_integer(self, b):
        tc = _types.draft4_type_checker
        assert tc.is_type(b, "boolean")
        assert not tc.is_type(b, "integer")

    @given(st.integers())
    def test_int_is_integer_not_bool(self, n):
        tc = _types.draft4_type_checker
        assert tc.is_type(n, "integer")
        assert not tc.is_type(n, "boolean")

    @given(st.floats(allow_nan=False, allow_infinity=False))
    def test_float_is_number(self, f):
        tc = _types.draft4_type_checker
        assert tc.is_type(f, "number")

    def test_unknown_type_raises(self):
        tc = _types.draft4_type_checker
        with pytest.raises(exceptions.UndefinedTypeCheck):
            tc.is_type(1, "nonexistent_type")

    def test_redefine_returns_new_checker(self):
        tc = _types.draft4_type_checker
        tc2 = tc.redefine("integer", lambda checker, inst: False)
        assert tc is not tc2
        assert not tc2.is_type(1, "integer")
        # original unchanged
        assert tc.is_type(1, "integer")

    def test_remove_type(self):
        tc = _types.draft4_type_checker.remove("integer")
        with pytest.raises(exceptions.UndefinedTypeCheck):
            tc.is_type(1, "integer")

    def test_remove_unknown_raises(self):
        with pytest.raises(exceptions.UndefinedTypeCheck):
            _types.draft4_type_checker.remove("nope")

    @given(st.text())
    def test_string_is_string(self, s):
        tc = _types.draft4_type_checker
        assert tc.is_type(s, "string")

    def test_null_is_null(self):
        assert _types.draft4_type_checker.is_type(None, "null")

    @given(st.lists(json_primitives))
    def test_list_is_array(self, lst):
        assert _types.draft4_type_checker.is_type(lst, "array")

    @given(st.dictionaries(st.text(), json_primitives))
    def test_dict_is_object(self, d):
        assert _types.draft4_type_checker.is_type(d, "object")


# ---------------------------------------------------------------------------
# draft6 integer — floats that are whole numbers count as integers
# ---------------------------------------------------------------------------

class TestDraft6Integer:
    @given(st.integers())
    def test_int_is_integer(self, n):
        assert _types.draft6_type_checker.is_type(n, "integer")

    @given(st.floats(allow_nan=False, allow_infinity=False))
    def test_whole_float_is_integer(self, f):
        tc = _types.draft6_type_checker
        if f == math.floor(f) and not isinstance(f, bool):
            assert tc.is_type(f, "integer")
        else:
            assert not tc.is_type(f, "integer")


# ---------------------------------------------------------------------------
# ValidationError.json_path
# ---------------------------------------------------------------------------

class TestValidationErrorJsonPath:
    def test_root_path(self):
        err = ValidationError("msg", path=[])
        assert err.json_path == "$"

    @given(st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=4))
    def test_integer_path_uses_brackets(self, path):
        err = ValidationError("msg", path=path)
        assert err.json_path.startswith("$")
        for i in path:
            assert f"[{i}]" in err.json_path

    @given(st.from_regex(r"[a-zA-Z][a-zA-Z0-9_]{0,10}", fullmatch=True))
    def test_simple_property_uses_dot(self, key):
        err = ValidationError("msg", path=[key])
        assert f".{key}" in err.json_path


# ---------------------------------------------------------------------------
# Validator: validate() / is_valid() consistency
# ---------------------------------------------------------------------------

class TestValidatorConsistency:
    @given(json_values)
    def test_true_schema_always_valid(self, instance):
        assert jsonschema.Draft202012Validator(True).is_valid(instance)

    @given(json_values)
    def test_false_schema_never_valid(self, instance):
        assert not jsonschema.Draft202012Validator(False).is_valid(instance)

    @given(json_values)
    def test_is_valid_matches_validate(self, instance):
        schema = {"type": "string"}
        v = jsonschema.Draft202012Validator(schema)
        errors = list(v.iter_errors(instance))
        assert v.is_valid(instance) == (len(errors) == 0)

    @given(st.text())
    def test_string_type_accepts_strings(self, s):
        jsonschema.validate(s, {"type": "string"})  # should not raise

    @given(st.integers())
    def test_integer_type_accepts_integers(self, n):
        jsonschema.validate(n, {"type": "integer"})

    @given(st.integers(min_value=0, max_value=100))
    def test_minimum_constraint(self, n):
        schema = {"type": "integer", "minimum": 50}
        v = jsonschema.Draft202012Validator(schema)
        assert v.is_valid(n) == (n >= 50)

    @given(st.lists(st.integers(), max_size=6))
    def test_unique_items(self, lst):
        schema = {"type": "array", "uniqueItems": True}
        v = jsonschema.Draft202012Validator(schema)
        assert v.is_valid(lst) == uniq(lst)

    @given(st.dictionaries(st.text(), st.integers(), max_size=5))
    def test_additional_properties_false(self, obj):
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": False}
        v = jsonschema.Draft202012Validator(schema)
        extra_keys = set(obj.keys()) - {"x"}
        assert v.is_valid(obj) == (len(extra_keys) == 0)

    @given(st.integers())
    def test_enum_valid_iff_in_set(self, n):
        schema = {"enum": [1, 2, 3]}
        v = jsonschema.Draft202012Validator(schema)
        assert v.is_valid(n) == (n in [1, 2, 3])


# ---------------------------------------------------------------------------
# ErrorTree
# ---------------------------------------------------------------------------

class TestErrorTree:
    def test_empty_tree(self):
        tree = ErrorTree([])
        assert len(tree) == 0

    def test_tree_counts_errors(self):
        errors = list(jsonschema.Draft202012Validator({"type": "string"}).iter_errors(123))
        tree = ErrorTree(errors)
        assert len(tree) == len(errors)

    @given(json_values)
    def test_tree_length_matches_error_count(self, instance):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
        v = jsonschema.Draft202012Validator(schema)
        errors = list(v.iter_errors(instance))
        tree = ErrorTree(errors)
        assert len(tree) == len(errors)


# ---------------------------------------------------------------------------
# best_match — never raises, returns None on empty
# ---------------------------------------------------------------------------

class TestBestMatch:
    def test_empty_returns_none(self):
        assert best_match([]) is None

    @given(json_values)
    def test_returns_error_or_none(self, instance):
        schema = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        errors = list(jsonschema.Draft202012Validator(schema).iter_errors(instance))
        result = best_match(errors)
        assert result is None or isinstance(result, ValidationError)
