"""Definition hygiene must not infer executable text from a diagnostic."""

from dataclasses import replace

import pytest

from ironmule import trial_symbols as symbols


def sample(n):
    return (
        f"IM275_FN int im_private{n}(int x) {{return x;}}\n"
        "template<int n>\nIM275_FN void im_one(int i) {}\n"
        "template <int n>\nstatic __device__ __forceinline__ void im_two(int i) {}\n"
        f"void entry{n}(int i) {{\n    im_one<0>(i);\n    im_two<n>(i);\n}}\n"
    )


def test_private_localization_reversible_under_renumbering():
    inputs = tuple(sample(i) for i in range(8))
    suffixes = tuple(f"_z667{i}" for i in range(8))
    for src, end in ((inputs, suffixes), (inputs[::-1], suffixes[::-1])):
        result = symbols.detect(src, end)
        assert [p.name for p in result.bindings] == ["im_one", "im_two"]
        output = tuple(result.render(i) for i in range(8))
        assert not symbols.detect(output, end).bindings
        for i, k in enumerate(output):
            assert k.count(end[i]) == 4 and result.reverse(k, i) == src[i]
            assert k == src[i].replace("im_one", "im_one" + end[i]).replace(
                "im_two", "im_two" + end[i]
            )
            with pytest.raises(ValueError):
                result.reverse(k.replace("(i);", "(1);"), i)
            with pytest.raises(ValueError):
                result.reverse(k.replace(end[i], end[i - 1], 1), i)
        with pytest.raises(ValueError):
            replace(result, sources=src[:-1]).render(7)
        with pytest.raises(ValueError):
            result.render(True)


def test_partial_or_ambiguous_template_conflicts_are_never_rewritten():
    s = sample(1)
    ends = ("_z6670", "_z6671", "_z6672")
    for damaged in (
        s + "// im_one",
        s + "void im_one_z6671();",
        s.replace("im_one", "im_new"),
        s.replace("<0>", "<1>"),
        s.replace("    im_one<", "    // im_one<"),
        s.replace("template<int n>", "void f();"),
        s.replace("im_one<0>(i);", "(*im_one)(i);"),
        s + s,
    ):
        with pytest.raises(ValueError):
            symbols.detect((sample(0), damaged, sample(2)), ends)
    for wrong in (
        ends[1:],
        ends[:2] + ends[:1],
        ends[:2] + ("_x",),
        ends[:2] + ("_z6672\n",),
    ):
        with pytest.raises(ValueError):
            symbols.detect((sample(0), s, sample(2)), wrong)
