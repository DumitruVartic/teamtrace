from teamtrace.extras import count_test_files, missed_cochanges, past_percentiles, stated_causes


def test_count_test_files():
    files = ["pkg/a.py", "tests/test_a.py", "pkg/b_test.py", "pkg/conftest.py", "docs/testing.rst"]
    assert count_test_files(files) == 3


def test_stated_causes():
    shas = ["1a2b3c4d5e6f", "ffff000011112222"]
    messages = {
        "fix1": ("Fixed #1 -- Fixed crash.\n\nRegression in 1a2b3c4.", []),
        "fix2": ("Fixed bug introduced by ffff0000.", []),
        "other": ("Regression in 9999999 which is unknown.", []),
    }
    assert stated_causes(messages, shas) == [
        {"fix": "fix1", "origin": "1a2b3c4d5e6f"},
        {"fix": "fix2", "origin": "ffff000011112222"},
    ]


def test_missed_cochanges():
    history = [["a.py", "b.py"]] * 3 + [["a.py"], ["c.py"]]
    # after three joint changes, a.py alone leaves out b.py; c.py has no history
    assert missed_cochanges(history) == [0, 0, 0, 1, 0]


def test_past_percentiles():
    assert past_percentiles([5, 1, 5, 9]).tolist() == [0.5, 0.0, 0.75, 1.0]
