from teamtrace.gitlog import Commit
from teamtrace.labels import fix_reasons


def _commit(subject):
    return Commit("abc", "a", "A", "a@x", 0, subject)


def test_fix_reasons():
    c = _commit("Fixed #100 -- Made QuerySet.count() respect values().")
    assert fix_reasons(c, c.subject, {}, None) == ([], float("inf"))
    msg = c.subject + "\n\nThanks Ana for the report.\n\nRegression in 1a2b3c4."
    assert fix_reasons(c, msg, {}, None)[0] == ["report", "stated"]

    c = _commit("Handle empty header")
    reasons, reported = fix_reasons(c, c.subject, {7: 1000.0}, {"issues": [7]})
    assert reasons == ["issue"] and reported == 1000.0
    # a reference to an issue without a bug label does not count
    assert fix_reasons(c, "Handle empty header (#8)", {7: 1000.0}, None)[0] == []


def test_docs_change_is_not_a_fix():
    c = _commit("Updated docs for the cache backend")
    assert fix_reasons(c, c.subject + "\n\nThanks Ana for the report.", {}, None)[0] == []
