import subprocess

import pytest

from teamtrace import features, gitlog, szz
from teamtrace.complexity import file_metrics
from teamtrace.config import Project
from teamtrace.modules import ModuleMap


def test_split_rename():
    assert gitlog._split_rename("pkg/{old => new}/a.py") == ("pkg/new/a.py", "pkg/old/a.py")
    assert gitlog._split_rename("a.py => b.py") == ("b.py", "a.py")
    assert gitlog._split_rename("pkg/{ => sub}/a.py") == ("pkg/sub/a.py", "pkg/a.py")


def test_fix_detection():
    assert gitlog.is_fix("Fixed #33902 -- Fixed Meta.constraints validation crash with F() expressions.")
    assert not gitlog.is_fix("Fixed typo in docs")
    assert not gitlog.is_fix("Refs #1 -- Added a feature")


def test_module_map():
    m = ModuleMap(Project("x", "o/x", "src/x", containers=["contrib"]))
    assert m.module("src/x/db/models.py") == "db"
    assert m.module("src/x/contrib/admin/views.py") == "contrib.admin"
    assert m.module("src/x/__init__.py") == "(root)"
    assert m.module("src/x/db/tests/test_models.py") is None
    assert m.module("docs/conf.py") is None


def test_complexity():
    src = "def f(x):\n    if x:\n        return 1\n    return 2\n"
    assert file_metrics(src)["cc"] == 2
    assert file_metrics("print 'python 2'") is None


def _commit(repo, author, path, text, msg, ts):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    env = {
        "GIT_AUTHOR_NAME": author,
        "GIT_AUTHOR_EMAIL": f"{author}@x.org",
        "GIT_AUTHOR_DATE": f"{ts} +0000",
        "GIT_COMMITTER_NAME": author,
        "GIT_COMMITTER_EMAIL": f"{author}@x.org",
        "GIT_COMMITTER_DATE": f"{ts} +0000",
        "PATH": "/usr/bin:/bin",
    }
    subprocess.run(["git", "-C", repo, "add", "."], check=True, env=env)
    subprocess.run(["git", "-C", repo, "commit", "-qm", msg], check=True, env=env)


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    t = 1_600_000_000
    _commit(tmp_path, "ana", "pkg/core/a.py", "def f(x):\n    return x + 1\n", "Add f", t)
    _commit(
        tmp_path,
        "bob",
        "pkg/core/a.py",
        "def f(x):\n    return x + 2\n\n\ndef g():\n    return 0\n",
        "Add g",
        t + 86400,
    )
    _commit(
        tmp_path,
        "ana",
        "pkg/core/a.py",
        "def f(x):\n    return x + 1\n\n\ndef g():\n    return 0\n",
        "Fix wrong offset in f",
        t + 2 * 86400,
    )
    return tmp_path


def test_szz_and_features(repo):
    project = Project("t", "o/t", "pkg")
    commits = gitlog.canonical_authors(gitlog.read_log(repo))
    assert [c.subject for c in commits] == ["Add f", "Add g", "Fix wrong offset in f"]
    links = szz.trace(repo, commits, ModuleMap(project))
    assert {link["origin"] for link in links} == {commits[1].sha}  # bob's change broke f

    rows, windows, last_active = features.build(commits, ModuleMap(project))
    first, second, third = rows
    assert first["exp"] == 0 and first["team_type"] == "new"  # nothing before the first commit
    assert second["ndev_files"] == 1 and second["file_exp"] == 0
    assert third["is_fix"] and third["mod_devs"] == 2
    assert features.orphans(windows, last_active, commits[-1].ts) == []
