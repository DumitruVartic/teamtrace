"""Mapping a file path to the module (first-level subpackage) it belongs to."""

from teamtrace.config import Project

TEST_PARTS = ("/tests/", "/test/", "/testing/")


class ModuleMap:
    def __init__(self, project: Project):
        self.pkg = project.package
        self.containers = set(project.containers)
        self.exclude = project.exclude

    def is_source(self, path: str) -> bool:
        if not path.endswith(".py") or not path.startswith(self.pkg + "/"):
            return False
        rel = "/" + path[len(self.pkg) + 1 :]
        name = rel.rsplit("/", 1)[-1]
        if any(t in rel for t in TEST_PARTS) or name.startswith("test_") or name == "conftest.py":
            return False
        return not any(x in path for x in self.exclude)

    def module(self, path: str) -> str | None:
        if not self.is_source(path):
            return None
        parts = path[len(self.pkg) + 1 :].split("/")
        if len(parts) == 1:
            return "(root)"
        if parts[0] in self.containers and len(parts) > 2:
            return f"{parts[0]}.{parts[1]}"
        return parts[0]
