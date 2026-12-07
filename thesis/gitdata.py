"""Extragerea datelor din Git pentru studiul pilot.

Pentru fiecare proiect:
  - istoricul commit-urilor (fără merge), cu autorul unificat și liniile modificate pe fișier;
  - instantanee ale codului la sfârșitul fiecărei ferestre de 6 luni (graful importurilor dintre fișiere).
"""

import ast
import re
import subprocess
from datetime import UTC, datetime

BOT = re.compile(
    r"(\[bot\]|dependabot|renovate|pre-commit-ci|github-actions|web-flow|noreply@github\.com$)", re.I
)
SEP = "\x1e"


# ------------------------------------------------------------------ configurația proiectelor
class Project:
    def __init__(self, name, repo, pkg, containers=(), exclude=()):
        self.name, self.repo, self.pkg = name, repo, pkg.rstrip("/")
        self.containers = set(
            containers
        )  # directoare-container: subsistemul coboară un nivel (ex. django/contrib/admin)
        self.exclude = tuple(exclude)

    def is_source(self, path):
        """Fișier sursă Python din pachetul principal, fără teste și resurse."""
        if not path.endswith(".py") or not path.startswith(self.pkg + "/"):
            return False
        parts = path.split("/")
        if any(p in ("tests", "test", "testing_data") for p in parts[:-1]) or parts[-1].startswith("test_"):
            return False
        return not any(x in path for x in self.exclude)

    def subsystem(self, path):
        """Subsistemul = subpachetul de nivel superior (sau al doilea nivel pentru directoarele-container)."""
        parts = path[len(self.pkg) + 1 :].split("/")  # fără calea pachetului principal
        if len(parts) == 1:
            return "(rădăcină)"
        top = parts[0]
        if top in self.containers:
            nxt = parts[1]
            return f"{top}.{nxt[:-3] if nxt.endswith('.py') else nxt}"
        return top


PROJECTS = [
    Project("django", "repos/django", "django", containers=("contrib",), exclude=("/conf/locale/",)),
    Project("scikit-learn", "repos/scikit-learn", "sklearn", containers=("externals",)),
    Project("sphinx", "repos/sphinx", "sphinx", containers=("ext",), exclude=("/locale/",)),
    Project("scrapy", "repos/scrapy", "scrapy"),
]


def git(repo, *args, text=True):
    return subprocess.run(
        ["git", "-C", repo, *args],
        capture_output=True,
        text=text,
        check=True,
        errors="replace" if text else None,
    ).stdout


# ------------------------------------------------------------------ istoricul commit-urilor
def read_log(repo):
    out = git(
        repo, "log", "--no-merges", "-M", "--numstat", "--format=" + SEP + "%H\x1f%an\x1f%ae\x1f%at", "HEAD"
    )
    commits = []
    for block in out.split(SEP)[1:]:
        lines = block.strip("\n").splitlines()
        h, name, email, ts = lines[0].split("\x1f", 3)
        files = []
        for ln in lines[1:]:
            parts = ln.split("\t")
            if len(parts) != 3 or parts[0] == "-":
                continue
            path = parts[2]
            if "=>" in path:  # redenumire: păstrăm numele nou
                path = re.sub(r"\{[^}]*=> ([^}]*)\}", r"\1", path).replace("//", "/").split(" => ")[-1]
            files.append((path, int(parts[0]) + int(parts[1])))
        commits.append(
            {"hash": h, "name": name.strip(), "email": email.strip().lower(), "ts": int(ts), "files": files}
        )
    return commits


class Identities:
    """Unificarea identităților: aceeași adresă de e-mail sau același nume normalizat = aceeași persoană."""

    def __init__(self):
        self.parent = {}

    def find(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    @staticmethod
    def norm_name(n):
        n = re.sub(r"\s+", " ", n.strip().lower())
        return None if len(n) < 4 or " " not in n else "n:" + n  # numele dintr-un singur cuvânt nu se unifică

    def add(self, name, email):
        ke = "e:" + email
        self.find(ke)
        nn = self.norm_name(name)
        if nn:
            self.union(ke, nn)
        return ke

    def id_of(self, name, email):
        return self.find("e:" + email)


def clean_commits(commits, max_files=100):
    ids = Identities()
    kept = []
    for c in commits:
        if BOT.search(c["name"]) or BOT.search(c["email"]):
            continue
        ids.add(c["name"], c["email"])
        kept.append(c)
    for c in kept:
        c["dev"] = ids.id_of(c["name"], c["email"])
        c["big"] = len(c["files"]) > max_files
    return kept, ids


# ------------------------------------------------------------------ ferestre temporale
def window_of(ts):
    d = datetime.fromtimestamp(ts, tz=UTC)
    return d.year * 2 + (0 if d.month <= 6 else 1)


def window_label(w):
    return f"{w // 2}-S{w % 2 + 1}"


def window_end(w):
    y, h = divmod(w, 2)
    return f"{y}-06-30 23:59:59 +0000" if h == 0 else f"{y}-12-31 23:59:59 +0000"


# ------------------------------------------------------------------ instantanee și importuri
def snapshot_commit(repo, w):
    out = git(repo, "rev-list", "-1", "--first-parent", f"--before={window_end(w)}", "HEAD").strip()
    return out or None


def read_files(repo, sha, paths):
    """Citește conținutul mai multor fișiere dintr-un commit, cu un singur proces `git cat-file --batch`."""
    inp = "".join(f"{sha}:{p}\n" for p in paths).encode()
    raw = subprocess.run(
        ["git", "-C", repo, "cat-file", "--batch"], input=inp, capture_output=True, check=True
    ).stdout
    res, pos = {}, 0
    for p in paths:
        nl = raw.index(b"\n", pos)
        header = raw[pos:nl].split()
        if len(header) < 3 or header[1] == b"missing":
            pos = nl + 1
            continue
        size = int(header[2])
        res[p] = raw[nl + 1 : nl + 1 + size].decode("utf-8", "replace")
        pos = nl + 1 + size + 1
    return res


IMP_RE = re.compile(r"^\s*import\s+([\w\.]+(?:\s*,\s*[\w\.]+)*)", re.M)
FROM_RE = re.compile(r"^\s*from\s+(\.*)([\w\.]*)\s+import\s+\(?([\w\s,\*]+)", re.M)


def parse_imports(src):
    """Întoarce o listă (nivel_relativ, modul, [nume]) — cu `ast`, iar pentru cod Python 2 cu expresii regulate."""
    out = []
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                out += [(0, a.name, []) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                out.append((node.level, node.module or "", [a.name for a in node.names]))
    except (SyntaxError, ValueError):
        for m in IMP_RE.finditer(src):
            out += [(0, x.strip(), []) for x in m.group(1).split(",")]
        for m in FROM_RE.finditer(src):
            names = [x.strip() for x in m.group(3).replace("\n", " ").split(",") if x.strip()]
            out.append((len(m.group(1)), m.group(2), names))
    return out


def resolve(path, level, module, names, files, roots=("",)):
    """Transformă un import într-o mulțime de fișiere-țintă existente în instantaneu.

    `roots`: directoarele din care se pot importa pachete (de ex. „src/” când pachetul e în src/pip). Fără ele,
    importurile absolute (`from pip._internal.x import y`) nu s-ar găsi la proiectele cu pachetul într-un subfolder."""

    def as_file(dotted):
        base = dotted.replace(".", "/")
        for r in roots if not level else ("",):
            for cand in (r + base + ".py", r + base + "/__init__.py"):
                if cand in files:
                    return cand
        return None

    if level:
        pkg = path.split("/")[:-1]
        if level > 1:
            pkg = pkg[: len(pkg) - (level - 1)]
        dotted = ".".join(pkg + ([module] if module else []))
    else:
        dotted = module
    targets = set()
    base = as_file(dotted) if dotted else None
    for n in names:
        sub = as_file(f"{dotted}.{n}") if dotted else None
        if sub:
            targets.add(sub)
        elif base:
            targets.add(base)
    if not names and base:
        targets.add(base)
    targets.discard(path)
    return targets


def parent_init(u, v):
    """Importul unui fișier către fișierul __init__.py al propriului pachet-părinte (de ex. „from . import x”,
    unde x este un modul compilat). În Python reflectă organizarea pachetului, nu o dependență reală, și ar crea
    cicluri artificiale; asemenea legături sunt ignorate."""
    return v.endswith("/__init__.py") and u != v and u.startswith(v[: -len("__init__.py")])


def renames(repo, sha_a, sha_b, pkg):
    """Fișierele redenumite între două instantanee (vechi -> nou), pentru a nu număra legături vechi ca fiind noi."""
    out = git(repo, "diff", "-M", "--name-status", sha_a, sha_b, "--", pkg + "/")
    return {
        p[1]: p[2] for p in (l.split("\t") for l in out.splitlines()) if p[0].startswith("R") and len(p) == 3
    }


def snapshot_graph(project, sha):
    """Graful orientat al importurilor dintre fișierele sursă ale pachetului, la un commit dat."""
    allp = git(project.repo, "ls-tree", "-r", "--name-only", sha, "--", project.pkg + "/").splitlines()
    src = [p for p in allp if project.is_source(p)]
    contents = read_files(project.repo, sha, src)
    files = set(contents)
    parts = project.pkg.split("/")
    roots = tuple(
        "/".join(parts[:i]) + "/" if i else "" for i in range(len(parts))
    )  # "", "src/", "src/pip/" …
    roots += (
        project.pkg + "/",
    )  # rezervă: proiecte Django în care aplicațiile se importă din folderul pachetului (netbox)
    edges, loc = set(), 0
    for p, txt in contents.items():
        loc += txt.count("\n")
        for level, mod, names in parse_imports(txt):
            for t in resolve(p, level, mod, names, files, roots):
                if not parent_init(p, t):
                    edges.add((p, t))
    return files, edges, loc
