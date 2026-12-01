# ownrisk

Commit-level defect risk from the history of a Git repository: who changed the code, how the work on a
module was split, whether the change was reviewed, and what the change itself looks like.

It grew out of a master's thesis on developer collaboration and architectural degradation (Technical
University of Moldova, 2026). The thesis worked with module × half-year aggregates; this project goes down to
single commits so that the result can be used on a concrete change or a concrete bug.

What it does, per project:

- reads the full history and merges author aliases, drops bots and mass changes;
- traces every bug-fixing commit back to the commits that wrote the lines it changed (SZZ, ignoring blank
  lines, comments and whitespace changes);
- replays the history in order and computes, for each commit, features that only use the past:
  size and spread of the change, radon complexity of what was added, file history, author experience, and
  the team context of the module in the previous six months (how many people, how concentrated the work,
  whether the author is the main contributor, whether the main contributor changed or left);
- downloads merged pull requests and their reviews from GitHub and links them to commits;
- trains models that estimate the chance that a commit will need a fix, validated on unseen projects and on
  later years;
- explains a commit or a bug: which risk factors were present and how unusual they were for the project;
- lists modules whose main contributor stopped committing, with active people who know them.

## Setup

Needs Python 3.12+, `git`, [uv](https://docs.astral.sh/uv/) and, for the GitHub data, a logged-in
[`gh`](https://cli.github.com/).

```bash
uv sync
uv run pytest
```

## Usage

```bash
uv run ownrisk extract falcon --keep falcon      # one project, keep the clone for diffs in the UI
uv run ownrisk extract -j 6                      # all projects in data/projects.csv
uv run ownrisk github -j 8                       # pull requests and reviews (several hours for 100 repos)
uv run ownrisk status
uv run ownrisk train                             # writes work/model/results.json
uv run ownrisk explain django 33902              # where did the bug fixed for ticket #33902 come from
uv run ownrisk orphans django
uv run ownrisk serve                             # http://127.0.0.1:8050
```

Every step is resumable: finished projects are skipped, and the GitHub download continues from the last page.

`data/projects.csv` lists the 100 Python projects of the thesis with their main package. A row has the
project name, the GitHub repository, the package path, directories whose subdirectories count as separate
modules (`django/contrib`) and path fragments that are not source code (`/conf/locale/`).

## Output

```
work/out/<project>/commits.parquet   one row per commit that touches source code (features + label)
work/out/<project>/szz.parquet       fix -> origin commit links
work/out/<project>/orphans.json      modules without an active main contributor
work/github/<project>/prs.jsonl      raw pull request pages
work/model/results.json             validation results
```

## Definitions

- **Module**: first-level subpackage of the main package (second level inside container directories).
- **Team type** of a module, from the lines changed in the six months before a commit: *owner* if one person
  wrote at least 60%, *core* if the top three wrote at least 80%, *dispersed* otherwise.
- **Orphaned module**: the person who wrote at least 40% of the module in the last two years has made no
  commit in the project for six months.
- **Buggy commit**: at least one later fix changed lines it wrote. Commits from the last year before HEAD
  are not labelled, since their bugs may not have been found yet.

## Limits

The labels come from SZZ and inherit its noise: fixes are recognised from commit messages, and a fix can
touch lines that did not cause the bug. The explanations list risk factors that were present, compared with
the project's norm; they are not proof of why a bug happened. Everything is association, not cause.
