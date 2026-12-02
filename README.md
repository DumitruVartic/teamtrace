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
uv run ownrisk extras -j 8                       # tests, co-changes, percentiles, stated bug causes
uv run ownrisk status
uv run ownrisk check-szz                         # SZZ against the causes named in fix messages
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
work/out/<project>/extra.parquet     tests changed, missed co-changes, per-project percentiles
work/out/<project>/stated_causes.parquet  fixes whose message names the commit that caused the bug
work/github/<project>/prs.jsonl      raw pull request pages
work/model/results.json             validation results
```

## Definitions

- **Module**: first-level subpackage of the main package (second level inside container directories).
- **Team type** of a module, from the lines changed in the six months before a commit: *owner* if one person
  wrote at least 60%, *core* if the top three wrote at least 80%, *dispersed* otherwise.
- **Orphaned module**: the person who wrote at least 40% of the module in the last two years has made no
  commit in the project for six months.
- **Missed co-change**: a file that changed together with one of the commit's files in at least half of
  that file's earlier changes (3 times or more) but is not part of the commit.
- **Percentile features**: a commit's size, history and experience values as percentiles of the project's
  earlier commits, so that "large" means large for that project.
- **Buggy commit**: at least one later fix changed lines it wrote. Commits from the last year before HEAD
  are not labelled, since their bugs may not have been found yet.

## Results on the 100 projects

612,393 labelled commits (2012 on, mass changes left out), 21.8% of them buggy. Gradient boosting,
each project scored by a model that never saw it:

| features                          | AUC   | precision, top 10% |
|-----------------------------------|-------|--------------------|
| all (no reviews)                  | 0.789 | 0.65               |
| without tests, co-change, percentiles | 0.786 | 0.64           |
| code only                         | 0.773 | 0.61               |
| history + author                  | 0.679 | 0.51               |
| tests + co-change only            | 0.563 | 0.36               |
| team only                         | 0.538 | 0.26               |
| all but team                      | 0.789 | 0.65               |

Per project, the AUC goes from 0.76 (10th percentile) to 0.81 (90th), so the model transfers evenly.

Trained on commits before 2021 and tested on later ones, the AUC is 0.798. That number is slightly
optimistic, because the training labels include bugs found after 2021. Counting only fixes made before the
cut-off (20.5% buggy instead of 23.8% in the training years), it is 0.793.

Effort: reviewing commits by risk per changed line finds 62.8% of buggy commits in 20% of the changed lines.
Simply taking the smallest commits first already finds 59.3%, so the model's real gain here is small.

Raw bug rates: 27.1% when tests changed in the same commit, 18.5% when not (test changes come with larger
feature work); 20.4% with no missed co-change, 27.0% with one, 33.7% with two or more. Both are mostly
explained by size; added to the model they move the AUC by 0.003.

Reviews (94 projects with pull requests, 541,709 commits from their PR era) do not move the model: AUC
0.787 with and without. Bug rates: 22.0% outside PRs, 23.1% in PRs without a review, 21.1% in reviewed PRs.

At commit level, the team features add nothing once the size and history of the change are known. Commits
by a module's main contributor are buggy more often (24.1% vs 20.4%), most likely because they write the
larger and harder changes.

### How good are the SZZ labels?

932 fixes in 60 projects name the commit that caused the bug ("Regression in 1a2b3c4", mostly Django).
On these:

- 58% are recognised as fixes from the message (the rest say "Fixed #123 -- Made X ..." with no fix word);
- 47% are traced by SZZ at all (a fix that only adds lines has nothing to blame);
- when traced, the named commit is among the SZZ origins in 70% of cases, and the only origin in 51%.

So roughly a third of the traced links point at the wrong commit, and many real fixes are missed. The
model learns from these labels, which caps what any feature can add.

## Limits

The labels come from SZZ and inherit its noise: fixes are recognised from commit messages, and a fix can
touch lines that did not cause the bug. The explanations list risk factors that were present, compared with
the project's norm; they are not proof of why a bug happened. Everything is association, not cause.
