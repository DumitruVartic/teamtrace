# teamtrace

Commit-level defect risk from the history of a Git repository: who changed the code, how the work on a
module was split, whether the change was reviewed, and what the change itself looks like.

It grew out of a master's thesis on developer collaboration and architectural degradation (Technical
University of Moldova, 2027). The thesis worked with module × half-year aggregates; this project goes down to
single commits so that the result can be used on a concrete change or a concrete bug. The module-level
scripts used in the thesis are in [`thesis/`](thesis/).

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
uv run teamtrace extract falcon --keep falcon   # one project, keep the clone for diffs in the UI
uv run teamtrace extract -j 6                   # all projects in data/projects.csv
uv run teamtrace github -j 8                    # pull requests and reviews (several hours for 100 repos)
uv run teamtrace github --issues -j 8           # issues with bug labels (for the v2 labels)
uv run teamtrace extras -j 8                    # tests, co-changes, percentiles, stated bug causes
uv run teamtrace relabel -j 6                   # second version of the bug labels (clones again)
uv run teamtrace status
uv run teamtrace check-szz                      # SZZ against the causes named in fix messages
uv run teamtrace compare-labels
uv run teamtrace train --check-labels           # models on v1 vs v2 labels, scored on stated causes
uv run teamtrace train                          # v2 labels by default; writes work/model/results.json
uv run teamtrace explain django 33902           # where did the bug fixed for ticket #33902 come from
uv run teamtrace orphans django
uv run teamtrace serve                          # http://127.0.0.1:8050
```

Set `TEAMTRACE_PSEUDONYMS=1` to show people as P1, P2, ... in the web interface and the explanations.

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
work/out/<project>/labels_v2.parquet  second version of the labels (see below)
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
  are not labelled, since their bugs may not have been found yet. There are two versions:
  - *v1* (from `extract`): a fix is recognised from the subject line only, and every commit blamed by SZZ
    counts;
  - *v2* (from `relabel`, used for training): a commit is also a fix when its message thanks someone for a
    bug report, names the commit that caused the bug, or references a GitHub issue with a bug label (directly
    or through its pull request). Blamed commits are dropped when they came after the bug report was opened,
    wrote less than a quarter of the blamed lines (unless no other commit wrote more), or are mass changes.

## Results on the 100 projects

612,393 labelled commits (2012 on, mass changes left out). With the v2 labels 14.9% of them are buggy
(21.8% with v1).

### How good are the labels?

932 fixes in 60 projects name the commit that caused the bug ("Regression in 1a2b3c4", mostly Django).
They are few and skewed towards regressions found quickly, but they are the only labels that do not come
from SZZ, so both label versions are checked against them:

|                                                   | v1    | v2    |
|---------------------------------------------------|-------|-------|
| fix recognised (v2 without the "names the cause" rule) | 57%   | 67%   |
| named cause labelled buggy                        | 60%   | 70%   |
| share of SZZ origins that are the named cause     | 58%   | 60%   |
| fixes traced back to at least one origin          | 443   | 763   |

The most useful single rule was Django's "Thanks X for the report", which lifted the recognised fixes in
Django from 58% to 73%. A fix that only adds lines still has nothing to blame, so about a third of the known
fixes are never traced.

### Prediction

Gradient boosting, v2 labels, each project scored by a model that never saw it:

| features                              | AUC   | precision, top 10% |
|---------------------------------------|-------|--------------------|
| all (no reviews)                      | 0.793 | 0.51               |
| without tests, co-change, percentiles | 0.789 | 0.49               |
| code only                             | 0.783 | 0.48               |
| history + author                      | 0.666 | 0.37               |
| tests + co-change only                | 0.573 | 0.26               |
| team only                             | 0.530 | 0.17               |
| all but team                          | 0.793 | 0.50               |

Top 10% precision of 0.51 against a base rate of 0.149 is 3.4 times better than chance (3.0 with v1).
Per project the AUC goes from 0.77 (10th percentile) to 0.83 (90th).

The AUC on the labels is optimistic. SZZ labels large commits more easily (more lines to blame), and the
model learns that. Scored on the commits that fix messages name as the cause, which neither label version
defines, the model reaches an AUC of only 0.605 when trained on v1 and 0.652 when trained on v2. The top 10%
of its ranking holds 18% and 20% of those commits. That is the more honest measure of what it can do, and
the v2 labels clearly improve it.

Trained on commits before 2021 and tested on later ones: AUC 0.798, or 0.793 when the training labels only
count fixes made before the cut-off (what a model built in 2021 would have had).

Effort: reviewing commits by risk per changed line finds 59.3% of buggy commits in 20% of the changed lines.
Taking the smallest commits first already finds 54.9%.

Raw bug rates: 19.3% when tests changed in the same commit, 12.2% when not (test changes come with larger
feature work); 14.0% with no missed co-change, 18.5% with one, 22.6% with two or more. Added to the model,
together with the per-project percentiles, they move the AUC by 0.004.

Reviews (94 projects with pull requests, 541,709 commits from their PR era) do not move the model (AUC 0.791
with and without). Bug rates: 15.0% outside PRs, 15.3% in PRs without a review, 15.0% in reviewed PRs.

At commit level, the team features add nothing once the size and history of the change are known. Commits
by a module's main contributor are buggy more often (16.4% vs 14.0%), most likely because they write the
larger and harder changes.

## Limits

The labels come from SZZ and inherit its noise even after the v2 filters (see above). The explanations and
the web interface show every commit SZZ blamed, not only those kept for v2, since a person checking a bug
wants to see all candidates. The explanations list risk factors that were present, compared with
the project's norm; they are not proof of why a bug happened. Everything is association, not cause.
