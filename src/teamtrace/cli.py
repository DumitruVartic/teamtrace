"""Command line entry point: `teamtrace <command>`."""

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(prog="teamtrace", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="clone projects and build commit-level data")
    p.add_argument("projects", nargs="*", help="project names from data/projects.csv (default: all)")
    p.add_argument("-j", "--jobs", type=int, default=4)
    p.add_argument("--no-complexity", action="store_true", help="skip radon metrics (much faster)")
    p.add_argument("--keep", default="", help="comma-separated projects whose clone is kept (for the web UI)")

    p = sub.add_parser("github", help="download pull requests, reviews and linked issues")
    p.add_argument("projects", nargs="*")
    p.add_argument("-j", "--jobs", type=int, default=2)
    p.add_argument("--issues", action="store_true", help="download issues with bug labels instead")

    p = sub.add_parser("extras", help="tests changed, co-changes, percentiles and stated bug causes")
    p.add_argument("projects", nargs="*")
    p.add_argument("-j", "--jobs", type=int, default=4)

    sub.add_parser("check-szz", help="compare SZZ with the causes named in fix messages")

    p = sub.add_parser("relabel", help="second version of the bug labels (needs `github --issues` first)")
    p.add_argument("projects", nargs="*")
    p.add_argument("-j", "--jobs", type=int, default=4)

    sub.add_parser("compare-labels", help="both label versions against the causes named in fix messages")

    p = sub.add_parser("train", help="fit and evaluate the commit-level risk models")
    p.add_argument("--min-year", type=int, default=2012)
    p.add_argument("--labels", choices=["v1", "v2"], default="v2", help="v2 needs `relabel` first")
    p.add_argument("--check-labels", action="store_true", help="only compare models trained on v1 and v2")

    p = sub.add_parser("explain", help="risk factors behind a fix or a commit")
    p.add_argument("project")
    p.add_argument("ref", help="commit sha (prefix) or ticket number such as 33902")

    p = sub.add_parser("orphans", help="modules without an active main contributor")
    p.add_argument("project")

    sub.add_parser("status", help="progress of extraction and GitHub download")

    p = sub.add_parser("serve", help="local web interface")
    p.add_argument("--port", type=int, default=8050)

    a = ap.parse_args(argv)
    if a.cmd == "extract":
        from teamtrace.pipeline import extract_all

        extract_all(a.projects, a.jobs, not a.no_complexity, [x for x in a.keep.split(",") if x])
    elif a.cmd == "github":
        from teamtrace.github import collect_all

        collect_all(a.projects, a.jobs, a.issues)
    elif a.cmd == "extras":
        from teamtrace.extras import enrich_all

        enrich_all(a.projects, a.jobs)
    elif a.cmd == "check-szz":
        import json

        from teamtrace.extras import check_szz

        print(json.dumps(check_szz(), indent=1))
    elif a.cmd == "relabel":
        from teamtrace.labels import relabel_all

        relabel_all(a.projects, a.jobs)
    elif a.cmd == "compare-labels":
        import json

        from teamtrace.labels import compare

        print(json.dumps(compare(), indent=1))
    elif a.cmd == "train":
        from teamtrace.model import label_check, train_and_evaluate

        if a.check_labels:
            label_check(a.min_year)
        else:
            train_and_evaluate(a.min_year, a.labels)
    elif a.cmd == "explain":
        from teamtrace.explain import print_explanation

        print_explanation(a.project, a.ref)
    elif a.cmd == "orphans":
        from teamtrace.explain import print_orphans

        print_orphans(a.project)
    elif a.cmd == "status":
        status()
    elif a.cmd == "serve":
        from teamtrace.web.app import create_app

        create_app().run(port=a.port, debug=False)


def status():
    import json

    from teamtrace.config import OUT, load_projects
    from teamtrace.github import GH_DIR

    projects = load_projects()
    done = [p for p in projects if (OUT / p.name / "meta.json").exists()]
    failed = [p.name for p in projects if (OUT / p.name / "error.txt").exists() and p not in done]
    running = [p.name for p in projects if p.clone_dir.exists() and p not in done]
    print(f"extract: {len(done)}/{len(projects)} done, {len(failed)} failed {failed or ''}")
    if running:
        print(f"  cloned / in progress: {', '.join(running)}")
    got = total = finished = 0
    for p in projects:
        f = GH_DIR / p.name / "state.json"
        if f.exists():
            st = json.loads(f.read_text())
            got += st["count"]
            total += st.get("total", 0)
            finished += st["done"]
    print(f"github: {finished}/{len(projects)} projects complete, {got:,} pull requests downloaded")


if __name__ == "__main__":
    main()
