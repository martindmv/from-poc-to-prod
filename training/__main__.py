"""Command line of the retraining pipeline. Run from the repo root: `python -m training <command> --help`."""
import argparse
import datetime as dt
import logging
import os
import sys
import time
from pathlib import Path

DAY = 86_400
MODEL_NAMES = ["data_science", "data_science_10k"]  # training.data_science.MODELS, without importing scikit-learn


def set_output(**values) -> None:
    """Print step outputs and, inside GitHub Actions, pass them to the next steps."""
    for name, value in values.items():
        print(f"{name}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(f"{name}={value}\n" for name, value in values.items())


def cmd_fetch(args) -> None:
    from training.questions import load_questions, to_questions, upload_collection
    from training.stackexchange import fetch_rows

    questions, revision = load_questions(args.data_revision)
    dates = questions["creation_date"].dropna()
    fromdate = int(dates.max()) + 1 if len(dates) else int(dt.datetime.fromisoformat(args.start)
                                                             .replace(tzinfo=dt.timezone.utc).timestamp())
    todate = int(time.time()) - args.settle_days * DAY
    if fromdate >= todate:
        print("Nothing to fetch yet.")
        return set_output(new_questions=0, data_revision=revision)

    rows, complete = fetch_rows(fromdate, todate, key=os.environ.get("SE_API_KEY"), max_requests=args.max_requests)
    fetched = to_questions(rows)
    if fetched.empty:
        print("No Question in the window.")
        return set_output(new_questions=0, data_revision=revision)

    def stamp(ts):
        return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%dT%H%M%S")

    first, last = fetched["creation_date"].min(), fetched["creation_date"].max()
    new = int((~fetched["post_id"].isin(questions["post_id"])).sum())
    revision = upload_collection(rows, f"{stamp(first)}_{stamp(last)}.csv",
                                 f"{len(fetched)} Questions from {stamp(first)} to {stamp(last)}")
    if not complete:
        print("Request budget used up: the next collection resumes where this one stopped.")
    set_output(new_questions=new, data_revision=revision)


def cmd_train(args) -> None:
    from training.data_science import train_and_save
    from training.questions import load_questions

    questions, revision = load_questions(args.data_revision)
    outputs = {"data_revision": revision}
    for model in args.models:
        info = train_and_save(Path(args.models_dir) / model, model=model, data_revision=revision, questions=questions)
        outputs[f"micro_f1_{model}"] = round(info["test_metrics"]["micro_f1"], 4)
    set_output(**outputs)


def cmd_compare(args) -> None:
    from training.promotion import compare, read_models_revision

    champion_revision = args.champion_revision or read_models_revision(args.dockerfile)
    decisions, reports = [], []
    for model in args.models:
        decision, report = compare(Path(args.models_dir) / model, champion_revision=champion_revision,
                                   max_size_mb=args.max_size_mb)
        decisions.append(decision)
        reports.append(report)
    report = "\n".join(reports)
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
    promoted = [d.model for d in decisions if d.promote]
    set_output(promote=str(bool(promoted)).lower(), promoted=" ".join(promoted))


def cmd_publish(args) -> None:
    from training.promotion import publish, set_models_revision

    revision = publish([Path(args.models_dir) / model for model in args.models])
    set_models_revision(args.dockerfile, revision)
    set_output(models_revision=revision)


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console would choke on accents
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(prog="python -m training")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("fetch", help="add the Questions created since the last collection to the Hub dataset")
    p.add_argument("--data-revision", help="dataset revision to extend (default: latest)")
    p.add_argument("--start", default="2026-01-01", help="start date when no collection has dates yet")
    p.add_argument("--settle-days", type=int, default=7, help="only fetch Questions older than this")
    p.add_argument("--max-requests", type=int, default=250, help="API request budget for this collection")
    p.set_defaults(func=cmd_fetch)

    def models_args(p, help, default=MODEL_NAMES):
        p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=default, required=default is None,
                       help=help)
        p.add_argument("--models-dir", default="models", help="one sub-folder per model (default: models)")

    p = sub.add_parser("train", help="train the data science models on the Hub dataset")
    p.add_argument("--data-revision", help="dataset revision to train on (default: latest)")
    models_args(p, "models to train (default: all); each is written to <models-dir>/<model>/")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("compare", help="compare trained models with the ones in production")
    models_args(p, "models to compare (default: all)")
    p.add_argument("--champion-revision", help="models repo revision in production (default: read from Dockerfile)")
    p.add_argument("--dockerfile", default="Dockerfile")
    p.add_argument("--report", default="models/report.md")
    p.add_argument("--max-size-mb", type=float, default=100, help="size budget of each model")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("publish", help="upload models to the Hub in one commit and point the Dockerfile at it")
    models_args(p, "models to publish", default=None)
    p.add_argument("--dockerfile", default="Dockerfile")
    p.set_defaults(func=cmd_publish)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
