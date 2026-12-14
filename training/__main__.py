"""Command line of the retraining pipeline. Run from the repo root: `python -m training <command> --help`."""
import argparse
import datetime as dt
import logging
import os
import sys
import time

DAY = 86_400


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

    info = train_and_save(args.out, data_revision=args.data_revision)
    set_output(data_revision=info["data_revision"], micro_f1=round(info["test_metrics"]["micro_f1"], 4))


def cmd_compare(args) -> None:
    from training.promotion import compare

    decision = compare(args.challenger, champion_revision=args.champion_revision, report_path=args.report,
                       max_size_mb=args.max_size_mb)
    set_output(promote=str(decision.promote).lower())


def cmd_publish(args) -> None:
    from training.promotion import publish, set_models_revision

    revision = publish(args.model_dir)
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

    p = sub.add_parser("train", help="train the data science model on the Hub dataset")
    p.add_argument("--data-revision", help="dataset revision to train on (default: latest)")
    p.add_argument("--out", default="models/data_science", help="directory for model.joblib and its metrics")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("compare", help="compare a trained model with the one in production")
    p.add_argument("--challenger", default="models/data_science")
    p.add_argument("--champion-revision", help="models repo revision in production (default: read from Dockerfile)")
    p.add_argument("--report", default="models/report.md")
    p.add_argument("--max-size-mb", type=float, default=100)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("publish", help="upload the model to the Hub and point the Dockerfile at it")
    p.add_argument("--model-dir", default="models/data_science")
    p.add_argument("--dockerfile", default="Dockerfile")
    p.set_defaults(func=cmd_publish)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
