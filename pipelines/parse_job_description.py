"""Parse the released job description into a normalized recruiter rubric."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.services.jd_parser import parse_job_description_file, save_parsed_job_description


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse a job description into normalized JSON.")
    parser.add_argument("--input", required=True, help="Path to the raw job description text file")
    parser.add_argument(
        "--output",
        default="data/processed/job_rubric.json",
        help="Output path for the normalized JD rubric JSON",
    )
    parser.add_argument("--title-hint", default=None, help="Optional title override if the JD needs disambiguation")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    parsed = parse_job_description_file(Path(args.input), title_hint=args.title_hint)
    save_parsed_job_description(parsed, args.output)
    print(f"Saved parsed JD rubric -> {args.output}")


if __name__ == "__main__":
    main()
