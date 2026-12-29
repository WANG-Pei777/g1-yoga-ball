"""Assemble the single-file HTML report from evaluation results.

Every measured number in the report is read from the JSON files under results/; only the
explanatory prose lives in the report package. Uses the Python standard library only.

Usage (from the repository root):
  python -m report.build_report --config report/report_config.json --out report/report.html
"""

import argparse
from pathlib import Path

from report import background, findings
from report.inputs import ReportInputs, load_inputs

TEMPLATE = Path(__file__).with_name("template.html")


def build(inputs: ReportInputs) -> str:
  body = "".join((
    findings.header(inputs),
    findings.demo(inputs),
    findings.capabilities(inputs),
    background.sim2sim(inputs),
    findings.standing(inputs),
    findings.engine_comparison(inputs),
    findings.drift(inputs),
    findings.paired_comparison(inputs),
    findings.endurance_and_torque(inputs),
    findings.walking_and_position_hold(inputs),
    background.problems(inputs),
    background.limitations(inputs),
    background.credits(inputs),
  ))
  page = TEMPLATE.read_text().replace("{{BODY}}", body)
  return "\n".join(line.rstrip() for line in page.splitlines()) + "\n"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=Path("report/report_config.json"))
  parser.add_argument("--out", type=Path, default=Path("report/report.html"))
  args = parser.parse_args()
  try:
    html = build(load_inputs(args.config))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
  except (OSError, ValueError, KeyError, TypeError) as exc:
    parser.exit(1, f"Could not generate the report: {exc}\n")
  print(f"wrote {args.out} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
  main()
