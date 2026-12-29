"""The compact tables retain the sign, units and counts behind the report figures."""

import re
from pathlib import Path
from xml.etree import ElementTree

from report import sections
from report.data import load_evaluation

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_walking_columns_keep_command_frame_and_policy_order():
  a = load_evaluation(RESULTS / "directions_walk_v2.json")
  b = load_evaluation(RESULTS / "directions_walk_v3b.json")
  table = sections.walk_table([("Walk A", a), ("Walk B", b)])
  head, body = table.split("<tbody>")
  assert head.index("Walk A") < head.index("Walk B")
  assert head.count("m/s") == 3
  rows = [re.findall(r"<td[^>]*>([^<]*)</td>", row) for row in re.findall(r"<tr>(.*?)</tr>", body)]
  assert rows == [
    ["Forward", "0.20", "0.25", "100/100", "0.50", "100/100"],
    ["Backward", "0.20", "0.14", "100/100", "0.23", "100/100"],
    ["Left", "0.20", "0.22", "100/100", "0.36", "100/100"],
    ["Right", "0.20", "0.13", "100/100", "0.30", "100/100"],
  ]


def test_push_chart_and_table_include_strongest_tested_push():
  stand = load_evaluation(RESULTS / "stand_v3b.json")
  svg = ElementTree.fromstring(sections.push_chart([("v3b", stand)]))
  markers = svg.findall("circle")
  assert len(markers) == len(stand.suite("push")) == 7
  assert "400 N × 0.2 s, passed 0/100" in markers[-1].findtext("title")
  assert "80" in [tick.text for tick in svg.findall("text")]
  last_row = re.findall(r"<tr>(.*?)</tr>", sections.push_table(stand))[-1]
  assert all(value in last_row for value in ("400 N", "80 N·s", "0/100"))
