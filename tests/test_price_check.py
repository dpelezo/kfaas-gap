"""The price check (no network: a fake price list), and the dollar cap in the paid workflows."""

import pathlib
import re
import subprocess
import sys
import textwrap

import pytest
from tools.price_check import main, prices, report

LIST = {
    "data": {
        "endpoints": [
            {"provider_name": "Dear", "pricing": {"prompt": "0.0000003", "completion": "0.0000012"}},
            {"provider_name": "Cheap", "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}},
            {"provider_name": "Mid", "pricing": {"prompt": "0.0000002", "completion": "0.0000008"}},
            {"provider_name": "Broken", "pricing": {"prompt": "n/a"}},
        ]
    }
}


def test_prices_are_read_per_endpoint_cheapest_first_and_unreadable_rows_named():
    assert prices(LIST) == (
        [("Cheap", 1e-7, 4e-7), ("Mid", 2e-7, 8e-7), ("Dear", 3e-7, 1.2e-6)],
        ["Broken"],
    )


def test_non_finite_or_negative_prices_count_as_unreadable():
    data = {
        "data": {
            "endpoints": [
                {"provider_name": "Inf", "pricing": {"prompt": "inf", "completion": "0"}},
                {"provider_name": "Neg", "pricing": {"prompt": "-1", "completion": "0"}},
                {"provider_name": "Ok", "pricing": {"prompt": "0.0000001", "completion": "0.0000004"}},
            ]
        }
    }
    assert prices(data) == ([("Ok", 1e-7, 4e-7)], ["Inf", "Neg"])


def test_the_report_says_which_endpoints_it_left_out():
    text = report("m/x", 1_000_000, 1.0, 0.1, fetch=lambda url: LIST)
    assert "1 more listed without readable prices, left out of the range below: Broken" in text


def test_the_report_prices_the_whole_budget_at_the_cheapest_median_and_dearest():
    text = report("m/x", 1_000_000, 1.0, 0.1, fetch=lambda url: LIST)
    assert "m/x: 3 endpoints" in text
    # 1M tokens: 0.9 x prompt + 0.1 x completion per token
    assert "$0.1300 cheapest, $0.2600 median, $0.3900 dearest; the cost cap is $1.00" in text
    assert "may stop at the cap" not in text


def test_the_report_warns_when_the_budget_could_cost_more_than_the_cap():
    text = report("m/x", 10_000_000, 1.0, 0.1, fetch=lambda url: LIST)
    assert "the run may stop at the cap" in text


def test_the_model_goes_in_the_url():
    seen = []
    report("deepseek/deepseek-v4.1-flash", 1, 1.0, 0.1, fetch=lambda url: seen.append(url) or LIST)
    assert seen == ["https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints"]


@pytest.mark.parametrize("data", [{}, {"data": {"endpoints": []}}, {"data": None}])
def test_no_prices_is_reported_not_fatal(data):
    assert "price check unavailable" in report("m/x", 1, 1.0, 0.1, fetch=lambda url: data)


def test_a_fetch_failure_is_reported_not_fatal():
    def fail(url):
        raise OSError("blocked")

    assert report("m/x", 1, 1.0, 0.1, fetch=fail) == (
        "price check unavailable for m/x: OSError; the run's cost cap still applies"
    )


def test_the_completion_share_must_be_a_fraction():
    with pytest.raises(SystemExit, match="from 0 to 1"):
        main(["m/x", "1", "1.0", "1.5"])


# ---- the workflows ----


WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github" / "workflows"
PAID = {
    "agent.yml": "Run the agent on the split's questions",
    "detect.yml": "Run the detector",
    "evaluate.yml": "Judge the answers through the budget proxy",
    "fix-units.yml": "Draft units from the cited documents (prints counts only)",
}


@pytest.mark.parametrize("name", sorted(PAID))
def test_every_paid_workflow_has_a_dollar_cap_and_prints_prices_first(name):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    assert re.search(r"(?m)^      max_usd:\n        description: .*\n        default: \"\d+\.\d\d\"$", text)
    paid = text.index(f"- name: {PAID[name]}")
    price = text.index("- name: Print current prices")
    assert price < paid
    assert "tools/price_check.py" in text[price:paid]
    step = text[paid : text.index("\n      - ", paid + 10)]
    if name == "evaluate.yml":
        assert '--max-usd "$MAX_USD"' in step
    else:
        assert "LLM_COST_CAP_USD: ${{ inputs.max_usd }}" in step


@pytest.mark.parametrize("name", sorted(PAID))
@pytest.mark.parametrize(
    ("value", "ok"),
    [("0.50", True), ("20", True), ("0.01", True), ("0", False), ("21", False), ("x", False), ("", False)],
)
def test_the_cap_is_checked_before_anything_runs(name, value, ok):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    check = text[text.index("- name: Check inputs") :]
    script = textwrap.dedent(check.split("<<'EOF'\n", 1)[1].split("\n          EOF", 1)[0])
    script = script[script.index('max_usd = os.environ.get("MAX_USD", "")') :]
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import os\n" + script],
        env={"MAX_USD": value, "PATH": ""},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is ok, result.stderr
