"""CLI planning stays separate from observed-pilot effect diagnostics."""

import json

import numpy as np
import pytest

from eval_power import clustered_se, correlation, paired_variance, required_items, unpaired_variance
from eval_power.cli import main


@pytest.fixture
def pilot_path(tmp_path):
    path = tmp_path / "pilot.npy"
    # Nonzero variances but zero observed mean difference.
    np.save(path, np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]], dtype=np.uint8))
    return path


def test_direct_variance_json(capsys):
    assert main(["--difference", ".01", "--variance", ".15"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items_per_model"] == required_items(0.01, 0.15)
    assert result["difference"] == 0.01
    assert result["variance"] == 0.15
    assert result["alpha"] == 0.05 and result["target_power"] == 0.8
    assumptions = " ".join(result["assumptions"])
    assert "Gaussian approximation" in assumptions
    assert "not exact binary-test power" in assumptions
    assert "transfers" in assumptions and "items per model" in assumptions
    assert "IID" in assumptions


def test_budget_is_per_model_and_does_not_cap_the_plan(capsys):
    args = ["--difference", "-.05", "--variance", ".15", "--alpha", ".1", "--power", ".9"]
    main(args)
    plan = json.loads(capsys.readouterr().out)
    n = plan["items_per_model"]
    for available in (n - 1, n):
        main([*args, "--budget", str(available)])
        result = json.loads(capsys.readouterr().out)
        assert result["items_per_model"] == n
        budget = result["budget"]["supplied"]
        assert (budget["power"] >= 0.9) == (available == n)
        assert (budget["minimum_detectable_difference"] <= 0.05) == (available == n)


def test_budget_preserves_zero_variance_and_impossible_gap(tmp_path, capsys):
    path = tmp_path / "same.npy"
    np.save(path, [[1, 1], [1, 1]])
    main(["--difference", ".1", "--pilot", str(path), "--budget", "1"])
    budget = json.loads(capsys.readouterr().out)["budget"]
    assert budget["paired"] is None and budget["unpaired"] is None
    assert budget["bound"]["minimum_detectable_difference"] > 1
    assert 0 < budget["bound"]["power"] < 0.8


@pytest.mark.parametrize("gap", [".05", "-.05"])
def test_one_loss_cannot_support_a_five_point_variance_projection(gap, tmp_path, capsys):
    path = tmp_path / "rare.npy"
    np.save(path, [[1, 1]] * 63 + [[1, 0]])
    main(["--pilot", str(path), "--difference", gap, "--budget", "50"])
    result = json.loads(capsys.readouterr().out)
    assert result["paired_variance"] == pytest.approx(1 / 64)
    assert result["unpaired_variance"] == pytest.approx(63 / 64**2)
    for rule in ("paired", "unpaired"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None
        assert any(
            f"The {rule} plan is null" in note and "0.0475" in note
            for note in result["assumptions"]
        )
    assert result["bound_items_per_model"] == 227
    assert result["budget"]["bound"]["power"] == pytest.approx(0.2609, abs=0.0001)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("n", [400, 800, 2000, 10000])
def test_complementary_pilots_agree_at_independent_variance_limit(tmp_path, capsys, sign, n):
    pilot = np.zeros((n, 2), dtype=np.uint8)
    pilot[-1, 1] = 1
    path = tmp_path / "endpoint.npy"
    for offset in (-1e-7, 0.0, 1e-7):
        gap = sign * (1 / n + offset)
        estimates = []
        for rows in (pilot, 1 - pilot):
            np.save(path, rows)
            main(["--pilot", str(path), f"--difference={gap}", "--budget", "3132"])
            result = json.loads(capsys.readouterr().out)
            assert result["unpaired_variance"] == (n - 1) / (n * n)
            estimates.append((result["unpaired_items_per_model"], result["budget"]["unpaired"]))
        assert estimates[0] == estimates[1]
        count, budget = estimates[0]
        if offset > 0:
            assert count is None and budget is None
        else:
            assert count > 0 and 0 < budget["power"] < 1
            if n == 400 and offset == 0:
                assert count == 3132 and budget["power"] == pytest.approx(0.800038, abs=1e-6)


@pytest.mark.parametrize(
    "n,last,gap,allowed",
    [
        (1250, [0, 0], 9992000, [False, True, True]),  # d(1-d)
        (800, [0, 1], 9975000, [True, True, False]),  # (1-d²)/2
    ],
)
@pytest.mark.parametrize("sign", ["", "-"])
def test_independent_near_unit_endpoints(n, last, gap, allowed, sign, tmp_path, capsys):
    pilot = np.array([[1, 0]] * (n - 1) + [last], dtype=np.uint8)
    path = tmp_path / "near-unit.npy"
    for rows in (pilot, 1 - pilot, pilot[:, ::-1]):
        np.save(path, rows)
        for i, feasible in enumerate(allowed):
            target = f"{sign}0.{gap - 1 + i}"
            main(["--pilot", str(path), "--difference", target, "--budget", "1"])
            result = json.loads(capsys.readouterr().out)
            assert result["unpaired_items_per_model"] == (1 if feasible else None)
            if feasible:
                assert result["budget"]["unpaired"]["power"] >= 0.8
            else:
                assert result["budget"]["unpaired"] is None


@pytest.mark.parametrize(
    "pilot,gap,rule",
    [
        ([[1, 0]] * 1249 + [[0, 0]], ".999199999999999995", "unpaired"),
        ([[1, 0]] * 799 + [[0, 1]], ".99750000000000001", "unpaired"),
        ([[0, 0], [1, 1]], "0.000000059604644775390625", "unpaired"),
        ([[1, 0], [0, 1], [0, 0]], "0.000000059604644775390625", "paired"),
    ],
)
def test_infeasible_just_outside_an_exact_endpoint(pilot, gap, rule, tmp_path, capsys):
    path = tmp_path / "outside.npy"
    np.save(path, pilot)
    main(["--pilot", str(path), "--difference", gap, "--budget", "100"])
    result = json.loads(capsys.readouterr().out)
    assert result[f"{rule}_items_per_model"] is None
    assert result["budget"][rule] is None


@pytest.mark.parametrize(
    "gap,allowed",
    [
        ("0.7286616274802475", True),
        ("0.72866162748024755", False),
        ("0.7286616274802476", False),
        ("-7.2866162748024755e-1", False),
    ],
)
def test_disagreement_bound_uses_the_entered_decimal(tmp_path, capsys, gap, allowed):
    path = tmp_path / "two-of-six.npy"
    np.save(path, [[0, 1]] * 2 + [[0, 0]] * 4)
    main(["--pilot", str(path), f"--difference={gap}", "--budget", "10"])
    result = json.loads(capsys.readouterr().out)
    assert result["difference_decimal"] == ("-0.72866162748024755" if gap.startswith("-") else gap)
    for rule, count in (("paired", 4), ("bound", 11)):
        assert result[f"{rule}_items_per_model"] == (count if allowed else None)
        if allowed:
            assert (result["budget"][rule]["power"] >= 0.8) == (count <= 10)
        else:
            assert result["budget"][rule] is None
    assert result["unpaired_items_per_model"] == 4
    assert result["budget"]["unpaired"]["power"] > 0.8


@pytest.mark.parametrize(
    "pilot,gap",
    [
        ([[0, 0]] * 100 + [[1, 1]] * 29, str(1 - 0.05 ** (1 / 129))),
        ([[0, 1]] * 19 + [[1, 0]] * 18 + [[1, 1]] * 10 + [[0, 0]] * 82, "0.35947961653555348"),
        ([[0, 1]] * 13 + [[1, 0]] * 12 + [[1, 1]] * 15 + [[0, 0]] * 89, "-0.26002940488549674"),
        ([[0, 1]] * 2 + [[0, 0]] * 4, "0.728661627480247500000000000000001"),
    ],
)
def test_unresolved_disagreement_is_not_a_plan_or_a_rejection(tmp_path, capsys, pilot, gap):
    path = tmp_path / "close.npy"
    np.save(path, pilot)
    main(["--pilot", str(path), "--difference", gap, "--budget", "10000"])
    result = json.loads(capsys.readouterr().out)
    notes = " ".join(result["assumptions"])
    assert "indeterminate" in notes and "exceeds the 95%" not in notes
    for rule in ("paired", "bound"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None
    assert result["unpaired_items_per_model"] > 0
    assert result["budget"]["unpaired"]["power"] > 0.8


def test_rare_disagreement_and_nearly_balanced_marginals(tmp_path, capsys):
    pilot = np.tile([[0, 0], [1, 1]], (500, 1))
    pilot[0, 0] = 1
    path = tmp_path / "rare.npy"
    np.save(path, pilot)
    args = ["--pilot", str(path), "--budget", "1000000000"]
    main([*args, "--difference", "-.005"])
    result = json.loads(capsys.readouterr().out)
    assert 0.004 < result["discordance_upper_95"] < 0.005
    assert result["paired_variance"] > 0
    assert result["unpaired_variance"] > (1 - 0.005**2) / 2
    for rule in ("paired", "bound", "unpaired"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None
    assert "exceeds the 95% upper bound" in " ".join(result["assumptions"])

    # The observed rate alone is not a hard ceiling on the population gap.
    main([*args, "--difference", ".004"])
    result = json.loads(capsys.readouterr().out)
    assert result["bound_items_per_model"] > 0
    assert result["budget"]["bound"]["minimum_detectable_difference"] < 0.004
    for rule in ("paired", "unpaired"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None


def test_disagreement_screen_does_not_block_feasible_independent_sets(tmp_path, capsys):
    path = tmp_path / "rare.npy"
    np.save(path, [[1, 1]] * 32 + [[0, 0]] * 95 + [[1, 0]])
    main(["--pilot", str(path), "--difference", ".05", "--budget", "2000"])
    result = json.loads(capsys.readouterr().out)
    assert result["discordance_upper_95"] < 0.05
    for rule in ("paired", "bound"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None
    assert result["unpaired_items_per_model"] > 0
    assert result["budget"]["unpaired"]["power"] > 0.8


@pytest.mark.parametrize(
    "pilot,rule,endpoint",
    [
        ([[1, 0]] + [[0, 0]] * 3, "paired", 0.25),
        ([[1, 0], [0, 1], [0, 0]] * 3, "paired", 0.75),
        ([[1, 0], [0, 0]] * 2, "unpaired", 0.25),
        ([[1, 1], [0, 1], [0, 1], [0, 0]], "unpaired", 0.375),
    ],
)
def test_binary_variance_endpoints_are_inclusive(pilot, rule, endpoint, tmp_path, capsys):
    path = tmp_path / "endpoint.npy"
    np.save(path, pilot)
    main(["--pilot", str(path), "--difference", "-.5", "--budget", "30"])
    result = json.loads(capsys.readouterr().out)
    assert result[f"{rule}_items_per_model"] == required_items(0.5, endpoint)
    assert result["budget"][rule]["power"] > 0.8


def test_paired_variance_below_one_can_still_exceed_the_target_maximum(pilot_path, capsys):
    main(["--pilot", str(pilot_path), "--difference", ".5", "--budget", "30"])
    result = json.loads(capsys.readouterr().out)
    assert 0.75 < result["paired_variance"] < 1
    assert result["paired_items_per_model"] is None
    assert result["budget"]["paired"] is None
    assert result["bound_items_per_model"] > 0


def test_all_disagreements_do_not_make_the_bound_a_point_variance(tmp_path, capsys):
    path = tmp_path / "opposite.npy"
    np.save(path, [[1, 0], [0, 1]])
    main(["--pilot", str(path), "--difference", ".5", "--budget", "30"])
    result = json.loads(capsys.readouterr().out)
    assert result["discordance_upper_95"] == 1
    assert result["bound_items_per_model"] == required_items(0.5, 1)
    assert result["budget"]["bound"]["power"] < 0.8
    for rule in ("paired", "unpaired"):
        assert result[f"{rule}_items_per_model"] is None
        assert result["budget"][rule] is None


def test_pilot_reports_both_variances_but_screens_at_explicit_target(pilot_path, capsys):
    assert main(["--difference", ".05", "--pilot", str(pilot_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    pilot = np.load(pilot_path)
    a, b = pilot[:, 0], pilot[:, 1]
    assert float(a.mean() - b.mean()) == 0
    assert result["difference"] == 0.05
    assert result["pilot_n"] == len(a)
    assert result["paired_variance"] == pytest.approx(paired_variance(a, b))
    assert result["unpaired_variance"] == pytest.approx(unpaired_variance(a, b))
    assert result["paired_items_per_model"] == required_items(0.05, paired_variance(a, b))
    assert result["unpaired_variance"] == 0.5  # only possible at a zero binary gap
    assert result["unpaired_items_per_model"] is None
    assert result["paired_correlation"] == pytest.approx(correlation(a, b))
    assert "items_per_model" not in result
    assert "observed_power" not in result
    assert any("not estimated from the pilot gap" in value for value in result["assumptions"])


def test_groups_report_cr1_without_cluster_item_count(pilot_path, tmp_path, capsys):
    group_path = tmp_path / "subjects.npy"
    groups = np.array(["anatomy", "anatomy", "math", "history", "history", "history"])
    np.save(group_path, groups)
    assert (
        main(["--difference", ".05", "--pilot", str(pilot_path), "--groups", str(group_path)]) == 0
    )
    result = json.loads(capsys.readouterr().out)
    pilot = np.load(pilot_path)
    assert result["group_count"] == 3
    assert result["cluster_se"] == pytest.approx(clustered_se(pilot[:, 0], pilot[:, 1], groups))
    assert "cluster_items_per_model" not in result
    assert any("do not extrapolate cluster sampling" in value for value in result["assumptions"])


def test_pilot_constant_marginal_reports_null_correlation(tmp_path, capsys):
    path = tmp_path / "constant.npy"
    np.save(path, [[0, 0], [0, 1], [0, 1], [0, 0]])
    main(["--difference", ".1", "--pilot", str(path)])
    assert json.loads(capsys.readouterr().out)["paired_correlation"] is None


def test_cli_custom_target_and_probabilities(capsys):
    main(["--difference", "-.2", "--variance", ".3", "--alpha", ".1", "--power", ".9"])
    result = json.loads(capsys.readouterr().out)
    assert result["difference"] == -0.2
    assert result["items_per_model"] == required_items(-0.2, 0.3, 0.1, 0.9)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--variance", ".15"],
        ["--difference", ".01"],
        ["--difference", "zero", "--variance", ".15"],
        ["--difference", "0", "--variance", ".15"],
        ["--difference", "1.1", "--variance", ".15"],
        ["--difference", "nan", "--variance", ".15"],
        ["--difference", "not-a-gap", "--variance", ".15"],
        ["--difference", "1.00000000000000001", "--variance", ".15"],
        ["--difference", "1e-900", "--variance", ".15"],
        ["--difference", ".01", "--variance", "0"],
        ["--difference", ".01", "--variance", "inf"],
        ["--difference", ".01", "--variance", ".15", "--budget", "0"],
        ["--difference", ".01", "--variance", ".15", "--budget", "-1"],
        ["--difference", ".01", "--variance", ".15", "--alpha", "0"],
        ["--difference", ".01", "--variance", ".15", "--power", "1"],
        ["--difference", ".01", "--variance", ".15", "--power", ".01"],
        ["--difference", ".01", "--variance", ".15", "--groups", "unused.npy"],
        ["--difference", ".01", "--variance", ".15", "--pilot", "unused.npy"],
    ],
)
def test_cli_invalid_arguments_are_errors_without_tracebacks(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "error:" in output.err
    assert "Traceback" not in output.err
    assert output.out == ""


def test_pilot_never_defaults_to_observed_difference(pilot_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--pilot", str(pilot_path)])
    assert exc.value.code == 2
    assert "--difference" in capsys.readouterr().err


@pytest.mark.parametrize(
    "pilot",
    [
        [0, 1],
        [[0, 1, 0], [1, 0, 1]],
        [[0, 2], [1, 0]],
        [[0, np.nan], [1, 0]],
        [[0, 1]],
    ],
)
def test_cli_refuses_invalid_pilots(pilot, tmp_path, capsys):
    path = tmp_path / "invalid.npy"
    np.save(path, np.asarray(pilot))
    with pytest.raises(SystemExit) as exc:
        main(["--difference", ".01", "--pilot", str(path)])
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "error:" in output.err and "Traceback" not in output.err
    assert output.out == ""


@pytest.mark.parametrize("groups", [["only"] * 6, ["a", "b"], [["a"]] * 6])
def test_cli_invalid_groups(pilot_path, tmp_path, groups, capsys):
    path = tmp_path / "groups.npy"
    np.save(path, np.asarray(groups))
    with pytest.raises(SystemExit) as exc:
        main(["--difference", ".01", "--pilot", str(pilot_path), "--groups", str(path)])
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("contents", [None, b"not a numpy array"])
def test_cli_missing_or_malformed_pilot(tmp_path, contents, capsys):
    path = tmp_path / "missing.npy"
    if contents is not None:
        path.write_bytes(contents)
    with pytest.raises(SystemExit) as exc:
        main(["--difference", ".01", "--pilot", str(path)])
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
