"""Verify offline candidate ranking and paired performance evidence."""

import hashlib
import math
import statistics

from .contracts import (
    EQUIVALENCE_FRACTION,
    FORMAL_BOOTSTRAP_RESAMPLES,
    FORMAL_BOOTSTRAP_SEED,
    MIN_SELECTION_TRIALS,
    PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE,
    PROMOTION_MIN_FPS_RATIO,
    TackerProfileError,
    _canonical_json,
    _is_finite_number,
)


def _same_finite_number(actual, expected, label):
    if not _is_finite_number(actual) or not math.isclose(
        float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12
    ):
        raise TackerProfileError("{} disagrees with whole-run trials".format(label))
    return float(actual)


def _percentile(sorted_values, probability):
    if not sorted_values:
        raise TackerProfileError("cannot compute an empty bootstrap percentile")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight
    )


class _DeterministicGenerator(object):
    """Version-independent SHA-256 sampler shared with Phase-1 admission."""

    def __init__(self, seed, label):
        self._key = _canonical_json({"seed": seed, "label": label})
        self._counter = 0

    def index(self, stop):
        material = self._key + self._counter.to_bytes(16, byteorder="big")
        self._counter += 1
        return int.from_bytes(hashlib.sha256(material).digest(), "big") % stop


def _paired_bootstrap_interval(
    candidate_values, reference_values, resamples, seed, label
):
    """Recompute the paired-round ratio-of-medians bootstrap interval."""

    if (
        not candidate_values
        or len(candidate_values) != len(reference_values)
        or type(resamples) is not int
        or resamples <= 0
        or type(seed) is not int
    ):
        raise TackerProfileError("paired bootstrap metadata is invalid")
    generator = _DeterministicGenerator(seed, label)
    count = len(candidate_values)
    values = []
    for _ in range(resamples):
        indices = [generator.index(count) for _ in range(count)]
        values.append(
            statistics.median(candidate_values[index] for index in indices)
            / statistics.median(reference_values[index] for index in indices)
        )
    values.sort()
    return _percentile(values, 0.025), _percentile(values, 0.975)


def _performance_by_round(candidate):
    """Return a sealed round -> FPS mapping for one eligible candidate."""

    variant_id = candidate["variant_id"]
    performance = candidate["performance"]
    trials = [float(value) for value in performance["throughput_fps_trials"]]
    trial_count = performance.get("trial_count")
    if type(trial_count) is not int or trial_count != len(trials):
        raise TackerProfileError(
            "candidate {} trial_count disagrees with FPS trials".format(variant_id)
        )
    if trial_count < MIN_SELECTION_TRIALS:
        raise TackerProfileError(
            "candidate {} requires at least {} whole-run trials".format(
                variant_id, MIN_SELECTION_TRIALS
            )
        )
    rounds = performance.get("round_indices")
    if (
        not isinstance(rounds, list)
        or len(rounds) != trial_count
        or any(type(value) is not int or value < 0 for value in rounds)
        or len(set(rounds)) != len(rounds)
    ):
        raise TackerProfileError(
            "candidate {} requires one unique round index per FPS trial".format(
                variant_id
            )
        )
    return list(rounds), dict(zip(rounds, trials))


def _validate_paired_promotion_evidence(comparison, challenger, incumbent):
    """Validate and independently recompute one challenger comparison."""

    if not isinstance(comparison, dict):
        raise TackerProfileError("promotion paired_comparison must be an object")
    challenger_name = challenger.get("benchmark_candidate_name")
    incumbent_name = incumbent.get("benchmark_candidate_name")
    if not isinstance(challenger_name, str) or not challenger_name:
        raise TackerProfileError(
            "candidate {} benchmark_candidate_name is required".format(
                challenger["variant_id"]
            )
        )
    if not isinstance(incumbent_name, str) or not incumbent_name:
        raise TackerProfileError(
            "candidate {} benchmark_candidate_name is required".format(
                incumbent["variant_id"]
            )
        )
    if (
        comparison.get("candidate") != challenger_name
        or comparison.get("reference") != incumbent_name
    ):
        raise TackerProfileError(
            "promotion paired comparison names the wrong candidate/reference"
        )

    challenger_rounds, challenger_by_round = _performance_by_round(challenger)
    incumbent_rounds, incumbent_by_round = _performance_by_round(incumbent)
    rounds = comparison.get("round_indices")
    if rounds != challenger_rounds or rounds != incumbent_rounds:
        raise TackerProfileError(
            "promotion paired comparison must cover every shared FPS round"
        )
    challenger_values = [challenger_by_round[index] for index in rounds]
    incumbent_values = [incumbent_by_round[index] for index in rounds]
    expected_ratios = [
        challenger_value / incumbent_value
        for challenger_value, incumbent_value in zip(
            challenger_values, incumbent_values
        )
    ]
    ratios = comparison.get("paired_fps_ratios")
    if (
        not isinstance(ratios, list)
        or len(ratios) != len(expected_ratios)
        or any(not _is_finite_number(value) or float(value) <= 0.0 for value in ratios)
        or any(
            not math.isclose(
                float(actual), expected, rel_tol=1e-12, abs_tol=1e-12
            )
            for actual, expected in zip(ratios, expected_ratios)
        )
    ):
        raise TackerProfileError(
            "promotion paired FPS ratios disagree with whole-run trials"
        )
    expected_ratio = (
        float(challenger["performance"]["median_throughput_fps"])
        / float(incumbent["performance"]["median_throughput_fps"])
    )
    ratio = _same_finite_number(
        comparison.get("median_fps_ratio"),
        expected_ratio,
        "promotion median_fps_ratio",
    )
    _same_finite_number(
        comparison.get("median_paired_fps_ratio"),
        statistics.median(expected_ratios),
        "promotion median_paired_fps_ratio",
    )

    interval = comparison.get("paired_bootstrap_95_ci")
    if not isinstance(interval, dict):
        raise TackerProfileError(
            "promotion paired_bootstrap_95_ci must be an object"
        )
    lower = interval.get("lower")
    upper = interval.get("upper")
    if (
        not _is_finite_number(lower)
        or float(lower) <= 0.0
        or not _is_finite_number(upper)
        or float(upper) <= 0.0
        or float(lower) > float(upper)
    ):
        raise TackerProfileError("promotion paired bootstrap interval is invalid")
    if not _is_finite_number(interval.get("confidence")) or not math.isclose(
        float(interval["confidence"]), 0.95, rel_tol=0.0, abs_tol=1e-15
    ):
        raise TackerProfileError("promotion paired bootstrap confidence must be 0.95")
    for key, expected in (
        ("statistic", "median(candidate_fps)/median(reference_fps)"),
        ("resampling_unit", "paired_round"),
        ("percentile_method", "linear_type_7"),
    ):
        if interval.get(key) != expected:
            raise TackerProfileError(
                "promotion paired bootstrap {} changed".format(key)
            )
    resamples = interval.get("resamples")
    seed = interval.get("seed")
    if (
        resamples != FORMAL_BOOTSTRAP_RESAMPLES
        or seed != FORMAL_BOOTSTRAP_SEED
    ):
        raise TackerProfileError(
            "promotion paired bootstrap must use 10000 resamples and seed 0"
        )
    if comparison.get("derived_by_inverting_reported_comparison") is True:
        reverse_lower, reverse_upper = _paired_bootstrap_interval(
            incumbent_values,
            challenger_values,
            resamples,
            seed,
            "{}-vs-{}".format(incumbent_name, challenger_name),
        )
        expected_lower = 1.0 / reverse_upper
        expected_upper = 1.0 / reverse_lower
    else:
        expected_lower, expected_upper = _paired_bootstrap_interval(
            challenger_values,
            incumbent_values,
            resamples,
            seed,
            "{}-vs-{}".format(challenger_name, incumbent_name),
        )
    lower = _same_finite_number(
        lower, expected_lower, "promotion paired bootstrap lower"
    )
    _same_finite_number(
        upper, expected_upper, "promotion paired bootstrap upper"
    )
    return ratio, lower


def _validate_promotion_criterion(criterion, observed, required_key, required):
    if not isinstance(criterion, dict):
        raise TackerProfileError("promotion criterion must be an object")
    _same_finite_number(
        criterion.get("observed"), observed, "promotion criterion observed value"
    )
    _same_finite_number(
        criterion.get(required_key), required, "promotion criterion requirement"
    )


def _validate_promotion_evaluation(
    evaluation, challenger, incumbent, two_stream
):
    if not isinstance(evaluation, dict):
        raise TackerProfileError("promotion candidate evaluation must be an object")
    if evaluation.get("candidate_variant_id") != challenger["variant_id"]:
        raise TackerProfileError("promotion candidate evaluation changed order")
    if type(evaluation.get("passed")) is not bool:
        raise TackerProfileError("promotion candidate evaluation passed must be boolean")
    ratio, ci_lower = _validate_paired_promotion_evidence(
        evaluation.get("paired_comparison"), challenger, incumbent
    )
    challenger_fps = float(
        challenger["performance"]["median_throughput_fps"]
    )
    incumbent_fps = float(incumbent["performance"]["median_throughput_fps"])
    two_stream_fps = float(two_stream["performance"]["median_throughput_fps"])
    ratio_passed = ratio >= PROMOTION_MIN_FPS_RATIO
    ci_passed = ci_lower > PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE
    floor_ratios = {
        "two_stream": challenger_fps / two_stream_fps,
        incumbent["variant_id"]: challenger_fps / incumbent_fps,
    }
    floor_passed = all(value >= 1.0 for value in floor_ratios.values())
    expected_passed = ratio_passed and ci_passed and floor_passed
    if evaluation["passed"] != expected_passed:
        raise TackerProfileError(
            "promotion candidate pass result disagrees with recomputed gates"
        )

    criteria = evaluation.get("criteria")
    if not isinstance(criteria, dict):
        raise TackerProfileError("promotion evaluation criteria must be an object")
    ratio_criterion = criteria.get("median_fps_ratio")
    _validate_promotion_criterion(
        ratio_criterion, ratio, "required_min", PROMOTION_MIN_FPS_RATIO
    )
    if ratio_criterion.get("passed") is not ratio_passed:
        raise TackerProfileError("promotion ratio criterion result changed")
    ci_criterion = criteria.get("paired_bootstrap_95_ci_lower")
    _validate_promotion_criterion(
        ci_criterion,
        ci_lower,
        "required_strictly_greater_than",
        PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE,
    )
    if ci_criterion.get("passed") is not ci_passed:
        raise TackerProfileError("promotion bootstrap criterion result changed")
    floor_criterion = criteria.get("baseline_fps_ratios")
    if not isinstance(floor_criterion, dict):
        raise TackerProfileError(
            "promotion baseline_fps_ratios criterion must be an object"
        )
    observed_floor = floor_criterion.get("observed")
    if not isinstance(observed_floor, dict) or set(observed_floor) != set(floor_ratios):
        raise TackerProfileError("promotion baseline FPS ratio set changed")
    for baseline_id, expected in floor_ratios.items():
        _same_finite_number(
            observed_floor.get(baseline_id),
            expected,
            "promotion baseline {} FPS ratio".format(baseline_id),
        )
    _same_finite_number(
        floor_criterion.get("required_min"),
        1.0,
        "promotion baseline FPS requirement",
    )
    if floor_criterion.get("passed") is not floor_passed:
        raise TackerProfileError("promotion baseline FPS criterion result changed")
    return expected_passed, ratio, ci_lower


def _validate_v2_selection(selection, candidates, selected_variant_id):
    """Recompute ranking, equivalence and every incumbent-promotion gate."""

    by_id = {candidate["variant_id"]: candidate for candidate in candidates}
    eligible = [
        candidate
        for candidate in candidates
        if candidate["correctness"]["valid"]
    ]
    if not eligible:
        raise TackerProfileError("selection has no correctness-valid candidate")
    if any(candidate.get("performance") is None for candidate in eligible):
        raise TackerProfileError(
            "every correctness-valid candidate requires whole-run performance"
        )

    benchmark_names = []
    shared_rounds = None
    for candidate in eligible:
        benchmark_name = candidate.get("benchmark_candidate_name")
        if not isinstance(benchmark_name, str) or not benchmark_name:
            raise TackerProfileError(
                "candidate {} benchmark_candidate_name is required".format(
                    candidate["variant_id"]
                )
            )
        benchmark_names.append(benchmark_name)
        rounds, _ = _performance_by_round(candidate)
        if shared_rounds is None:
            shared_rounds = rounds
        elif rounds != shared_rounds:
            raise TackerProfileError(
                "correctness-valid candidates must share the same paired rounds"
            )
    if len(benchmark_names) != len(set(benchmark_names)):
        raise TackerProfileError(
            "correctness-valid candidates require unique benchmark_candidate_name values"
        )

    ranking = sorted(
        eligible,
        key=lambda candidate: (
            -float(candidate["performance"]["median_throughput_fps"]),
            candidate["benchmark_candidate_name"],
        ),
    )
    ranking_ids = [candidate["variant_id"] for candidate in ranking]
    if selection.get("global_median_fps_ranking") != ranking_ids:
        raise TackerProfileError(
            "selection ranking disagrees with correctness-valid median FPS"
        )
    if selection.get("eligible_variant_ids") != ranking_ids:
        raise TackerProfileError(
            "selection eligible_variant_ids disagrees with ranking"
        )
    ineligible = selection.get("ineligible_variant_ids")
    expected_ineligible = {
        candidate["variant_id"]
        for candidate in candidates
        if not candidate["correctness"]["valid"]
    }
    if (
        not isinstance(ineligible, list)
        or len(ineligible) != len(set(ineligible))
        or set(ineligible) != expected_ineligible
    ):
        raise TackerProfileError(
            "selection ineligible_variant_ids disagrees with correctness"
        )
    experimental_id = selection.get("experimental_winner_variant_id")
    if experimental_id != ranking_ids[0]:
        raise TackerProfileError(
            "experimental winner is not the global median FPS argmax"
        )
    top_fps = float(ranking[0]["performance"]["median_throughput_fps"])
    equivalent_ids = [
        candidate["variant_id"]
        for candidate in ranking
        if (
            top_fps
            - float(candidate["performance"]["median_throughput_fps"])
        )
        / top_fps
        <= EQUIVALENCE_FRACTION
    ]
    equivalence = selection.get("equivalence")
    if not isinstance(equivalence, dict):
        raise TackerProfileError("selection.equivalence must be an object")
    fraction = equivalence.get("fraction")
    if not _is_finite_number(fraction) or not math.isclose(
        float(fraction), EQUIVALENCE_FRACTION, rel_tol=0.0, abs_tol=1e-15
    ):
        raise TackerProfileError("selection equivalence fraction must be 0.005")

    def preference_key(candidate):
        metadata = candidate.get("selection_metadata", {})
        if not isinstance(metadata, dict):
            raise TackerProfileError(
                "candidate selection_metadata must be an object"
            )
        key = []
        for name in (
            "abi_complexity",
            "peak_memory_bytes",
            "registers_per_thread",
            "shared_memory_bytes",
        ):
            value = metadata.get(name)
            if value is not None and (
                not _is_finite_number(value) or float(value) < 0.0
            ):
                raise TackerProfileError(
                    "candidate selection metadata must be finite and non-negative"
                )
            key.append((1, 0.0) if value is None else (0, float(value)))
        key.append(candidate["benchmark_candidate_name"])
        return tuple(key)

    preferred_equivalent = sorted(
        (by_id[variant_id] for variant_id in equivalent_ids),
        key=preference_key,
    )
    preferred_ids = [candidate["variant_id"] for candidate in preferred_equivalent]
    recorded_equivalent = equivalence.get(
        "candidate_variant_ids_in_preference_order",
        equivalence.get("candidates", equivalence.get("equivalent_variant_ids")),
    )
    if recorded_equivalent != preferred_ids:
        raise TackerProfileError(
            "selection equivalence preference disagrees with candidate resources"
        )
    preferred_id = equivalence.get(
        "preferred_variant_id", equivalence.get("preferred_candidate")
    )
    if preferred_id != preferred_ids[0]:
        raise TackerProfileError("selection preferred equivalent candidate changed")
    if selection.get("deployment_winner_variant_id") != selected_variant_id:
        raise TackerProfileError(
            "selected_variant_id disagrees with deployment winner"
        )

    incumbent_id = selection.get("incumbent_variant_id")
    if (
        not isinstance(incumbent_id, str)
        or incumbent_id not in by_id
        or by_id[incumbent_id]["execution_mode"] != "tacker"
    ):
        raise TackerProfileError(
            "selection incumbent_variant_id must identify a Tacker candidate"
        )
    promotion = selection.get("promotion")
    if not isinstance(promotion, dict) or type(promotion.get("passed")) is not bool:
        raise TackerProfileError("selection.promotion.passed must be boolean")
    _same_finite_number(
        promotion.get("minimum_median_fps_ratio"),
        PROMOTION_MIN_FPS_RATIO,
        "selection promotion minimum_median_fps_ratio",
    )
    _same_finite_number(
        promotion.get("minimum_bootstrap_lower_exclusive"),
        PROMOTION_MIN_BOOTSTRAP_LOWER_EXCLUSIVE,
        "selection promotion minimum_bootstrap_lower_exclusive",
    )
    if promotion.get("incumbent_variant_id") != incumbent_id:
        raise TackerProfileError(
            "selection promotion incumbent disagrees with selection"
        )

    incumbent = by_id[incumbent_id]
    selected = by_id[selected_variant_id]
    two_stream = by_id["two_stream"]
    selected_fps = float(selected["performance"]["median_throughput_fps"])
    two_stream_fps = float(
        two_stream["performance"]["median_throughput_fps"]
    )
    # This floor applies before every early-return case, including a retained
    # incumbent and an invalid-incumbent replacement.
    if selected_fps < two_stream_fps:
        raise TackerProfileError("deployment winner is slower than two_stream")

    if not incumbent["correctness"]["valid"]:
        replacements = [
            variant_id
            for variant_id in preferred_ids
            if float(by_id[variant_id]["performance"]["median_throughput_fps"])
            >= two_stream_fps
        ]
        if not replacements or selected_variant_id != replacements[0]:
            raise TackerProfileError(
                "invalid incumbent replacement disagrees with the two_stream floor"
            )
        if promotion.get("candidate_evaluations") != []:
            raise TackerProfileError(
                "invalid incumbent replacement must not claim bootstrap evaluations"
            )
        if (
            promotion.get("challenger_variant_id") != selected_variant_id
            or promotion.get("decision")
            != "selected_best_valid_candidate_incumbent_invalid"
            or promotion["passed"] is not True
            or promotion.get("required") is not True
        ):
            raise TackerProfileError(
                "invalid incumbent replacement decision is not sealed"
            )
        return

    incumbent_rounds, _ = _performance_by_round(incumbent)
    if incumbent_rounds != shared_rounds:
        raise TackerProfileError("incumbent does not share the paired FPS rounds")
    evaluation_ids = [
        variant_id for variant_id in preferred_ids if variant_id != incumbent_id
    ]
    evaluations = promotion.get("candidate_evaluations")
    if not isinstance(evaluations, list) or len(evaluations) != len(evaluation_ids):
        raise TackerProfileError(
            "promotion candidate evaluations must cover every equivalent challenger"
        )
    recomputed = {}
    passing_ids = []
    for variant_id, evaluation in zip(evaluation_ids, evaluations):
        challenger = by_id[variant_id]
        passed, ratio, ci_lower = _validate_promotion_evaluation(
            evaluation, challenger, incumbent, two_stream
        )
        recomputed[variant_id] = {
            "evaluation": evaluation,
            "ratio": ratio,
            "ci_lower": ci_lower,
        }
        if passed:
            passing_ids.append(variant_id)

    summary_id = None
    if passing_ids:
        expected_selected_id = passing_ids[0]
        expected_decision = "promoted_equivalent_challenger"
        expected_passed = True
        expected_required = True
        summary_id = expected_selected_id
    elif experimental_id == incumbent_id:
        expected_selected_id = incumbent_id
        expected_decision = "incumbent_is_global_winner"
        expected_passed = True
        expected_required = False
    else:
        expected_selected_id = incumbent_id
        expected_decision = "retained_incumbent"
        expected_passed = False
        expected_required = preferred_id != incumbent_id
        if evaluation_ids:
            summary_id = (
                preferred_id if preferred_id in recomputed else evaluation_ids[0]
            )

    if selected_variant_id != expected_selected_id:
        raise TackerProfileError(
            "deployment winner disagrees with recomputed incumbent promotion"
        )
    if (
        promotion["passed"] is not expected_passed
        or promotion.get("decision") != expected_decision
        or promotion.get("required") is not expected_required
    ):
        raise TackerProfileError(
            "selection promotion decision disagrees with recomputed gates"
        )
    expected_challenger_id = (
        summary_id
        if summary_id is not None
        else incumbent_id
    )
    if promotion.get("challenger_variant_id") != expected_challenger_id:
        raise TackerProfileError(
            "selection promotion challenger disagrees with recomputed gates"
        )

    if summary_id is None:
        for key in (
            "paired_comparison",
            "median_fps_ratio",
            "paired_bootstrap_95_ci_lower",
            "criteria",
        ):
            if key in promotion:
                raise TackerProfileError(
                    "incumbent-winner promotion contains unexpected {}".format(key)
                )
        return

    summary = recomputed[summary_id]
    evaluation = summary["evaluation"]
    if promotion.get("paired_comparison") != evaluation["paired_comparison"]:
        raise TackerProfileError(
            "selection promotion comparison disagrees with candidate evaluation"
        )
    if promotion.get("criteria") != evaluation["criteria"]:
        raise TackerProfileError(
            "selection promotion criteria disagree with candidate evaluation"
        )
    _same_finite_number(
        promotion.get("median_fps_ratio"),
        summary["ratio"],
        "selection promotion median_fps_ratio",
    )
    _same_finite_number(
        promotion.get("paired_bootstrap_95_ci_lower"),
        summary["ci_lower"],
        "selection promotion paired_bootstrap_95_ci_lower",
    )
