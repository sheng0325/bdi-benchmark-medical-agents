from bdi_pilot_grid_search import _constraint_pass, _objective_score


def test_objective_score_increases_with_better_balance() -> None:
    low = {
        "evidence_link_rate": 0.70,
        "belief_avg_per_turn": 4.0,
        "unsupported_belief_rate": 0.40,
    }
    high = {
        "evidence_link_rate": 0.84,
        "belief_avg_per_turn": 6.0,
        "unsupported_belief_rate": 0.22,
    }
    low_score, _ = _objective_score(low)
    high_score, belief_avg_norm = _objective_score(high)
    assert high_score > low_score
    assert 0.0 <= belief_avg_norm <= 1.0


def test_constraint_pass_checks_a_track_thresholds() -> None:
    metrics_ok = {
        "evidence_link_rate": 0.83,
        "belief_avg_per_turn": 5.6,
        "unsupported_belief_rate": 0.27,
        "belief_drop_rate": 0.21,
    }
    metrics_bad = {
        "evidence_link_rate": 0.80,
        "belief_avg_per_turn": 5.8,
        "unsupported_belief_rate": 0.27,
        "belief_drop_rate": 0.21,
    }
    assert all(_constraint_pass(metrics_ok).values())
    assert not all(_constraint_pass(metrics_bad).values())
