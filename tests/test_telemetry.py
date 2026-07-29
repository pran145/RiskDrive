from riskdrive.telemetry import action_name, risk_level


def test_action_name_uses_highway_labels() -> None:
    assert action_name(0) == "Lane left"
    assert action_name(4) == "Brake"
    assert action_name(99) == "Action 99"


def test_risk_level_prioritizes_near_collision() -> None:
    assert risk_level({"near_collision": True}) == "Danger"


def test_risk_level_uses_ttc_and_gap_thresholds() -> None:
    assert risk_level({"time_to_collision": 2.0}) == "Danger"
    assert risk_level({"time_to_collision": 4.0}) == "Caution"
    assert risk_level({"nearest_ahead_gap": 15.0}) == "Caution"
    assert (
        risk_level(
            {
                "near_collision": False,
                "time_to_collision": None,
                "nearest_ahead_gap": 30.0,
            }
        )
        == "Safe"
    )
