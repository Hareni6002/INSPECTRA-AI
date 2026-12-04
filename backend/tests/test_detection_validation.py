from backend.services.detection_validation import validate_candidate


def test_low_confidence_edge_touching_rebar_candidate_is_rejected():
    result = validate_candidate({
        "model_id": "group4_rc_damage_segmenter",
        "native_class_name": "rebar_corrosion",
        "confidence": 35.29,
        "box_xyxy": [0, 0.34, 412.53, 240.83],
        "segmentation": {"mask_area_ratio": 0.179581},
    }, 640, 640)
    assert result["validation_status"] == "rejected"
    assert "confidence_below_45%_class_gate" in result["validation_reasons"]
    assert "low_confidence_edge_touching_candidate" in result["validation_reasons"]


def test_genuine_high_confidence_rebar_candidate_can_pass_operational_gate():
    result = validate_candidate({
        "model_id": "group4_rc_damage_segmenter",
        "native_class_name": "rebar_corrosion",
        "confidence": 70.0,
        "box_xyxy": [80, 80, 260, 220],
        "segmentation": {"mask_area_ratio": 0.05},
    }, 640, 640)
    assert result["validation_status"] == "accepted"


def test_vegetation_model_cannot_map_to_corrosion():
    result = validate_candidate({
        "model_id": "vegetation_wall_detector",
        "native_class_name": "vegetation",
        "confidence": 80.0,
        "box_xyxy": [20, 20, 300, 300],
    }, 640, 640)
    assert result["validation_status"] == "accepted"
    assert result["validation_rule"]["native_class_name"] == "vegetation"
