from backend.services.severity_service import assess_detection_results, assess_severity, measure_detection


def test_measurement_uses_box_and_segmentation_area():
    item = {
        "box_xyxy": [10, 20, 50, 70],
        "segmentation": {"mask_polygon": [[10, 20], [30, 20], [30, 40], [10, 40]]},
        "segmentation_available": True,
    }
    measurement = measure_detection(item, 100, 100)
    assert measurement["box_width_pixels"] == 40
    assert measurement["box_height_pixels"] == 50
    assert measurement["box_area_pixels"] == 2000
    assert measurement["mask_area_pixels"] == 400
    assert measurement["affected_area_basis"] == "segmentation_mask"
    assert measurement["affected_area_percent"] == 4.0
    assert measurement["calibrated"] is False


def test_class_specific_severity_thresholds_and_categories():
    assert assess_severity("crack", {"affected_area_percent": 0.2}) == "Low"
    assert assess_severity("crack", {"affected_area_percent": 3.0}) == "High"
    assert assess_severity("spalling", {"affected_area_percent": 20.0}) == "Critical"


def test_vegetation_remains_unsupported():
    result = assess_detection_results([], 100, 100, "Vegetation")
    assert result["overall_severity"] == "Unsupported / Not evaluated"
    assert assess_severity("vegetation") == "Unsupported / Not evaluated"


def test_detection_results_include_recommendation_and_preliminary_status():
    result = assess_detection_results([{
        "class_name": "Dampness",
        "mapped_class_name": "Dampness",
        "box_xyxy": [0, 0, 30, 30],
    }], 100, 100, "Dampness")
    detection = result["detections"][0]
    assert detection["preliminary_severity"] == "High"
    assert detection["severity_status"] == "preliminary_pixel_screening"
    assert detection["recommendation"]
    assert "not millimetres" in result["disclaimer"]
