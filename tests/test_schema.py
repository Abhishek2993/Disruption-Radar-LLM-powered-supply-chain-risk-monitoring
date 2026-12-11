"""The LLM output contract: strict JSON validated by Pydantic."""
import json

import pytest
from pydantic import ValidationError

from src.extract import ArticleExtraction, DisruptionEvent, EventType, ExtractedEvent

VALID = {
    "is_supply_chain_disruption": True,
    "events": [{
        "event_type": "strike",
        "location_name": "Port of Rotterdam",
        "lat": 51.95, "lon": 4.14,
        "affected_entities": ["Port of Rotterdam", "lashers"],
        "severity": 3,
        "expected_duration_days": 2,
        "confidence": 0.85,
        "evidence": "Lashing workers at Rotterdam walk off the job for 48 hours",
    }],
}


def test_valid_payload_parses():
    out = ArticleExtraction.model_validate_json(json.dumps(VALID))
    assert out.events[0].event_type is EventType.strike
    assert out.events[0].severity == 3


def test_negative_payload_parses():
    out = ArticleExtraction.model_validate({"is_supply_chain_disruption": False, "events": []})
    assert out.events == []


def test_nullable_coordinates_and_duration():
    e = dict(VALID["events"][0], lat=None, lon=None, expected_duration_days=None)
    assert ExtractedEvent.model_validate(e).lat is None


@pytest.mark.parametrize("field,value", [
    ("severity", 0), ("severity", 6), ("confidence", 1.2), ("confidence", -0.1),
    ("lat", 95.0), ("lon", -181.0), ("expected_duration_days", -1), ("event_type", "alien_invasion"),
])
def test_out_of_range_values_rejected(field, value):
    e = dict(VALID["events"][0], **{field: value})
    with pytest.raises(ValidationError):
        ExtractedEvent.model_validate(e)


def test_missing_field_rejected():
    e = dict(VALID["events"][0])
    del e["severity"]
    with pytest.raises(ValidationError):
        ExtractedEvent.model_validate(e)


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        ExtractedEvent.model_validate(dict(VALID["events"][0], port_id="NLRTM"))


def test_json_schema_is_strict_and_complete():
    schema = ArticleExtraction.model_json_schema()
    ev = schema["$defs"]["ExtractedEvent"]
    assert ev["additionalProperties"] is False
    assert set(ev["required"]) == set(ExtractedEvent.model_fields)
    assert schema["additionalProperties"] is False


def test_disruption_event_carries_provenance():
    e = DisruptionEvent(**VALID["events"][0], source_url="https://example.com/a",
                        published_at="2026-12-09T14:30:00+00:00", article_id="abc", extractor="llm:test")
    assert e.published_at.year == 2026 and e.source_url.startswith("https://")
