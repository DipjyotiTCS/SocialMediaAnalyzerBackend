from pathlib import Path

from app.services.csv_ingestion_service import CSVIngestionService


def test_intent_csv_parses_150_records_and_skips_duplicate_headers():
    payload = Path("tests/data/DataforSocialMediaCustomerFeedbackData2.txt").read_bytes()
    records = CSVIngestionService().parse_bytes(payload)
    assert len(records) == 150
    assert records[0].post_id == "P001"
    assert records[-1].post_id == "P150"
    assert all(record.post_id != "PostID" for record in records)


def test_sentiment_csv_parses_50_records():
    payload = Path("tests/data/DataforSocialMediaSentimentData1.txt").read_bytes()
    records = CSVIngestionService().parse_bytes(payload)
    assert len(records) == 50
    assert records[0].expected_sentiment == "Positive"
    assert records[-1].expected_sentiment == "Neutral"
