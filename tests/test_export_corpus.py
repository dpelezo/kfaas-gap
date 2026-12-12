import json

import pytest
from tools.export_corpus import as_list, to_record


def _raw(**fields):
    return json.dumps(fields).encode()


def test_slack_messages_are_joined_and_date_kept():
    raw = _raw(
        dataset_doc_uuid="dsid_1",
        title_field_name="channel",
        channel="#eng",
        content_field_names="['messages']",
        messages=["first", "second"],
        last_message_ts="1700000000",
    )
    rec = to_record("generated_data/sources/slack/eng/t1.json", raw)
    assert rec == {
        "doc_id": "dsid_1",
        "source": "slack",
        "path": "slack/eng/t1.json",
        "title": "#eng",
        "text": "first\nsecond",
        "date": "1700000000",
    }


def test_missing_content_field_is_skipped():
    raw = _raw(
        dataset_doc_uuid="d",
        title_field_name="title",
        title="T",
        content_field_names=["body", "gone"],
        body="text",
    )
    assert to_record("generated_data/sources/jira/a.json", raw)["text"] == "text"


def test_unreadable_documents_raise():
    with pytest.raises(json.JSONDecodeError):
        to_record("generated_data/sources/jira/a.json", b"not json")
    with pytest.raises(KeyError):
        to_record("generated_data/sources/jira/a.json", _raw(title_field_name="t"))


def test_as_list():
    assert as_list("['a', 'b']") == ["a", "b"]
    assert as_list("plain text") == ["plain text"]
    assert as_list(None) == [None]
