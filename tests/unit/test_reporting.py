"""Unit tests for niah_benchmark.reporting."""

import csv
import io
import json

import pytest
from niah_benchmark.models import ConfigurationError
from niah_benchmark.reporting import (
    format_report_csv,
    format_report_table,
    load_report_records,
    save_report,
)


def make_record(**overrides):
    record = {
        "timestamp": "2026-12-06T12:00:00+0300",
        "model": "test-model",
        "reasoning_effort": "high",
        "target_tokens": 8192,
        "prompt_tokens": 6500,
        "completion_tokens": 120,
        "reasoning_tokens": 40,
        "elapsed_sec": 12.34,
        "prefill_tps": 500.5,
        "generation_tps": 25.25,
        "ttft_sec": 1.5,
        "finish_reason": "stop",
        "score": "3/4",
        "passed_count": 3,
        "total_needles": 4,
        "vram": {"peak_used_mb": 8000.0, "delta_mb": 500.0},
        "answer": "ALPHA-111111 ...",
    }
    record.update(overrides)
    return record


class TestSaveReport:
    def test_creates_new_file_and_returns_count(self, tmp_path):
        path = str(tmp_path / "report.json")
        total = save_report(path, make_record())

        assert total == 1
        data = json.loads((tmp_path / "report.json").read_text())
        assert isinstance(data, list)
        assert data[0]["model"] == "test-model"

    def test_appends_to_existing_list_or_dict(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text(json.dumps(make_record(model="legacy")))

        total = save_report(str(path), make_record(model="new"))
        assert total == 2
        data = json.loads(path.read_text())
        assert [r["model"] for r in data] == ["legacy", "new"]

    def test_broken_json_resets_file(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text("{not valid json!!")

        assert save_report(str(path), make_record()) == 1
        data = json.loads(path.read_text())
        assert len(data) == 1

    def test_unicode_preserved(self, tmp_path):
        path = str(tmp_path / "report.json")
        save_report(path, make_record(answer="Игла ALPHA-111111 найдена"))

        raw = (tmp_path / "report.json").read_text(encoding="utf-8")
        assert "Игла" in raw


class TestLoadReportRecords:
    def test_missing_file_raises_configuration_error(self, tmp_path):
        with pytest.raises(ConfigurationError, match="not found"):
            load_report_records(str(tmp_path / "nope.json"))

    def test_broken_json_raises_configuration_error(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{{{")

        with pytest.raises(ConfigurationError, match="Failed to parse JSON report"):
            load_report_records(str(path))

    def test_single_dict_wrapped_in_list(self, tmp_path):
        path = tmp_path / "r.json"
        record = make_record()
        path.write_text(json.dumps(record))
        assert load_report_records(str(path)) == [record]


class TestFormatReportCsv:
    def test_csv_formatting_and_null_handling(self):
        records = [
            make_record(),
            make_record(
                model=None,
                reasoning_effort=None,
                reasoning_tokens=None,
                prefill_tps=None,
                generation_tps=None,
                ttft_sec=None,
                vram=None,
            ),
        ]
        out = format_report_csv(records)
        rows = list(csv.DictReader(io.StringIO(out)))
        assert len(rows) == 2

        first = rows[0]
        assert first["run"] == "1"
        assert first["model"] == "test-model"
        assert first["ttft_sec"] == "1.5"
        assert first["peak_vram_mb"] == "8000.0"
        assert first["delta_vram_mb"] == "500.0"

        second = rows[1]
        for field in (
            "model",
            "reasoning_effort",
            "reasoning_tokens",
            "prefill_tps",
            "generation_tps",
            "ttft_sec",
            "peak_vram_mb",
            "delta_vram_mb",
        ):
            assert second[field] == ""

    def test_empty_list_returns_empty_string(self):
        assert format_report_csv([]) == ""


class TestFormatReportTable:
    def test_table_with_vram_delta_and_label(self):
        out = format_report_table([make_record()], source_label="sweep.json")
        assert "Benchmark summary (sweep.json)" in out
        assert "8,000M (+500M)" in out
        assert "test-model" in out
        assert "500.5" in out
        assert "25.25" in out
        assert "12.3s" in out
        assert "6,500" in out
        assert "3/4" in out

    def test_vram_without_delta_and_missing_values(self):
        out = format_report_table(
            [
                make_record(vram={"peak_used_mb": 4096.0, "delta_mb": 0}),
                make_record(
                    model=None,
                    prompt_tokens=None,
                    target_tokens=4321,
                    vram=None,
                ),
            ]
        )
        assert "4,096M" in out
        assert "(+" not in out
        assert "4,321" in out

    def test_empty_report_message(self):
        assert "is empty" in format_report_table([], source_label="empty.json")
