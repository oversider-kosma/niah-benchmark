"""Unit tests for niah_benchmark.reporting."""

import csv
import io
import json

import pytest

from niah_benchmark.reporting import (
    load_report_records,
    render_report_csv,
    render_report_table,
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


# ---------------------------------------------------------------------------
# save_report
# ---------------------------------------------------------------------------


class TestSaveReport:
    def test_creates_new_file_as_list(self, tmp_path, capsys):
        path = str(tmp_path / "report.json")
        save_report(path, make_record())

        data = json.loads((tmp_path / "report.json").read_text())
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["model"] == "test-model"
        assert "total runs in file: 1" in capsys.readouterr().out

    def test_appends_to_existing_list(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text(json.dumps([make_record(model="first")]))

        save_report(str(path), make_record(model="second"))

        data = json.loads(path.read_text())
        assert [r["model"] for r in data] == ["first", "second"]

    def test_converts_existing_dict_to_list(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text(json.dumps(make_record(model="legacy")))

        save_report(str(path), make_record(model="new"))

        data = json.loads(path.read_text())
        assert [r["model"] for r in data] == ["legacy", "new"]

    def test_broken_json_resets_file(self, tmp_path):
        path = tmp_path / "report.json"
        path.write_text("{not valid json!!")

        save_report(str(path), make_record())

        data = json.loads(path.read_text())
        assert isinstance(data, list)
        assert len(data) == 1

    def test_unicode_preserved(self, tmp_path):
        path = str(tmp_path / "report.json")
        save_report(path, make_record(answer="Игла ALPHA-111111 найдена"))

        raw = (tmp_path / "report.json").read_text(encoding="utf-8")
        assert "Игла" in raw  # ensure_ascii=False


# ---------------------------------------------------------------------------
# load_report_records
# ---------------------------------------------------------------------------


class TestLoadReportRecords:
    def test_missing_file_exits(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as excinfo:
            load_report_records(str(tmp_path / "nope.json"))
        assert excinfo.value.code == 1
        assert "not found" in capsys.readouterr().err

    def test_broken_json_exits(self, tmp_path, capsys):
        path = tmp_path / "broken.json"
        path.write_text("{{{")

        with pytest.raises(SystemExit) as excinfo:
            load_report_records(str(path))
        assert excinfo.value.code == 1
        assert "Failed to parse JSON report" in capsys.readouterr().err

    def test_returns_list_as_is(self, tmp_path):
        path = tmp_path / "r.json"
        records = [make_record(), make_record(model="b")]
        path.write_text(json.dumps(records))
        assert load_report_records(str(path)) == records

    def test_single_dict_wrapped_in_list(self, tmp_path):
        path = tmp_path / "r.json"
        record = make_record()
        path.write_text(json.dumps(record))
        assert load_report_records(str(path)) == [record]

    def test_empty_list(self, tmp_path):
        path = tmp_path / "r.json"
        path.write_text("[]")
        assert load_report_records(str(path)) == []


# ---------------------------------------------------------------------------
# render_report_csv
# ---------------------------------------------------------------------------


class TestRenderReportCsv:
    def _write(self, tmp_path, records):
        path = tmp_path / "r.json"
        path.write_text(json.dumps(records))
        return str(path)

    def test_csv_output(self, tmp_path, capsys):
        path = self._write(
            tmp_path,
            [
                make_record(),
                make_record(
                    model=None,
                    reasoning_effort=None,
                    reasoning_tokens=None,
                    prefill_tps=None,
                    generation_tps=None,
                    vram=None,
                ),
            ],
        )

        render_report_csv(path)

        out = capsys.readouterr().out
        rows = list(csv.DictReader(io.StringIO(out)))
        assert len(rows) == 2

        first = rows[0]
        assert first["run"] == "1"
        assert first["model"] == "test-model"
        assert first["peak_vram_mb"] == "8000.0"
        assert first["delta_vram_mb"] == "500.0"
        assert first["score"] == "3/4"

        second = rows[1]
        assert second["run"] == "2"
        # None/missing values render as empty strings, not "None".
        for field in (
            "model",
            "reasoning_effort",
            "reasoning_tokens",
            "prefill_tps",
            "generation_tps",
            "peak_vram_mb",
            "delta_vram_mb",
        ):
            assert second[field] == "", f"{field} should be empty"

    def test_header_present(self, tmp_path, capsys):
        path = self._write(tmp_path, [make_record()])
        render_report_csv(path)
        out = capsys.readouterr().out
        header = out.splitlines()[0]
        for name in ("run", "timestamp", "model", "score", "peak_vram_mb"):
            assert name in header

    def test_empty_list_produces_no_output(self, tmp_path, capsys):
        path = self._write(tmp_path, [])
        render_report_csv(path)
        assert capsys.readouterr().out == ""

    def test_missing_file_exits(self, tmp_path):
        with pytest.raises(SystemExit):
            render_report_csv(str(tmp_path / "nope.json"))


# ---------------------------------------------------------------------------
# render_report_table
# ---------------------------------------------------------------------------


class TestRenderReportTable:
    def _write(self, tmp_path, records):
        path = tmp_path / "r.json"
        path.write_text(json.dumps(records))
        return str(path)

    def test_table_with_vram_delta(self, tmp_path, capsys):
        path = self._write(tmp_path, [make_record()])
        render_report_table(path)

        out = capsys.readouterr().out
        assert "Benchmark summary" in out
        assert "8,000M (+500M)" in out
        assert "test-model" in out
        assert "500.5" in out  # prefill
        assert "25.25" in out  # generation
        assert "12.3s" in out
        assert "6,500" in out  # prompt tokens with thousands separator
        assert "3/4" in out

    def test_vram_without_delta(self, tmp_path, capsys):
        path = self._write(
            tmp_path, [make_record(vram={"peak_used_mb": 4096.0, "delta_mb": 0})]
        )
        render_report_table(path)
        out = capsys.readouterr().out
        assert "4,096M" in out
        assert "(+" not in out

    def test_missing_vram_shows_dash(self, tmp_path, capsys):
        path = self._write(tmp_path, [make_record(vram=None)])
        render_report_table(path)
        out = capsys.readouterr().out
        assert " - " in out or out.count("-") >= 1

    def test_prompt_tokens_falls_back_to_target(self, tmp_path, capsys):
        path = self._write(
            tmp_path,
            [make_record(prompt_tokens=None, target_tokens=4321)],
        )
        render_report_table(path)
        assert "4,321" in capsys.readouterr().out

    def test_missing_values_show_dash(self, tmp_path, capsys):
        path = self._write(
            tmp_path,
            [
                make_record(
                    model=None,
                    reasoning_effort=None,
                    prompt_tokens=None,
                    target_tokens=None,
                    prefill_tps=None,
                    generation_tps=None,
                    elapsed_sec=None,
                    score=None,
                    vram=None,
                )
            ],
        )
        render_report_table(path)
        out = capsys.readouterr().out
        # Row should be mostly dashes.
        data_line = [line for line in out.splitlines() if " - " in line][0]
        assert data_line.count("-") >= 6

    def test_empty_report_message(self, tmp_path, capsys):
        path = self._write(tmp_path, [])
        render_report_table(path)
        assert "is empty" in capsys.readouterr().out

    def test_multiple_runs_numbered(self, tmp_path, capsys):
        path = self._write(
            tmp_path, [make_record(model="m1"), make_record(model="m2")]
        )
        render_report_table(path)
        out = capsys.readouterr().out
        assert "m1" in out and "m2" in out