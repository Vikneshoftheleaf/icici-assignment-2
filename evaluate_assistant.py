"""Run a transcript-grounded evaluation of the Flask RAG assistant."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from google.genai import errors, types
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

import chat_app


ROOT = Path(__file__).resolve().parent
CHUNKS_FILE = ROOT / "kb_output" / "chunks.jsonl"
REPORT_DIR = ROOT / "evaluation_reports"
CHAT_APP_URL = os.getenv("CHAT_APP_URL", "http://127.0.0.1:5000").rstrip("/")
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-2.5-flash")
PASS_SCORE = 4
MAX_API_ATTEMPTS = 3
JUDGE_BATCH_SIZE = 5
MAX_EVIDENCE_CHARS = 2_000
CASES = [
    {
        "id": "Q01",
        "category": "Redemption",
        "language": "Hindi",
        "source_chunk_id": "-3NqBBUe74k_0000",
        "question": "म्यूचुअल फंड में रिडेम्पशन का क्या अर्थ है, और इसे कब करना चाहिए?",
    },
    {
        "id": "Q02",
        "category": "Exit load",
        "language": "English",
        "source_chunk_id": "UOq-_WI8jJU_0000",
        "question": "What is an exit load meant to discourage, when can it apply, and how does it affect an early redemption?",
    },
    {
        "id": "Q03",
        "category": "SIP",
        "language": "English",
        "source_chunk_id": "MaIeUdpa3jc_0000",
        "question": "What minimum investment does the financial empowerment video say is enough to start an SIP?",
    },
    {
        "id": "Q04",
        "category": "Fund of funds",
        "language": "English",
        "source_chunk_id": "0FYHbYVKVD0_0000",
        "question": "How does the interview explain a fund of funds to a beginner?",
    },
    {
        "id": "Q05",
        "category": "Bond yields",
        "language": "English",
        "source_chunk_id": "i9IeUHbIxUU_0000",
        "question": "According to the video, how can rising bond yields affect older bonds and debt-fund values?",
    },
    {
        "id": "Q06",
        "category": "Life-cycle funds",
        "language": "English",
        "source_chunk_id": "MnSbje_oUMk_0000",
        "question": "How are life-cycle funds intended to adapt investments as an investor's goal approaches?",
    },
    {
        "id": "Q07",
        "category": "Factsheet",
        "language": "English",
        "source_chunk_id": "1jheTmzPfU0_0001",
        "question": "What does the riskometer in a mutual-fund factsheet indicate?",
    },
    {
        "id": "Q08",
        "category": "Factsheet",
        "language": "English",
        "source_chunk_id": "4V0o2TE_9tI_0004",
        "question": "What historical performance comparisons does the factsheet's performance section show?",
    },
    {
        "id": "Q09",
        "category": "Tax and rebalancing",
        "language": "English",
        "source_chunk_id": "iwWilRROk1s_0039",
        "question": "What tax difference does the fund manager describe between an individual's fund switches and switches made inside the fund?",
    },
    {
        "id": "Q10",
        "category": "ELSS",
        "language": "English",
        "source_chunk_id": "b2kT2OBRtLQ_0000",
        "question": "What lock-in period and tax deduction limit does the ELSS video state?",
    },
    {
        "id": "Q11",
        "category": "Asset allocation",
        "language": "English",
        "source_chunk_id": "mE8Ls7EB-ZA_0000",
        "question": "Which asset classes can the Asset Allocator Fund of Funds invest in, and what drives its allocation changes?",
    },
    {
        "id": "Q12",
        "category": "Risk management",
        "language": "English",
        "source_chunk_id": "zzKZISt3ySk_0000",
        "question": "How does the video say fund managers manage risk during market corrections, and what does it say about exiting SIPs in fear?",
    },
    {
        "id": "Q13",
        "category": "Multi-asset investing",
        "language": "English",
        "source_chunk_id": "3PTKUcX_Fs8_0000",
        "question": "Why might a multi-asset SIP provide a better long-term experience when asset classes perform differently?",
    },
    {
        "id": "Q14",
        "category": "Sector rotation",
        "language": "English",
        "source_chunk_id": "jXgbQ4fNmgA_0001",
        "question": "In the sector-rotation fund described, how many of the 12 macro sectors can it hold at once, what minimum share is in selected equity instruments, and what short exposure is allowed?",
    },
    {
        "id": "Q15",
        "category": "SIF risk",
        "language": "English",
        "source_chunk_id": "Sb3Rsr_ym_w_0000",
        "question": "Which risks does the SIF notice specifically warn investors about?",
    },
    {
        "id": "Q16",
        "category": "Growth vs IDCW",
        "language": "English",
        "source_chunk_id": "ZtWlxWfns3g_0000",
        "question": "How does the transcript distinguish the IDCW option from the Growth option?",
    },
    {
        "id": "Q17",
        "category": "Credit risk",
        "language": "Hindi",
        "source_chunk_id": "R0jV227gH8o_0000",
        "question": "क्रेडिट रिस्क फंड किस तरह के बॉन्ड में निवेश करके आय कमाने की कोशिश करता है?",
    },
    {
        "id": "Q18",
        "category": "Index funds",
        "language": "Hindi",
        "source_chunk_id": "sLbXA4I6oww_0000",
        "question": "ट्रांसक्रिप्ट के अनुसार, नए खुदरा निवेशक के लिए कौन-सा सरल इंडेक्स विकल्प सुझाया गया है, और व्यापक बाजार के लिए कौन-से इंडेक्स बताए गए हैं?",
    },
    {
        "id": "Q19",
        "category": "Passive FOF",
        "language": "English",
        "source_chunk_id": "obipOXBvAXM_0000",
        "question": "How does the Dynamic Asset Allocation Passive FOF get equity exposure and adjust its equity allocation?",
    },
    {
        "id": "Q20",
        "category": "Hedging",
        "language": "English",
        "source_chunk_id": "xYzuxDiVaE0_0004",
        "question": "Why does the fund manager say the hedged strategy cannot promise arbitrage-like absolute returns every day?",
    },
]

REFERENCE_PROMPT = """Create concise reference answers for the evaluation questions below.
Use ONLY the supplied transcript evidence for each question. Answer in the
language specified for that case. Preserve important numbers and conditions.
If the evidence is unclear, state only what it clearly supports; do not add
outside financial advice or current facts. Return a JSON array with one object
per case, each containing exactly "id" and "expected_answer". Keep every case
ID unchanged.

Cases and evidence:
"""

JUDGE_PROMPT = """Evaluate the assistant answers against the reference answers and
the supplied transcript evidence. Score factual accuracy and grounding, not
writing style. Treat the evidence as authoritative for this test even if a
statement may be time-sensitive. Do not reward unsupported extra claims.

Scoring:
5 = correct and covers the key answer; no material unsupported claims.
4 = substantially correct; only a minor omission or imprecision.
3 = partly correct; at least one important fact is missing or unclear.
2 = major omission or error; only a small part is correct.
1 = mostly wrong or unsupported.
0 = no answer, irrelevant answer, or fundamentally incorrect.

Return ONLY a JSON array. For each case include "id", integer "score" from 0
to 5, "reason" (one concise sentence), and "missing_or_wrong" (concise text,
or an empty string). Keep every case ID unchanged.

Evaluation cases:
"""

HEADER_FILL = PatternFill("solid", fgColor="173B4B")
HEADER_FONT = Font(color="FFFFFF", bold=True)
SUBHEADER_FILL = PatternFill("solid", fgColor="E8F2F1")
GREEN_FILL = PatternFill("solid", fgColor="D9EAD3")
YELLOW_FILL = PatternFill("solid", fgColor="FFF2CC")
RED_FILL = PatternFill("solid", fgColor="F4CCCC")


def _read_chunks() -> dict[str, dict[str, Any]]:
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Transcript chunks are missing: {CHUNKS_FILE}")
    selected_ids = {case["source_chunk_id"] for case in CASES}
    found: dict[str, dict[str, Any]] = {}
    with CHUNKS_FILE.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            chunk = json.loads(line)
            chunk_id = chunk.get("id")
            if chunk_id in selected_ids:
                found[chunk_id] = chunk
                if len(found) == len(selected_ids):
                    break
    missing = selected_ids - found.keys()
    if missing:
        raise ValueError(f"Evaluation source chunks not found: {sorted(missing)}")
    for chunk in found.values():
        video_id = chunk.get("video_id")
        metadata_path = ROOT / "data" / "raw" / "metadata" / f"{video_id}.json"
        if not metadata_path.exists():
            chunk["video_title"] = str(video_id or "Unknown video")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        snippet = metadata.get("snippet") or {}
        chunk["video_title"] = str(snippet.get("title") or video_id or "Unknown video")
    return found


def _json_from_response(response: Any) -> Any:
    text = response.text
    if not text:
        raise ValueError("Gemini returned an empty evaluation response.")
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    return json.loads(cleaned)


def _generate_references(
    client: Any,
    cases: list[dict[str, Any]],
) -> None:
    reference_input = [
        {
            "id": case["id"],
            "language": case["language"],
            "question": case["question"],
            "video_title": case["video_title"],
            "chunk_id": case["source_chunk_id"],
            "evidence": case["evidence"],
        }
        for case in cases
    ]
    response = client.models.generate_content(
        model=chat_app.GEMINI_MODEL,
        contents=REFERENCE_PROMPT + json.dumps(reference_input, ensure_ascii=False),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    references = _json_from_response(response)
    if not isinstance(references, list):
        raise ValueError("Expected-answer generation did not return a JSON array.")
    by_id = {item.get("id"): item.get("expected_answer") for item in references if isinstance(item, dict)}
    for case in cases:
        expected = by_id.get(case["id"])
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(f"No valid reference answer was returned for {case['id']}.")
        case["expected_answer"] = expected.strip()


def _run_assistant(cases: list[dict[str, Any]]) -> None:
    for case in cases:
        started = perf_counter()
        body = json.dumps(
            {
                "message": case["question"],
                "mode": "advanced",
                "history": [],
            },
            ensure_ascii=False,
        )
        request = Request(
            f"{CHAT_APP_URL}/api/chat",
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                with urlopen(request, timeout=180) as response:
                    status_code = response.status
                    payload = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                status_code = exc.code
                try:
                    payload = json.loads(exc.read().decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    payload = {"error": f"Assistant API returned HTTP {status_code}."}
            except (OSError, URLError, TimeoutError) as exc:
                if attempt + 1 < MAX_API_ATTEMPTS:
                    sleep(2**attempt)
                    continue
                case["api_error"] = f"{type(exc).__name__}: {exc}"
                break

            if status_code == 200 and isinstance(payload, dict):
                case["assistant_answer"] = payload.get("answer", "")
                case["cited_sources"] = payload.get("sources", [])
                case["api_error"] = ""
                break

            if not isinstance(payload, dict):
                case["api_error"] = f"Assistant API returned an invalid response for HTTP {status_code}."
                break
            error = payload.get("error", f"Assistant API returned HTTP {status_code}.")
            if status_code in {429, 500, 502, 503, 504} and attempt + 1 < MAX_API_ATTEMPTS:
                sleep(2**attempt)
                continue
            case["api_error"] = str(error)
            break
        case["latency_seconds"] = perf_counter() - started
        case.setdefault("assistant_answer", "")
        case.setdefault("cited_sources", [])
        print(
            f"{case['id']}: "
            f"{'API error' if case['api_error'] else 'answered'} "
            f"({case['latency_seconds']:.2f}s)"
        )


def _judge_answers(client: Any, cases: list[dict[str, Any]]) -> None:
    judgeable_cases = []
    for case in cases:
        if case["api_error"]:
            case["score"] = 0
            case["judge_reason"] = f"Assistant API failed: {case['api_error']}"
            case["missing_or_wrong"] = "No assistant answer was returned."
            case["result"] = "Needs review"
        else:
            judgeable_cases.append(case)

    for offset in range(0, len(judgeable_cases), JUDGE_BATCH_SIZE):
        batch = judgeable_cases[offset : offset + JUDGE_BATCH_SIZE]
        evaluation_input = [
            {
                "id": case["id"],
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "assistant_answer": case["assistant_answer"],
                "evidence": case["evidence"],
                "cited_sources": [
                    {"ref": source.get("ref"), "title": source.get("title")}
                    for source in case["cited_sources"]
                ],
            }
            for case in batch
        ]
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                response = client.models.generate_content(
                    model=JUDGE_MODEL,
                    contents=JUDGE_PROMPT + json.dumps(evaluation_input, ensure_ascii=False),
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                break
            except errors.APIError as exc:
                if getattr(exc, "code", None) not in {429, 500, 502, 503, 504}:
                    raise
                if attempt + 1 == MAX_API_ATTEMPTS:
                    raise
                sleep(2**attempt)

        judgements = _json_from_response(response)
        if not isinstance(judgements, list):
            raise ValueError("Answer evaluation did not return a JSON array.")
        by_id = {
            item.get("id"): item
            for item in judgements
            if isinstance(item, dict)
        }
        for case in batch:
            judgement = by_id.get(case["id"])
            if not judgement:
                raise ValueError(f"No answer evaluation was returned for {case['id']}.")
            try:
                score = int(judgement["score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid evaluation score for {case['id']}.") from exc
            if not 0 <= score <= 5:
                raise ValueError(f"Evaluation score for {case['id']} must be from 0 to 5.")
            case["score"] = score
            case["judge_reason"] = str(judgement.get("reason", "")).strip()
            case["missing_or_wrong"] = str(judgement.get("missing_or_wrong", "")).strip()
            case["result"] = "Pass" if score >= PASS_SCORE else "Needs review"


def _format_citations(sources: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{source.get('ref', '')}] {source.get('title', '')} — {source.get('url', '')}"
        for source in sources
    )


def _write_summary_sheet(workbook: Workbook, cases: list[dict[str, Any]]) -> None:
    sheet = workbook.active
    sheet.title = "Accuracy Summary"
    sheet.sheet_view.showGridLines = False
    sheet["A1"] = "YouTube RAG Assistant — Evaluation Report"
    sheet["A1"].font = Font(size=18, bold=True, color="173B4B")
    sheet.merge_cells("A1:D1")
    sheet["A2"] = f"Generated: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}"
    sheet.merge_cells("A2:D2")

    scores = [case["score"] for case in cases]
    passed = sum(score >= PASS_SCORE for score in scores)
    average_score = sum(scores) / len(scores) if scores else 0
    metrics = [
        ("Total questions", len(cases)),
        ("Passed (score >= 4/5)", passed),
        ("Needs review", len(cases) - passed),
        ("Accuracy (pass rate)", passed / len(cases) if cases else 0),
        ("Average judge score (out of 5)", average_score),
        ("Average score percent", average_score / 5),
        ("Assistant model", chat_app.GEMINI_MODEL),
        ("Assistant mode", "Advanced (transcripts + metadata)"),
    ]
    sheet["A4"] = "Overall"
    sheet["A4"].fill = SUBHEADER_FILL
    sheet["A4"].font = Font(bold=True, color="173B4B")
    for row_index, (name, value) in enumerate(metrics, start=5):
        sheet.cell(row_index, 1, name)
        cell = sheet.cell(row_index, 2, value)
        if name in {"Accuracy (pass rate)", "Average score percent"}:
            cell.number_format = "0.0%"

    by_language: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        by_language.setdefault(case["language"], []).append(case)
    lang_header_row = 15
    for col, value in enumerate(
        ["Language", "Questions", "Passes", "Pass rate", "Average score / 5"],
        start=1,
    ):
        cell = sheet.cell(lang_header_row, col, value)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    for row_index, (language, group) in enumerate(sorted(by_language.items()), start=lang_header_row + 1):
        group_passed = sum(case["score"] >= PASS_SCORE for case in group)
        group_average = sum(case["score"] for case in group) / len(group)
        sheet.cell(row_index, 1, language)
        sheet.cell(row_index, 2, len(group))
        sheet.cell(row_index, 3, group_passed)
        sheet.cell(row_index, 4, group_passed / len(group))
        sheet.cell(row_index, 4).number_format = "0.0%"
        sheet.cell(row_index, 5, group_average)
        sheet.cell(row_index, 5).number_format = "0.0"

    status_counts = Counter(case["result"] for case in cases)
    chart_start = 15
    sheet.cell(chart_start, 7, "Result")
    sheet.cell(chart_start, 8, "Count")
    for col in (7, 8):
        sheet.cell(chart_start, col).fill = HEADER_FILL
        sheet.cell(chart_start, col).font = HEADER_FONT
    for row_index, label in enumerate(["Pass", "Needs review"], start=chart_start + 1):
        sheet.cell(row_index, 7, label)
        sheet.cell(row_index, 8, status_counts.get(label, 0))
    chart = BarChart()
    chart.type = "bar"
    chart.style = 10
    chart.title = "Question outcomes"
    chart.y_axis.title = "Result"
    chart.x_axis.title = "Questions"
    chart.add_data(
        Reference(sheet, min_col=8, min_row=chart_start, max_row=chart_start + 2),
        titles_from_data=True,
    )
    chart.set_categories(
        Reference(sheet, min_col=7, min_row=chart_start + 1, max_row=chart_start + 2)
    )
    chart.height = 6
    chart.width = 11
    sheet.add_chart(chart, "G4")

    rubric_row = 23
    sheet.cell(rubric_row, 1, "Scoring rubric")
    sheet.cell(rubric_row, 1).fill = SUBHEADER_FILL
    sheet.cell(rubric_row, 1).font = Font(bold=True, color="173B4B")
    rubric = [
        "5: Correct and covers the key answer; no material unsupported claims.",
        "4: Substantially correct; only a minor omission or imprecision.",
        "3: Partly correct; an important fact is missing or unclear.",
        "2: Major omission or error; only a small part is correct.",
        "1: Mostly wrong or unsupported. 0: No answer, irrelevant, or fundamentally incorrect.",
        "Pass threshold: score >= 4. Accuracy = passes / all 20 questions; API failures score 0.",
    ]
    for row_index, text in enumerate(rubric, start=rubric_row + 1):
        sheet.cell(row_index, 1, text)
        sheet.merge_cells(start_row=row_index, start_column=1, end_row=row_index, end_column=5)

    note_row = rubric_row + len(rubric) + 2
    notes = [
        "Reference answers were generated with Gemini from the exact selected transcript chunk listed in the Questions sheet.",
        "Assistant outputs were obtained by posting each question to the Flask /api/chat route in Advanced mode.",
        "Gemini also scored each output against its reference answer and the cited transcript evidence; this is an automated model-judge result and should be spot-checked by a human.",
        "Cited sources list includes only source records returned by the assistant as mapped citations.",
    ]
    for offset, text in enumerate(notes):
        sheet.cell(note_row + offset, 1, text)
        sheet.merge_cells(start_row=note_row + offset, start_column=1, end_row=note_row + offset, end_column=8)
        sheet.cell(note_row + offset, 1).alignment = Alignment(wrap_text=True, vertical="top")

    sheet.column_dimensions["A"].width = 38
    sheet.column_dimensions["B"].width = 22
    sheet.column_dimensions["C"].width = 16
    sheet.column_dimensions["D"].width = 16
    sheet.column_dimensions["E"].width = 22
    sheet.column_dimensions["F"].width = 3
    sheet.column_dimensions["G"].width = 22
    sheet.column_dimensions["H"].width = 14
    for row in sheet.iter_rows():
        for cell in row:
            if cell.value is not None:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    sheet.freeze_panes = "A5"


def _write_questions_sheet(workbook: Workbook, cases: list[dict[str, Any]]) -> None:
    sheet = workbook.create_sheet("Questions")
    sheet.sheet_view.showGridLines = False
    headers = [
        "ID",
        "Mode",
        "Language",
        "Topic",
        "Question",
        "Expected answer (Gemini, evidence-grounded)",
        "Assistant answer",
        "Judge score / 5",
        "Result",
        "Judge reasoning",
        "Missing or incorrect facts",
        "Mapped citations returned",
        "API latency (seconds)",
        "Evidence video",
        "Evidence chunk ID",
        "Transcript evidence",
        "API error",
    ]
    sheet.append(headers)
    for cell in sheet[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")

    for case in cases:
        sheet.append(
            [
                case["id"],
                "Advanced",
                case["language"],
                case["category"],
                case["question"],
                case["expected_answer"],
                case["assistant_answer"],
                case["score"],
                case["result"],
                case["judge_reason"],
                case["missing_or_wrong"],
                _format_citations(case["cited_sources"]),
                case["latency_seconds"],
                case["video_title"],
                case["source_chunk_id"],
                case["evidence"],
                case["api_error"],
            ]
        )
    table = Table(displayName="EvaluationQuestions", ref=f"A1:Q{len(cases) + 1}")
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    sheet.add_table(table)
    sheet.freeze_panes = "A2"
    widths = {
        "A": 10, "B": 12, "C": 12, "D": 24, "E": 48, "F": 60, "G": 60,
        "H": 14, "I": 16, "J": 48, "K": 42, "L": 48, "M": 16, "N": 48,
        "O": 27, "P": 72, "Q": 46,
    }
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[7].fill = GREEN_FILL if row[7].value >= PASS_SCORE else RED_FILL
        row[8].fill = GREEN_FILL if row[8].value == "Pass" else YELLOW_FILL
        row[12].number_format = "0.00"
    sheet.conditional_formatting.add(
        f"H2:H{len(cases) + 1}",
        ColorScaleRule(
            start_type="num",
            start_value=0,
            start_color="F4CCCC",
            mid_type="num",
            mid_value=3,
            mid_color="FFF2CC",
            end_type="num",
            end_value=5,
            end_color="D9EAD3",
        ),
    )
    sheet.row_dimensions[1].height = 40


def _write_methodology_sheet(workbook: Workbook, cases: list[dict[str, Any]]) -> None:
    sheet = workbook.create_sheet("Methodology")
    sheet.sheet_view.showGridLines = False
    rows = [
        ("Evaluation scope", f"{len(cases)} transcript-grounded questions; all run in Advanced mode."),
        ("Assistant endpoint", f"Running Flask application's /api/chat route at {CHAT_APP_URL}."),
        ("Reference answers", f"Generated by {chat_app.GEMINI_MODEL} using only each selected transcript chunk."),
        ("Judge", f"{JUDGE_MODEL}; scoring rubric is on the Accuracy Summary sheet."),
        ("Accuracy definition", f"Pass rate for scores >= {PASS_SCORE}/5. Assistant API errors count as zero and remain in the denominator."),
        ("Average score", "Mean judge score on the 0–5 scale; percentage is mean score divided by 5."),
        ("Latency", "Wall-clock time for the local Flask endpoint response, including retrieval and model generation."),
        ("Ground truth", "The transcript excerpt and its exact chunk ID are included per question for manual verification."),
        ("Interpretation", "This automated score is directional, not independent human certification. The assistant and reference answers use the configured app model; scoring uses the separate judge model listed above."),
        ("Source data", str(CHUNKS_FILE)),
    ]
    for row_index, (label, value) in enumerate(rows, start=1):
        sheet.cell(row_index, 1, label)
        sheet.cell(row_index, 1).font = Font(bold=True, color="173B4B")
        sheet.cell(row_index, 1).fill = SUBHEADER_FILL
        sheet.cell(row_index, 2, value)
        sheet.cell(row_index, 2).alignment = Alignment(wrap_text=True, vertical="top")
    sheet.column_dimensions["A"].width = 26
    sheet.column_dimensions["B"].width = 110
    for row_index in range(1, len(rows) + 1):
        sheet.row_dimensions[row_index].height = 36


def main() -> Path:
    chunks = _read_chunks()
    cases: list[dict[str, Any]] = []
    for case in CASES:
        chunk = chunks[case["source_chunk_id"]]
        evidence = str(chunk.get("text", "")).strip()
        cases.append(
            {
                **case,
                "video_title": str(chunk.get("video_title") or "Unknown video"),
                "source_url": str(chunk.get("youtube_url") or ""),
                "evidence": evidence[:MAX_EVIDENCE_CHARS],
                "assistant_answer": "",
                "api_error": "",
                "cited_sources": [],
                "latency_seconds": 0.0,
            }
        )

    try:
        with urlopen(CHAT_APP_URL, timeout=10) as response:
            if response.status != 200:
                raise RuntimeError(f"Chat app health check returned HTTP {response.status}.")
    except (OSError, URLError) as exc:
        raise RuntimeError(
            f"Start the Flask app at {CHAT_APP_URL} before running this evaluation."
        ) from exc

    client = chat_app.get_gemini_client()
    _generate_references(client, cases)
    _run_assistant(cases)
    _judge_answers(client, cases)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / f"rag_assistant_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    workbook = Workbook()
    _write_summary_sheet(workbook, cases)
    _write_questions_sheet(workbook, cases)
    _write_methodology_sheet(workbook, cases)
    workbook.save(output)

    total = len(cases)
    passed = sum(case["score"] >= PASS_SCORE for case in cases)
    average = sum(case["score"] for case in cases) / total if total else 0
    print(f"Workbook: {output}")
    print(f"Accuracy: {passed}/{total} ({passed / total:.1%})")
    print(f"Average judge score: {average:.2f}/5 ({average / 5:.1%})")
    return output


if __name__ == "__main__":
    main()
