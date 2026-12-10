"""Real Stack Exchange / Stack Overflow dataset ingestion.

Supports:
1. Local Stack Exchange Data Dump XML (`Posts.xml` + `PostLinks.xml`).
2. Local CSV files conforming to `raw_questions.csv` and `duplicate_relationships.csv`.
3. Official Stack Exchange API v2.3 (`https://api.stackexchange.com/2.3`) to fetch
   real Stack Overflow questions and verified duplicate links without fabricating data.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import httpx
import pandas as pd

from nlp.preprocess import parse_tags

logger = logging.getLogger(__name__)

RAW_QUESTION_COLUMNS = [
    "question_id",
    "title",
    "body",
    "tags",
    "source_url",
    "creation_date",
]

DUPLICATE_COLUMNS = [
    "source_question_id",
    "target_question_id",
    "link_type",
]


def _epoch_to_iso(epoch_val: int | float | str | None) -> str:
    if epoch_val is None or epoch_val == "":
        return ""
    try:
        return datetime.fromtimestamp(int(epoch_val), tz=timezone.utc).isoformat()
    except (ValueError, TypeError):
        return str(epoch_val)


def ingest_stackexchange_xml(
    posts_xml: Path,
    post_links_xml: Path | None,
    output_dir: Path,
    *,
    max_questions: int | None = None,
) -> tuple[Path, Path]:
    """Parse Stack Exchange Posts.xml and PostLinks.xml into raw CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    questions: list[dict[str, object]] = []
    seen_ids: set[int] = set()

    for _, elem in ET.iterparse(posts_xml, events=("end",)):
        if elem.tag != "row":
            continue
        post_type = elem.attrib.get("PostTypeId")
        if post_type == "1":
            qid = int(elem.attrib["Id"])
            seen_ids.add(qid)
            tags = "|".join(parse_tags(elem.attrib.get("Tags", "")))
            questions.append(
                {
                    "question_id": qid,
                    "title": elem.attrib.get("Title", ""),
                    "body": elem.attrib.get("Body", ""),
                    "tags": tags,
                    "source_url": f"https://stackoverflow.com/questions/{qid}",
                    "creation_date": elem.attrib.get("CreationDate", ""),
                }
            )
            if max_questions and len(questions) >= max_questions:
                elem.clear()
                break
        elem.clear()

    dups: list[dict[str, object]] = []
    if post_links_xml and post_links_xml.is_file():
        for _, elem in ET.iterparse(post_links_xml, events=("end",)):
            if elem.tag != "row":
                continue
            # LinkTypeId == "3" denotes Duplicate in Stack Exchange PostLinks.xml
            if elem.attrib.get("LinkTypeId") == "3":
                src = int(elem.attrib["PostId"])
                tgt = int(elem.attrib["RelatedPostId"])
                if not max_questions or (src in seen_ids and tgt in seen_ids):
                    dups.append(
                        {
                            "source_question_id": src,
                            "target_question_id": tgt,
                            "link_type": "duplicate",
                        }
                    )
            elem.clear()

    raw_q_path = output_dir / "raw_questions.csv"
    raw_d_path = output_dir / "duplicate_relationships.csv"
    pd.DataFrame(questions, columns=RAW_QUESTION_COLUMNS).to_csv(raw_q_path, index=False)
    pd.DataFrame(dups, columns=DUPLICATE_COLUMNS).to_csv(raw_d_path, index=False)
    return raw_q_path, raw_d_path


def fetch_stackexchange_api(
    output_dir: Path,
    *,
    tag_queries: list[str] | None = None,
    pages_per_tag: int = 2,
    page_size: int = 100,
    include_duplicates: bool = True,
    max_duplicate_seed_pages: int = 2,
) -> tuple[Path, Path]:
    """Fetch real Stack Overflow questions and verified duplicate pairs via API v2.3.

    Preserves original IDs, titles, HTML bodies, tags, creation dates, and URLs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://api.stackexchange.com/2.3"
    tags_to_fetch = tag_queries or [
        "python",
        "c++",
        "java",
        "javascript",
        "algorithm",
        "data-structures",
        "performance",
        "compiler-errors",
        "oop",
        "segmentation-fault",
    ]

    questions_by_id: dict[int, dict[str, object]] = {}
    duplicate_edges: set[tuple[int, int]] = set()
    missing_original_ids: set[int] = set()

    def _record_item(item: dict[str, object]) -> None:
        qid = int(item["question_id"])
        tags = "|".join(str(t).strip().lower() for t in item.get("tags", []))
        questions_by_id[qid] = {
            "question_id": qid,
            "title": str(item.get("title") or ""),
            "body": str(item.get("body") or ""),
            "tags": tags,
            "source_url": str(item.get("link") or f"https://stackoverflow.com/questions/{qid}"),
            "creation_date": _epoch_to_iso(item.get("creation_date")),
        }

        closed_details = item.get("closed_details")
        if isinstance(closed_details, dict):
            originals = closed_details.get("original_questions") or []
            if isinstance(originals, list):
                for orig in originals:
                    if isinstance(orig, dict) and orig.get("question_id"):
                        orig_id = int(orig["question_id"])
                        if orig_id != qid:
                            duplicate_edges.add((qid, orig_id))
                            if orig_id not in questions_by_id:
                                missing_original_ids.add(orig_id)

    with httpx.Client(timeout=20.0, headers={"Accept-Encoding": "gzip"}) as client:
        for tag in tags_to_fetch:
            for page in range(1, pages_per_tag + 1):
                resp = client.get(
                    f"{base_url}/questions",
                    params={
                        "order": "desc",
                        "sort": "votes",
                        "tagged": tag,
                        "site": "stackoverflow",
                        "pagesize": page_size,
                        "page": page,
                        "filter": "withbody",
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("items", []):
                    _record_item(item)

                if payload.get("backoff"):
                    time.sleep(float(payload["backoff"]) + 0.2)
                if not payload.get("has_more"):
                    break
                time.sleep(0.15)

        if include_duplicates:
            # Create a Stack Exchange API filter that explicitly includes body + closed_details
            filter_resp = client.get(
                f"{base_url}/filters/create",
                params={
                    "include": "question.body;question.closed_details;question.closed_reason;closed_details.original_questions;original_question.question_id",
                    "base": "withbody",
                    "unsafe": "false",
                },
            )
            filter_resp.raise_for_status()
            dup_filter = filter_resp.json()["items"][0]["filter"]

            # Fetch closed-as-duplicate questions across core tags via /search/advanced
            for dup_tag in ["python", "c++", "java", "javascript"]:
                for page in range(1, max_duplicate_seed_pages + 1):
                    resp = client.get(
                        f"{base_url}/search/advanced",
                        params={
                            "order": "desc",
                            "sort": "votes",
                            "closed": "True",
                            "tagged": dup_tag,
                            "site": "stackoverflow",
                            "pagesize": page_size,
                            "page": page,
                            "filter": dup_filter,
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    for item in payload.get("items", []):
                        if str(item.get("closed_reason", "")).lower().startswith("duplicate"):
                            _record_item(item)
                    if payload.get("backoff"):
                        time.sleep(float(payload["backoff"]) + 0.2)
                    if not payload.get("has_more"):
                        break
                    time.sleep(0.15)

            # Hydrate original target questions for verified duplicate edges
            missing_list = sorted(missing_original_ids - set(questions_by_id.keys()))
            for i in range(0, len(missing_list), 100):
                batch = missing_list[i : i + 100]
                ids_str = ";".join(str(x) for x in batch)
                resp = client.get(
                    f"{base_url}/questions/{ids_str}",
                    params={
                        "site": "stackoverflow",
                        "pagesize": 100,
                        "filter": "withbody",
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
                for item in payload.get("items", []):
                    _record_item(item)
                if payload.get("backoff"):
                    time.sleep(float(payload["backoff"]) + 0.2)
                time.sleep(0.15)

    valid_edges = [
        {
            "source_question_id": src,
            "target_question_id": tgt,
            "link_type": "duplicate",
        }
        for src, tgt in sorted(duplicate_edges)
        if src in questions_by_id and tgt in questions_by_id and src != tgt
    ]

    raw_q_path = output_dir / "raw_questions.csv"
    raw_d_path = output_dir / "duplicate_relationships.csv"
    pd.DataFrame(
        sorted(questions_by_id.values(), key=lambda r: int(r["question_id"])),
        columns=RAW_QUESTION_COLUMNS,
    ).to_csv(raw_q_path, index=False)
    pd.DataFrame(valid_edges, columns=DUPLICATE_COLUMNS).to_csv(raw_d_path, index=False)
    logger.info(
        "Fetched %d real Stack Overflow questions and %d verified duplicate pairs",
        len(questions_by_id),
        len(valid_edges),
    )
    return raw_q_path, raw_d_path
