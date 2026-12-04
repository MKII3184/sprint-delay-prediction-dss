"""Thu thập các task Apache Spark mới sau ngày 26/10/2026 từ Jira REST API để làm tập kiểm thử thực tế."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
OLD_DATASET_PATH = BASE_DIR / "data" / "raw" / "github_tasks_dataset.xlsx"
OUTPUT_PATH = BASE_DIR / "data" / "raw" / "jira_tasks_after_oct26.csv"

JIRA_URL = "https://issues.apache.org/jira/rest/api/2/search"
PROJECT_KEY = "SPARK"
PAGE_SIZE = 50
DELAY_THRESHOLD_DAYS = 5.0
CUTOFF_DATE_JQL = "2026-10-26"


def crawl_tasks_after_cutoff() -> pd.DataFrame:
    """Cào toàn bộ task đã hoàn thành (Resolved/Closed, Fixed) được tạo sau 26/10/2026."""
    old_keys: set[str] = set()
    cutoff_dt = datetime(2026, 10, 26, 22, 55, 15)
    if OLD_DATASET_PATH.exists():
        old_df = pd.read_excel(OLD_DATASET_PATH)
        old_keys = set(old_df["task_key"].astype(str))
        cutoff_dt = pd.to_datetime(old_df["created_at"]).max().to_pydatetime()

    jql_query = (
        f"project = {PROJECT_KEY} "
        f"AND status in (Resolved, Closed) "
        f"AND resolution = Fixed "
        f"AND issuetype in ('Bug', 'Improvement', 'New Feature', 'Task') "
        f"AND created >= '{CUTOFF_DATE_JQL}' "
        f"ORDER BY created DESC"
    )
    headers = {
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    }

    records: list[dict[str, object]] = []
    start_at = 0
    total = None

    print(f"Bắt đầu cào dữ liệu mới từ Jira API sau mốc {cutoff_dt}...")
    while total is None or start_at < total:
        params = {
            "jql": jql_query,
            "startAt": start_at,
            "maxResults": PAGE_SIZE,
            "fields": "summary,description,issuetype,priority,assignee,comment,created,resolutiondate,components",
        }
        response = requests.get(JIRA_URL, headers=headers, params=params, timeout=25)
        if response.status_code != 200:
            raise RuntimeError(f"Lỗi Jira API HTTP {response.status_code}: {response.text[:200]}")

        data = response.json()
        if total is None:
            total = int(data.get("total", 0))
            print(f"Tổng số issue khớp JQL trên API: {total}")

        issues = data.get("issues", [])
        if not issues:
            break

        for item in issues:
            task_key = str(item.get("key", ""))
            if task_key in old_keys:
                continue

            fields = item.get("fields", {})
            created_str = fields.get("created")
            resolved_str = fields.get("resolutiondate")
            if not created_str or not resolved_str:
                continue

            created_dt = datetime.strptime(created_str[:19], "%Y-%m-%dT%H:%M:%S")
            resolved_dt = datetime.strptime(resolved_str[:19], "%Y-%m-%dT%H:%M:%S")
            if created_dt <= cutoff_dt:
                continue

            duration_days = round((resolved_dt - created_dt).total_seconds() / 86400, 2)
            if duration_days < 0:
                continue

            raw_title = fields.get("summary") or ""
            clean_title = raw_title.replace("\n", " ").replace("\r", " ").replace('"', "'").strip()

            raw_desc = fields.get("description") or ""
            clean_desc = raw_desc.replace("\n", " ").replace("\r", " ").strip()

            issue_type = fields.get("issuetype", {}).get("name", "Other") if fields.get("issuetype") else "Other"
            priority = fields.get("priority", {}).get("name", "Major") if fields.get("priority") else "Major"
            assignee_obj = fields.get("assignee")
            assignee_name = assignee_obj.get("displayName", "Unassigned") if assignee_obj else "Unassigned"
            num_comments = fields.get("comment", {}).get("total", 0) if fields.get("comment") else 0
            num_components = len(fields.get("components", []) or [])

            records.append({
                "task_key": task_key,
                "title": clean_title,
                "issue_type": issue_type,
                "priority": priority,
                "assignee": assignee_name,
                "num_comments": num_comments,
                "body_len": len(clean_desc),
                "num_components": num_components,
                "created_at": created_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "resolved_at": resolved_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_days": duration_days,
                "is_delayed": 1 if duration_days > DELAY_THRESHOLD_DAYS else 0,
            })

        start_at += PAGE_SIZE
        print(f"Đã xử lý {min(start_at, total)}/{total} issues (giữ lại {len(records)} task mới)...")
        time.sleep(0.2)

    df = pd.DataFrame(records).drop_duplicates(subset=["task_key"]).reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu {len(df)} task mới vào: {OUTPUT_PATH}")
    if not df.empty:
        print("Khoảng created_at:", df["created_at"].min(), "->", df["created_at"].max())
        print("Phân bố nhãn is_delayed:", df["is_delayed"].value_counts().to_dict())
        print("Tỷ lệ nhãn is_delayed:", df["is_delayed"].value_counts(normalize=True).round(3).to_dict())
    return df


if __name__ == "__main__":
    crawl_tasks_after_cutoff()
