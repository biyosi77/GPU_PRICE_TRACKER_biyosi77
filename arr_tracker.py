#!/usr/bin/env python3
"""
Daily AI ARR & Compute Spend Tracker (OpenAI vs Anthropic)
- Designed to run alongside GPU Price Tracker in the same repository.
- Fetches free CC-BY datasets from Epoch AI:
  1. https://epoch.ai/data/ai_companies_revenue_reports.csv
  2. https://epoch.ai/data/ai_companies_compute_spend.csv
- Normalizes USD figures to Billions ($B) for OpenAI and Anthropic
- Saves time-series CSV/JSON in data/
- Generates minimalist dark-mode comparison chart (reports/ai_arr_trends.png)
- Generates Markdown briefing report in reports/arr_latest_report.md
- Sends Telegram text + chart briefing when new data arrives or on manual Run workflow
"""

import argparse
import io
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import requests

from report_branding import REPORT_CREDIT, add_chart_credit

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

ARR_CSV_PATH = DATA_DIR / "arr_timeseries.csv"
ARR_JSON_PATH = DATA_DIR / "arr_timeseries.json"
COMPUTE_CSV_PATH = DATA_DIR / "compute_spend_timeseries.csv"
STATE_PATH = DATA_DIR / "arr_last_state.json"
CHART_PATH = REPORTS_DIR / "ai_arr_trends.png"

EPOCH_REVENUE_URL = "https://epoch.ai/data/ai_companies_revenue_reports.csv"
EPOCH_COMPUTE_URL = "https://epoch.ai/data/ai_companies_compute_spend.csv"

TARGET_COMPANIES = ["Anthropic", "OpenAI"]
HEADERS = {"User-Agent": "ai-arr-tracker/1.0 (+https://github.com)"}


def _pick_col(df: pd.DataFrame, candidates: List[str], contains_all: Optional[List[str]] = None) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if contains_all:
        for col in df.columns:
            cl = col.lower()
            if all(k in cl for k in contains_all):
                return col
    return None


def fetch_epoch_csv(url: str, timeout: int = 25) -> pd.DataFrame:
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text))


def normalize_epoch_series(df: pd.DataFrame, metric_kind: str) -> pd.DataFrame:
    """Extract clean (date, company, value_usd_b, source, confidence) rows for OpenAI & Anthropic."""
    comp_col = _pick_col(df, ["Company", "company", "Organization"])
    date_col = _pick_col(df, ["Date", "date", "Report date"])

    if metric_kind == "arr":
        val_col = _pick_col(
            df,
            ["Annualized revenue (USD)", "Annualized revenue", "ARR (USD)"],
            contains_all=["annualized", "revenue"],
        ) or _pick_col(df, ["Revenue (USD)", "Revenue"], contains_all=["revenue"])
    else:
        val_col = _pick_col(
            df,
            ["Compute spend (USD)", "Annualized compute spend (USD)", "Compute spending (USD)"],
            contains_all=["compute"],
        ) or _pick_col(df, ["Amount (USD)", "USD"], contains_all=["usd"])

    if not comp_col or not date_col or not val_col:
        raise ValueError(f"Unexpected CSV columns for {metric_kind}: {list(df.columns)}")

    src_col = _pick_col(df, ["Source", "source", "Reference", "Link"])
    conf_col = _pick_col(df, ["Confidence", "confidence"])

    sub = df[df[comp_col].astype(str).str.strip().isin(TARGET_COMPANIES)].copy()
    sub["date"] = pd.to_datetime(sub[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    sub["value_usd"] = pd.to_numeric(sub[val_col], errors="coerce")
    sub = sub.dropna(subset=["date", "value_usd"])
    sub = sub[sub["value_usd"] > 0]

    out = pd.DataFrame(
        {
            "date": sub["date"],
            "company": sub[comp_col].astype(str).str.strip(),
            "value_usd_b": (sub["value_usd"] / 1e9).round(3),
            "confidence": sub[conf_col].astype(str) if conf_col else "N/A",
            "source": sub[src_col].astype(str) if src_col else "Epoch AI",
        }
    )
    out = out.sort_values(["date", "company"]).drop_duplicates(subset=["date", "company"], keep="last").reset_index(drop=True)
    return out


def generate_arr_charts(arr_df: pd.DataFrame, compute_df: pd.DataFrame) -> Path:
    """Render minimalist dark-mode 2-panel comparison chart (ARR & Compute Spend)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    bg_outer = "#0D1017"
    bg_panel = "#12161F"
    border_col = "#222834"
    grid_col = "#242B38"
    text_main = "#F1F5F9"
    text_muted = "#94A3B8"

    colors = {
        "Anthropic": "#FB923C",
        "OpenAI": "#64D2FF",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=180)
    fig.patch.set_facecolor(bg_outer)

    panels = [
        (ax1, arr_df, "Annualized Revenue (ARR, $B)"),
        (ax2, compute_df, "Annualized Compute Spend ($B)"),
    ]

    for ax, df, title in panels:
        ax.set_facecolor(bg_panel)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(border_col)
            ax.spines[sp].set_linewidth(0.9)

        if not df.empty:
            for comp in TARGET_COMPANIES:
                sub = df[df["company"] == comp].sort_values("date")
                if sub.empty:
                    continue
                x_dt = pd.to_datetime(sub["date"])
                y_vals = sub["value_usd_b"].astype(float).values
                col = colors[comp]

                ax.plot(x_dt, y_vals, marker="o", markersize=4.5, linewidth=2.2, color=col, label=f"{comp} (${y_vals[-1]:.1f}B)", zorder=3)
                ax.fill_between(x_dt, 0, y_vals, color=col, alpha=0.08, zorder=1)

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
            ax.legend(loc="upper left", frameon=True, facecolor="#161B26", edgecolor=border_col, labelcolor=text_main, fontsize=9.5)
        else:
            ax.text(0.5, 0.5, "No data", color=text_muted, ha="center", va="center", transform=ax.transAxes)

        ax.yaxis.set_major_formatter("${x:.0f}B")
        ax.set_ylim(bottom=0)
        ax.tick_params(colors=text_muted, labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.55, color=grid_col, linewidth=0.7)
        ax.set_title(title, loc="left", color=text_main, fontsize=11.5, fontweight="bold", pad=10)

    latest_arr_date = arr_df["date"].max() if not arr_df.empty else "N/A"
    fig.suptitle(
        "OpenAI vs Anthropic: ARR & Compute Spend Trajectory",
        color=text_main,
        fontsize=14.5,
        fontweight="bold",
        x=0.025,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.025,
        0.02,
        f"Source: Epoch AI (epoch.ai/data/ai-companies) · Latest ARR data point: {latest_arr_date}",
        color=text_muted,
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.91])
    add_chart_credit(fig, footer_y=0.02)
    plt.savefig(CHART_PATH, dpi=180, facecolor=bg_outer)
    plt.close(fig)
    print(f"[Chart] Saved ARR trend chart to {CHART_PATH}")
    return CHART_PATH


def build_summary_lines(arr_df: pd.DataFrame, compute_df: pd.DataFrame) -> List[str]:
    lines = []
    for comp in TARGET_COMPANIES:
        a_sub = arr_df[arr_df["company"] == comp].sort_values("date")
        c_sub = compute_df[compute_df["company"] == comp].sort_values("date")

        if not a_sub.empty:
            cur = a_sub.iloc[-1]
            prev_str = ""
            if len(a_sub) >= 2:
                prev = a_sub.iloc[-2]
                diff = cur["value_usd_b"] - prev["value_usd_b"]
                pct = (diff / prev["value_usd_b"] * 100) if prev["value_usd_b"] > 0 else 0
                sign = "+" if diff >= 0 else ""
                prev_str = f" (직전 대비 {sign}${diff:.2f}B / {sign}{pct:.1f}%)"
            comp_str = ""
            if not c_sub.empty:
                c_cur = c_sub.iloc[-1]
                comp_str = f" | 컴퓨팅 지출 ${c_cur['value_usd_b']:.2f}B ({c_cur['date']})"
            lines.append(f"• <b>{comp}</b>: ARR <b>${cur['value_usd_b']:.2f}B</b> ({cur['date']}){prev_str}{comp_str}")
    return lines


def generate_markdown_report(arr_df: pd.DataFrame, compute_df: pd.DataFrame, today_str: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# OpenAI vs Anthropic ARR 브리핑 ({today_str} KST)",
        "",
        f"*{REPORT_CREDIT}*",
        "",
        "소스: [Epoch AI - Data on AI companies](https://epoch.ai/data/ai-companies) (CC-BY)",
        "",
        "| 기업 | 최신 ARR ($B) | 기준일 | 직전 발표 대비 | 최신 컴퓨팅 지출 ($B) | 기준일 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for comp in TARGET_COMPANIES:
        a_sub = arr_df[arr_df["company"] == comp].sort_values("date")
        c_sub = compute_df[compute_df["company"] == comp].sort_values("date")

        arr_val = f"${a_sub.iloc[-1]['value_usd_b']:.2f}B" if not a_sub.empty else "—"
        arr_dt = a_sub.iloc[-1]["date"] if not a_sub.empty else "—"
        delta_str = "—"
        if len(a_sub) >= 2:
            diff = a_sub.iloc[-1]["value_usd_b"] - a_sub.iloc[-2]["value_usd_b"]
            pct = (diff / a_sub.iloc[-2]["value_usd_b"] * 100) if a_sub.iloc[-2]["value_usd_b"] > 0 else 0
            sign = "+" if diff >= 0 else ""
            delta_str = f"{sign}${diff:.2f}B ({sign}{pct:.1f}%)"

        comp_val = f"${c_sub.iloc[-1]['value_usd_b']:.2f}B" if not c_sub.empty else "—"
        comp_dt = c_sub.iloc[-1]["date"] if not c_sub.empty else "—"
        lines.append(f"| **{comp}** | {arr_val} | {arr_dt} | {delta_str} | {comp_val} | {comp_dt} |")

    lines.extend(["", f"- **확인 시각:** {datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')}"])
    text = "\n".join(lines) + "\n"
    (REPORTS_DIR / "arr_latest_report.md").write_text(text, encoding="utf-8")
    (REPORTS_DIR / f"arr_report_{today_str}.md").write_text(text, encoding="utf-8")
    return text


def has_new_updates(arr_df: pd.DataFrame, compute_df: pd.DataFrame) -> bool:
    cur_state = {
        "arr_rows": len(arr_df),
        "arr_max_date": str(arr_df["date"].max()) if not arr_df.empty else "",
        "compute_rows": len(compute_df),
        "compute_max_date": str(compute_df["date"].max()) if not compute_df.empty else "",
    }
    changed = True
    if STATE_PATH.exists():
        try:
            old_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if old_state == cur_state:
                changed = False
        except Exception:
            pass
    STATE_PATH.write_text(json.dumps(cur_state, indent=2), encoding="utf-8")
    return changed


def send_telegram_briefing(arr_df: pd.DataFrame, compute_df: pd.DataFrame, today_str: str, is_new: bool) -> None:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[Telegram] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; skipping.")
        return

    event_name = os.getenv("GITHUB_EVENT_NAME", "")
    always_notify = os.getenv("ALWAYS_NOTIFY", "").lower() == "true"
    if not is_new and event_name != "workflow_dispatch" and not always_notify:
        print("[Telegram] No new ARR/Compute updates since last run; skipping notification.")
        return

    tag = "🆕 신규 업데이트" if is_new else "📊 정기 현황 확인"
    summary_lines = build_summary_lines(arr_df, compute_df)
    text = (
        f"🤖 <b>OpenAI vs Anthropic ARR 브리핑 ({today_str})</b> [{tag}]\n"
        f"<i>{REPORT_CREDIT}</i>\n\n" + "\n".join(summary_lines)
    )

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=15,
    )
    if not resp.ok:
        print(f"[Telegram] sendMessage error {resp.status_code}: {resp.text}")
        resp.raise_for_status()

    if CHART_PATH.exists():
        with open(CHART_PATH, "rb") as img_f:
            p_resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={"chat_id": chat_id, "caption": f"📈 OpenAI vs Anthropic ARR & Compute Spend ({today_str})\n{REPORT_CREDIT}"},
                files={"photo": img_f},
                timeout=30,
            )
            if not p_resp.ok:
                print(f"[Telegram] sendPhoto error {p_resp.status_code}: {p_resp.text}")
                p_resp.raise_for_status()

    print("[Telegram] Briefing and chart sent successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI vs Anthropic ARR Tracker")
    parser.add_argument("--seed-arr", type=str, default=None, help="Offline ARR JSON for sandbox testing")
    parser.add_argument("--seed-compute", type=str, default=None, help="Offline Compute JSON for sandbox testing")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now(KST).strftime("%Y-%m-%d")

    if args.seed_arr:
        arr_df = pd.DataFrame(json.loads(Path(args.seed_arr).read_text(encoding="utf-8")))
        compute_df = pd.DataFrame(json.loads(Path(args.seed_compute).read_text(encoding="utf-8"))) if args.seed_compute else pd.DataFrame(columns=["date", "company", "value_usd_b"])
    else:
        raw_arr = fetch_epoch_csv(EPOCH_REVENUE_URL)
        arr_df = normalize_epoch_series(raw_arr, "arr")
        try:
            raw_comp = fetch_epoch_csv(EPOCH_COMPUTE_URL)
            compute_df = normalize_epoch_series(raw_comp, "compute")
        except Exception as exc:
            print(f"[ComputeSpend] warning: {exc}")
            compute_df = pd.DataFrame(columns=["date", "company", "value_usd_b", "confidence", "source"])

    arr_df.to_csv(ARR_CSV_PATH, index=False, encoding="utf-8-sig")
    arr_df.to_json(ARR_JSON_PATH, orient="records", indent=2, force_ascii=False)
    if not compute_df.empty:
        compute_df.to_csv(COMPUTE_CSV_PATH, index=False, encoding="utf-8-sig")

    is_new = has_new_updates(arr_df, compute_df)
    generate_arr_charts(arr_df, compute_df)
    report = generate_markdown_report(arr_df, compute_df, today_str)
    print(report)
    send_telegram_briefing(arr_df, compute_df, today_str, is_new)


if __name__ == "__main__":
    main()