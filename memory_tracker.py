#!/usr/bin/env python3
"""
Daily DRAM & NAND Flash Price Tracker (DRAMeXchange Free Public Data)
- Scrapes free public spot & contract tables from https://www.dramexchange.com/
- Stacks daily snapshots into wide-format CSV (data/memory_prices_daily.csv) & JSON
- Computes DoD (1D) & WoW (7D) % changes
- Generates minimalist dark-mode trend chart (reports/memory_daily_trends.png)
- Generates Markdown briefing report (reports/memory_latest_report.md)
- Sends Telegram text + chart briefing if TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID are set
"""

import argparse
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import requests

from report_branding import REPORT_CREDIT, add_chart_credit

KST = timezone(timedelta(hours=9))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

CSV_PATH = DATA_DIR / "memory_prices_daily.csv"
JSON_PATH = DATA_DIR / "memory_prices_daily.json"
CHART_PATH = REPORTS_DIR / "memory_daily_trends.png"

DRAMEXCHANGE_URL = "https://www.dramexchange.com/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Ordered columns for wide CSV stacking (mirrors DRAMeXchange spot & contract structure)
TRACKED_ITEMS: List[Tuple[str, List[str]]] = [
    ("DDR5 16Gb", ["DDR5 16Gb (2Gx8) 4800/5600", "DDR5 16Gb (2Gx8)"]),
    ("DDR4 16Gb", ["DDR4 16Gb (2Gx8) 3200"]),
    ("DDR4 8Gb", ["DDR4 8Gb (1Gx8) 3200"]),
    ("DDR4 8Gb eTT", ["DDR4 8Gb (1Gx8) eTT"]),
    ("DDR5 UDIMM 16GB", ["DDR5 UDIMM 16GB"]),
    ("DDR5 RDIMM 32GB", ["DDR5 RDIMM 32GB"]),
    ("DDR4 UDIMM 16GB", ["DDR4 UDIMM 16GB"]),
    ("GDDR6 8Gb", ["GDDR6 8Gb"]),
    ("SLC 2Gb", ["SLC 2Gb 256MBx8"]),
    ("MLC 64Gb", ["MLC 64Gb 8GBx8"]),
    ("MLC 32Gb", ["MLC 32Gb 4GBx8"]),
    ("DDR4 8Gb", ["512Gb TLC"]),
    ("256Gb TLC Wafer", ["256Gb TLC"]),
    ("DDR5 8GB Contract", ["DDR5 8GB SO-DIMM"]),
    ("DDR4 16GB Contract", ["DDR4 16GB SO-DIMM"]),
    ("NAND 128Gb MLC Contract", ["NAND 128Gb 16Gx8 MLC"]),
]

CHART_ITEMS = [
    "DDR5 16Gb",
    "DDR4 16Gb",
    "DDR5 RDIMM 32GB",
    "DDR5 UDIMM 16GB",
    "DDR4 8Gb",
    "MLC 64Gb",
]


def _parse_float(text: str) -> Optional[float]:
    cleaned = re.sub(r"[^0-9.\-]", "", (text or "").strip())
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def _match_item_key(raw_name: str) -> Optional[str]:
    norm = " ".join((raw_name or "").split()).lower()
    # Skip eTT unless explicitly matched
    for key, patterns in TRACKED_ITEMS:
        for pat in patterns:
            pat_l = pat.lower()
            if pat_l in norm:
                if "ett" not in pat_l and "ett" in norm:
                    continue
                return key
    return None


def fetch_dramexchange_prices(timeout: int = 25) -> Dict[str, float]:
    """Parse free public spot and contract prices from DRAMeXchange homepage."""
    resp = requests.get(DRAMEXCHANGE_URL, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    extracted: Dict[str, float] = {}
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue

        avg_col_idx: Optional[int] = None
        for r in rows:
            cells = [c.get_text(" ", strip=True) for c in r.find_all(["th", "td"])]
            if not cells:
                continue

            # Detect header row to locate Session Avg. or Avg. column
            cells_lower = [c.lower() for c in cells]
            if any("session avg" in c or c == "avg." or c == "avg" for c in cells_lower):
                for idx, h in enumerate(cells_lower):
                    if "session avg" in h or h in ("avg.", "avg"):
                        avg_col_idx = idx
                        break
                continue

            if len(cells) < 4:
                continue

            item_key = _match_item_key(cells[0])
            if not item_key or item_key in extracted:
                continue

            val: Optional[float] = None
            if avg_col_idx is not None and avg_col_idx < len(cells):
                val = _parse_float(cells[avg_col_idx])

            # Fallback heuristic by column count if header wasn't matched
            if val is None:
                if len(cells) >= 7:
                    val = _parse_float(cells[5])  # Session Avg.
                elif len(cells) >= 4:
                    val = _parse_float(cells[3])  # Contract Avg.

            if val is not None:
                extracted[item_key] = round(val, 3)

    print(f"[DRAMeXchange] Extracted {len(extracted)}/{len(TRACKED_ITEMS)} memory price items.")
    return extracted


def upsert_memory_timeseries(today_str: str, prices: Dict[str, float]) -> pd.DataFrame:
    """Stack daily snapshot row into wide CSV/JSON sorted by date."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["date"] + [k for k, _ in TRACKED_ITEMS]

    new_row: Dict[str, object] = {"date": today_str}
    for k, _ in TRACKED_ITEMS:
        new_row[k] = prices.get(k)

    new_df = pd.DataFrame([new_row], columns=cols)
    if CSV_PATH.exists():
        hist_df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
        hist_df.columns = [str(c).lstrip("\ufeff").strip() for c in hist_df.columns]
        hist_df = hist_df.loc[:, ~hist_df.columns.duplicated(keep="last")]
        for c in cols:
            if c not in hist_df.columns:
                hist_df[c] = None
        combined = pd.concat([hist_df[cols], new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.loc[:, ~combined.columns.duplicated(keep="last")]

    combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")
    combined = combined.drop_duplicates(subset=["date"], keep="last")
    combined = combined.sort_values("date").reset_index(drop=True)

    combined.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    combined.to_json(JSON_PATH, orient="records", indent=2, force_ascii=False)
    return combined


def _calc_pct_change(df: pd.DataFrame, col: str, days_back: int) -> Optional[float]:
    sub = df[["date", col]].dropna()
    if len(sub) < 2:
        return None
    cur_date = pd.to_datetime(sub.iloc[-1]["date"])
    cur_val = float(sub.iloc[-1][col])

    if days_back == 1:
        prev_val = float(sub.iloc[-2][col])
    else:
        target = (cur_date - timedelta(days=days_back)).strftime("%Y-%m-%d")
        older = sub[sub["date"] <= target]
        if older.empty:
            return None
        prev_val = float(older.iloc[-1][col])

    if prev_val <= 0:
        return None
    return round(((cur_val - prev_val) / prev_val) * 100, 2)


def generate_memory_chart(df: pd.DataFrame, days: int = 2000) -> Path:
    """Render minimalist dark-mode 2x3 chart for key DRAM & NAND prices."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    bg_outer = "#0D1017"
    bg_panel = "#12161F"
    border_col = "#222834"
    grid_col = "#242B38"
    text_main = "#F1F5F9"
    text_muted = "#94A3B8"
    line_col = "#38BDF8"

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), dpi=180)
    fig.patch.set_facecolor(bg_outer)
    cmap = LinearSegmentedColormap.from_list("sky_fade", [(0.22, 0.74, 0.97, 0.0), (0.22, 0.74, 0.97, 0.24)])

    recent = df.tail(days).copy()

    for ax, item in zip(axes.flatten(), CHART_ITEMS):
        ax.set_facecolor(bg_panel)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(border_col)
            ax.spines[sp].set_linewidth(0.9)

        sub = recent[["date", item]].dropna() if item in recent.columns else pd.DataFrame()
        if not sub.empty:
            x_dt = pd.to_datetime(sub["date"])
            y_vals = sub[item].astype(float).values
            y_min, y_max = float(y_vals.min()), float(y_vals.max())
            pad = max((y_max - y_min) * 0.25, y_max * 0.03, 0.2)
            y_bot, y_top = max(0.0, y_min - pad), y_max + pad

            if len(x_dt) > 1:
                ax.plot(x_dt, y_vals, color=line_col, linewidth=1.9, zorder=3)
                z = np.linspace(0, 1, 100).reshape(-1, 1)
                x_num = mdates.date2num(x_dt)
                im = ax.imshow(
                    z,
                    aspect="auto",
                    cmap=cmap,
                    origin="lower",
                    extent=[x_num[0], x_num[-1], y_bot, y_top],
                    zorder=1,
                )
                poly = ax.fill_between(x_dt, y_bot, y_vals, facecolor="none", edgecolor="none", zorder=2)
                im.set_clip_path(poly.get_paths()[0], transform=ax.transData)
            else:
                ax.scatter(x_dt, y_vals, color=line_col, s=48, zorder=4)

            ax.set_ylim(y_bot, y_top)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
            if len(x_dt) >= 12:
                ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=6))
            else:
                ax.set_xticks(x_dt)
            ax.set_title(f"{item}  (${y_vals[-1]:,.2f})", loc="left", color=text_main, fontsize=11, fontweight="bold", pad=8)
        else:
            ax.set_title(f"{item}  (No data)", loc="left", color=text_muted, fontsize=11, pad=8)

        ax.yaxis.set_major_formatter("${x:,.2f}")
        ax.tick_params(colors=text_muted, labelsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.55, color=grid_col, linewidth=0.7)

    fig.suptitle(
        "DRAM & NAND Flash Daily Spot Price Trend (USD, DRAMeXchange)",
        color=text_main,
        fontsize=14,
        fontweight="bold",
        x=0.03,
        ha="left",
        y=0.97,
    )
    fig.text(
        0.03,
        0.015,
        "Source: DRAMeXchange Public Spot & Contract Quotes · Auto-stacked daily",
        color=text_muted,
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0.01, 0.035, 0.99, 0.94])
    add_chart_credit(fig, footer_y=0.015)
    plt.savefig(CHART_PATH, dpi=180, facecolor=bg_outer)
    plt.close(fig)
    print(f"[Chart] Saved memory trend chart to {CHART_PATH}")
    return CHART_PATH


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}%"


def generate_markdown_report(df: pd.DataFrame, target_date: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    row = df[df["date"] == target_date].iloc[-1]

    lines = [
        f"# DRAM · NAND Flash 일일 가격 브리핑 ({target_date} KST)",
        "",
        f"*{REPORT_CREDIT}*",
        "",
        "단위: USD · 출처: [DRAMeXchange](https://www.dramexchange.com/) 무료 공개 시세",
        "",
        "| 품목 | 현재가 (USD) | 전일 대비 (1D) | 7일 대비 (7D) |",
        "| :--- | :---: | :---: | :---: |",
    ]

    for item, _ in TRACKED_ITEMS:
        val = row.get(item)
        val_str = f"${float(val):,.3f}" if pd.notna(val) else "—"
        d1 = _calc_pct_change(df, item, 1)
        d7 = _calc_pct_change(df, item, 7)
        lines.append(f"| **{item}** | {val_str} | {_fmt_pct(d1)} | {_fmt_pct(d7)} |")

    lines.extend(["", f"- **누적 일수:** {len(df)}일", f"- **생성 시각:** {datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')}"])
    text = "\n".join(lines) + "\n"
    (REPORTS_DIR / f"memory_report_{target_date}.md").write_text(text, encoding="utf-8")
    (REPORTS_DIR / "memory_latest_report.md").write_text(text, encoding="utf-8")
    return text


def send_telegram_briefing(df: pd.DataFrame, target_date: str) -> None:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[Telegram] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; skipping.")
        return

    row = df[df["date"] == target_date].iloc[-1]
    msg_lines = [
        f"💾 <b>DRAM · NAND 일일 시세 브리핑 ({target_date})</b>",
        f"<i>{REPORT_CREDIT}</i>\n",
    ]
    for item in CHART_ITEMS + ["DDR5 8GB Contract", "NAND 128Gb MLC Contract"]:
        val = row.get(item)
        if pd.isna(val):
            continue
        d1 = _calc_pct_change(df, item, 1)
        msg_lines.append(f"• <b>{item}</b>: ${float(val):,.3f} (1D: {_fmt_pct(d1)})")

    text = "\n".join(msg_lines)
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=15,
    )
    resp.raise_for_status()

    if CHART_PATH.exists():
        with open(CHART_PATH, "rb") as img_f:
            p_resp = requests.post(
                f"https://api.telegram.org/bot{token}/sendPhoto",
                data={"chat_id": chat_id, "caption": f"📈 DRAM & NAND 일별 가격 추이 ({target_date})\n{REPORT_CREDIT}"},
                files={"photo": img_f},
                timeout=30,
            )
            p_resp.raise_for_status()
    print("[Telegram] Memory briefing and chart sent successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily DRAM & NAND Price Tracker")
    parser.add_argument("--seed-file", type=str, default=None, help="Optional JSON snapshot for offline testing")
    args = parser.parse_args()

    today_str = datetime.now(KST).strftime("%Y-%m-%d")
    if args.seed_file:
        seed = json.loads(Path(args.seed_file).read_text(encoding="utf-8"))
        today_str = seed.get("date", today_str)
        prices = {k: v for k, v in seed.items() if k != "date"}
    else:
        prices = fetch_dramexchange_prices()

    df = upsert_memory_timeseries(today_str, prices)
    generate_memory_chart(df)
    report = generate_markdown_report(df, today_str)
    print(report)
    send_telegram_briefing(df, today_str)


if __name__ == "__main__":
    main()
