import os
import html
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
import requests
import yfinance as yf

from report_branding import REPORT_CREDIT

KST = timezone(timedelta(hours=9))
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

TICKERS = {
    "미국 지수": [
        ("S&P 500", "^GSPC"),
        ("나스닥 종합", "^IXIC"),
        ("다우존스", "^DJI"),
    ],
    "미국 선물": [
        ("S&P 500 선물", "ES=F"),
        ("나스닥 100 선물", "NQ=F"),
        ("다우 선물", "YM=F"),
    ],
    "아시아·변동성": [
        ("니케이 225 선물", "NKD=F"),
        ("VIX", "^VIX"),
    ],
    "원유·금속": [
        ("WTI 원유", "CL=F"),
        ("브렌트유", "BZ=F"),
        ("금 선물", "GC=F"),
        ("은 선물", "SI=F"),
        ("구리 선물", "HG=F"),
    ],
    "미 국채 금리(%)": [
        ("미국 5년물", "^FVX"),
        ("미국 10년물", "^TNX"),
        ("미국 30년물", "^TYX"),
    ],
}

RSS_FEEDS = [
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
    ("Investing.com", "https://www.investing.com/rss/news_25.rss"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
]

PRIORITY_KEYWORDS = [
    "hedge fund", "bankruptcy", "liquidation", "forced selling",
    "margin call", "cta", "short-covering", "short covering",
    "short squeeze", "long position", "call option", "put option",
    "positioning", "options", "fed", "treasury", "opec", "ai", "nvidia",
]


def fetch_quote(symbol: str):
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="1d")
        hist = hist.dropna(subset=["Close"])
        if len(hist) < 2:
            return None
        last = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2])
        diff = last - prev
        pct = (diff / prev) * 100 if prev else 0.0
        return last, diff, pct
    except Exception:
        return None


def fetch_top_news(limit: int = 5):
    articles = []
    headers = {"User-Agent": "Mozilla/5.0"}
    for source, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:15]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                if not title or not link:
                    continue
                lower = title.lower()
                score = sum(1 for kw in PRIORITY_KEYWORDS if kw in lower)
                articles.append((score, source, title, link))
        except Exception:
            continue

    articles.sort(key=lambda x: x[0], reverse=True)
    seen = set()
    top = []
    for score, source, title, link in articles:
        key = title[:40].lower()
        if key not in seen:
            seen.add(key)
            top.append((source, title, link))
        if len(top) >= limit:
            break
    return top


def build_message() -> str:
    now_kst = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    lines = [
        "<b>📊 미국 증시 &amp; 거시지표 모닝 브리핑</b>",
        f"<i>기준: {now_kst}</i>",
        f"<i>{REPORT_CREDIT}</i>\n",
    ]

    for section, items in TICKERS.items():
        lines.append(f"<b>[{section}]</b>")
        for name, sym in items:
            res = fetch_quote(sym)
            if res is None:
                lines.append(f"• {name}: 확인 불가")
            else:
                last, diff, pct = res
                sign = "+" if diff >= 0 else ""
                if "국채" in section:
                    lines.append(f"• {name}: <b>{last:.2f}%</b> ({sign}{diff*100:.1f}bp / {sign}{pct:.2f}%)")
                else:
                    lines.append(f"• {name}: <b>{last:,.2f}</b> ({sign}{diff:,.2f} / {sign}{pct:.2f}%)")
        lines.append("")

    lines.append("<b>[주요 증시 이슈 Top 5]</b>")
    news = fetch_top_news(5)
    if not news:
        lines.append("• 뉴스 조회 실패")
    else:
        for i, (source, title, link) in enumerate(news, 1):
            safe_title = html.escape(title)
            lines.append(f'{i}. [{source}] <a href="{link}">{safe_title}</a>')

    return "\n".join(lines)


def send_telegram(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for chunk in [text[i:i+4000] for i in range(0, len(text), 4000)]:
        resp = requests.post(
            url,
            json={
                "chat_id": CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        resp.raise_for_status()


if __name__ == "__main__":
    msg = build_message()
    send_telegram(msg)