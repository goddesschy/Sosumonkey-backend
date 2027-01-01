"""
소수몽키 백엔드 — Day 4 (/history 추가: 일별 종가 + MA50/MA200 + 골든/데드크로스)
Render IP 실측 결론:
  ✅ 작동: income_stmt / balance_sheet / quarterly_* / history / dividends / fast_info
  ⚠️ history_metadata: 단독 접근 시 간헐 차단 → .history()를 먼저 부르면 그 응답에서 안정적으로 채워짐
  ❌ 차단: .info / get_info / funds_data (quoteSummary 계열, YFRateLimitError)
설계:
  - 종목명/타입 = .history() 선호출 후 history_metadata 에서
  - 가격/시총/52주/MA = fast_info (+history 폴백)
  - 개별주 펀더멘털 = 재무제표 직접 계산 (.info 원값과 대조 검증 완료)
  - ETF 운용보수/카테고리 = funds_data 시도 → 막히면 ETF_OVERRIDES(정적 맵)에서 보충

단위: operatingMargin/roe/revenueGrowth = 소수 / dividendYield/debtToEquity/expenseRatio = 퍼센트값
"""

import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, request
from flask_cors import CORS
import yfinance as yf

app = Flask(__name__)
CORS(app)

# funds_data가 Render에서 차단되므로, 보유 ETF의 정적 정보를 직접 보관(운용보수는 거의 안 변함).
# 새 ETF 보유 시 여기에 한 줄 추가. AUM은 변동성이 커서 생략(필요 시 별도 소스).
ETF_OVERRIDES = {
    "SOXL": {"expenseRatio": 0.75, "category": "Trading--Leveraged Equity", "isLeveraged": True},
    "SOXX": {"expenseRatio": 0.35, "category": "Technology", "isLeveraged": False},
    "SMH":  {"expenseRatio": 0.35, "category": "Technology", "isLeveraged": False},
}


def num(v):
    if v is None:
        return None
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except Exception:
        return None


def L(df, *labels, col=0):
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            try:
                return num(df.loc[label].iloc[col])
            except Exception:
                continue
    return None


def ttm(qdf, *labels, n=4):
    if qdf is None or getattr(qdf, "empty", True):
        return None
    for label in labels:
        if label in qdf.index:
            try:
                vals = qdf.loc[label].dropna().iloc[:n]
                return float(vals.sum()) if len(vals) > 0 else None
            except Exception:
                continue
    return None


def safe_attr(obj, name):
    try:
        return num(getattr(obj, name, None))
    except Exception:
        return None


def beta_from(stock_close, spy_close):
    try:
        s = stock_close.pct_change().dropna()
        m = spy_close.pct_change().dropna()
        j = s.to_frame("s").join(m.to_frame("m"), how="inner").dropna()
        if len(j) < 30:
            return None
        var = np.var(j["m"])
        return float(np.cov(j["s"], j["m"])[0, 1] / var) if var else None
    except Exception:
        return None


def dividend_yield_ttm(t, price):
    try:
        dv = t.dividends
        if dv is None or len(dv) == 0:
            return 0.0
        if not price:
            return None
        cutoff = dv.index.max() - pd.Timedelta(days=365)
        return round(float(dv[dv.index >= cutoff].sum()) / price * 100, 4)
    except Exception:
        return None


@app.route("/")
def health():
    return jsonify({"status": "ok"})


@app.route("/quote")
def quote():
    symbol = (request.args.get("ticker") or "").strip().upper()
    if not symbol:
        return jsonify({"ok": False, "error": "ticker 파라미터가 필요합니다. 예: /quote?ticker=AAPL"}), 400

    try:
        t = yf.Ticker(symbol)

        # 1) history 먼저 (chart 엔드포인트=안정) → history_metadata 채워짐 + beta에 재사용
        hist = None
        try:
            hist = t.history(period="1y", auto_adjust=True)
        except Exception:
            hist = None

        meta = {}
        try:
            meta = t.history_metadata or {}
        except Exception:
            meta = {}
        name = meta.get("longName") or meta.get("shortName") or symbol
        qtype = (meta.get("instrumentType") or "").upper()

        # 2) fast_info → 가격/시총/52주/MA (+history 폴백)
        fi = t.fast_info
        price = safe_attr(fi, "last_price") or num(meta.get("regularMarketPrice"))
        market_cap = safe_attr(fi, "market_cap")
        currency = safe_attr(fi, "currency") or meta.get("currency")
        week52_high = safe_attr(fi, "year_high") or num(meta.get("fiftyTwoWeekHigh"))
        week52_low = safe_attr(fi, "year_low") or num(meta.get("fiftyTwoWeekLow"))
        ma50 = safe_attr(fi, "fifty_day_average")
        ma200 = safe_attr(fi, "two_hundred_day_average")
        if hist is not None and not hist.empty:
            c = hist["Close"]
            if week52_high is None: week52_high = float(c.max())
            if week52_low is None: week52_low = float(c.min())
            if ma50 is None and len(c) >= 50: ma50 = float(c.tail(50).mean())
            if ma200 is None and len(c) >= 200: ma200 = float(c.tail(200).mean())
            if price is None: price = float(c.iloc[-1])

        out = {
            "ok": True, "ticker": symbol, "type": qtype or "UNKNOWN", "name": name,
            "price": price, "currency": currency, "marketCap": market_cap,
            "week52High": week52_high, "week52Low": week52_low, "ma50": ma50, "ma200": ma200,
            "dividendYield": dividend_yield_ttm(t, price),
            "trailingPE": None, "trailingEps": None, "roe": None, "debtToEquity": None,
            "operatingMargin": None, "revenueGrowth": None, "beta": None,
            "expenseRatio": None, "aum": None, "category": None, "isLeveraged": None,
            "source": "yfinance(statements)",
        }
        diag = {}

        if qtype == "ETF":
            cat = None
            er = None
            try:
                fd = t.funds_data
                ov = getattr(fd, "fund_overview", None) or {}
                cat = ov.get("categoryName")
                fo = getattr(fd, "fund_operations", None)
                if fo is not None and not fo.empty and "Annual Report Expense Ratio" in fo.index:
                    v = num(fo.loc["Annual Report Expense Ratio"].iloc[0])
                    er = round(v * 100, 4) if v is not None else None
                diag["fundsData"] = "ok"
            except Exception as e:
                diag["fundsData"] = f"ERR {type(e).__name__}"

            ov_map = ETF_OVERRIDES.get(symbol, {})
            out["expenseRatio"] = er if er is not None else ov_map.get("expenseRatio")
            out["category"] = cat or ov_map.get("category")
            lname = (name or "").lower()
            inferred = ("leverage" in (out["category"] or "").lower()) or bool(re.search(r"\b[23]x\b", lname)) or ("bull" in lname or "bear" in lname)
            out["isLeveraged"] = ov_map.get("isLeveraged", inferred)
            if symbol in ETF_OVERRIDES and diag.get("fundsData", "").startswith("ERR"):
                diag["etfSource"] = "override"

        else:
            inc = t.income_stmt
            qi = t.quarterly_income_stmt
            qbs = t.quarterly_balance_sheet
            bs = t.balance_sheet
            diag = {"incOk": not getattr(inc, "empty", True),
                    "qiOk": not getattr(qi, "empty", True),
                    "qbsOk": not getattr(qbs, "empty", True)}

            rev_a = L(inc, "Total Revenue", "Operating Revenue")
            opinc_a = L(inc, "Operating Income", "Total Operating Income As Reported")
            out["operatingMargin"] = round(opinc_a / rev_a, 5) if (opinc_a and rev_a) else None

            qrev0 = L(qi, "Total Revenue", "Operating Revenue", col=0)
            qrev4 = L(qi, "Total Revenue", "Operating Revenue", col=4)
            out["revenueGrowth"] = round((qrev0 - qrev4) / qrev4, 5) if (qrev0 and qrev4) else None

            eps_ttm = ttm(qi, "Diluted EPS", "Basic EPS") or L(inc, "Diluted EPS", "Basic EPS")
            out["trailingEps"] = round(eps_ttm, 2) if eps_ttm else None
            out["trailingPE"] = round(price / eps_ttm, 2) if (price and eps_ttm and eps_ttm > 0) else None

            ni_ttm = ttm(qi, "Net Income", "Net Income Common Stockholders")
            equity = L(qbs, "Stockholders Equity", "Common Stock Equity") or L(bs, "Stockholders Equity", "Common Stock Equity")
            out["roe"] = round(ni_ttm / equity, 4) if (ni_ttm and equity) else None

            debt = L(qbs, "Total Debt") or L(bs, "Total Debt")
            out["debtToEquity"] = round(debt / equity * 100, 2) if (debt and equity) else None

            if hist is not None and not hist.empty:
                try:
                    spy = yf.Ticker("SPY").history(period="1y", auto_adjust=True)["Close"]
                    b = beta_from(hist["Close"], spy)
                    out["beta"] = round(b, 3) if b else None
                except Exception:
                    out["beta"] = None

        if price is None and market_cap is None and out["operatingMargin"] is None and out["expenseRatio"] is None:
            return jsonify({"ok": False, "ticker": symbol,
                            "error": "yfinance 데이터 없음(차단 의심). Render 로그 확인.",
                            "_diag": diag}), 502

        out["_diag"] = diag
        return jsonify(out)

    except Exception as e:
        return jsonify({"ok": False, "ticker": symbol, "error": f"{type(e).__name__}: {e}"}), 502


def fv(x):
    return None if x is None or pd.isna(x) else round(float(x), 4)


@app.route("/history")
def history():
    """Day 4: 일별 종가 + MA50/MA200 (서버 계산) + 골든/데드크로스 판정."""
    symbol = (request.args.get("ticker") or "").strip().upper()
    if not symbol:
        return jsonify({"ok": False, "error": "ticker 파라미터가 필요합니다. 예: /history?ticker=AAPL"}), 400

    try:
        hist = yf.Ticker(symbol).history(period="2y", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist:
            return jsonify({"ok": False, "ticker": symbol,
                            "error": "yfinance 일별 데이터 없음(차단 의심). Render 로그 확인."}), 502

        close = hist["Close"].dropna()
        ma50 = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()

        # MA50 - MA200 부호 변화 지점 찾기 (MA200이 계산되는 구간만)
        diff = (ma50 - ma200).dropna()
        d = diff.values
        dates = diff.index
        last_cross = None
        for i in range(len(d) - 1, 0, -1):
            if d[i - 1] * d[i] < 0:
                last_cross = {
                    "type": "golden" if d[i] > 0 else "dead",
                    "date": dates[i].strftime("%Y-%m-%d"),
                    "sessionsAgo": int(len(d) - 1 - i),
                }
                break

        trend = None
        if len(d) > 0:
            trend = "above" if d[-1] > 0 else "below"  # MA50 > MA200 이면 "above"

        tail = pd.DataFrame({"close": close, "ma50": ma50, "ma200": ma200}).tail(252)
        series = [
            {"date": idx.strftime("%Y-%m-%d"), "close": fv(r.close), "ma50": fv(r.ma50), "ma200": fv(r.ma200)}
            for idx, r in tail.iterrows()
        ]

        return jsonify({
            "ok": True, "ticker": symbol,
            "asOf": close.index[-1].strftime("%Y-%m-%d"),
            "lastClose": fv(close.iloc[-1]),
            "ma50": fv(ma50.iloc[-1]),
            "ma200": fv(ma200.iloc[-1]),
            "trend": trend,                 # MA50 vs MA200 현재 위치: above / below / null(데이터 부족)
            "lastCross": last_cross,        # 최근 골든/데드크로스 (없으면 null)
            "sessions": len(close),
            "series": series,               # 최근 252거래일
            "source": "yfinance(history 2y)",
        })

    except Exception as e:
        return jsonify({"ok": False, "ticker": symbol, "error": f"{type(e).__name__}: {e}"}), 502


def news_items(raw, limit=6):
    """Day 5: 뉴스 최대 limit건. yfinance 신/구 포맷 모두 처리."""
    from datetime import datetime, timezone
    out = []
    for n in raw:
        c = n.get("content") or n
        title = c.get("title") or n.get("title")
        if not title:
            continue
        link = ((c.get("canonicalUrl") or {}).get("url")
                or (c.get("clickThroughUrl") or {}).get("url")
                or n.get("link"))
        publisher = (c.get("provider") or {}).get("displayName") or n.get("publisher")
        published = c.get("pubDate") or c.get("displayTime")
        if not published and n.get("providerPublishTime"):
            published = datetime.fromtimestamp(n["providerPublishTime"], tz=timezone.utc).isoformat()
        out.append({"title": title, "publisher": publisher, "link": link, "published": published})
        if len(out) >= limit:
            break
    return out


def consensus_info(t, diag):
    """Day 5: 애널리스트 목표가 + 추천 분포(최근 0m). 실패 필드는 None."""
    res = {"priceTargets": None, "ratings": None}
    try:
        apt = t.analyst_price_targets or {}
        res["priceTargets"] = {k: num(apt.get(k)) for k in ("current", "low", "high", "mean", "median")}
        diag["analystPriceTargets"] = "ok"
    except Exception as e:
        diag["analystPriceTargets"] = f"ERR {type(e).__name__}"
    try:
        rs = t.recommendations_summary
        row = rs[rs["period"] == "0m"].iloc[0]
        res["ratings"] = {k: int(row[k]) for k in ("strongBuy", "buy", "hold", "sell", "strongSell") if k in row}
        diag["recommendationsSummary"] = "ok"
    except Exception as e:
        diag["recommendationsSummary"] = f"ERR {type(e).__name__}"
    return res


@app.route("/extra")
def extra():
    symbol = (request.args.get("ticker") or "").strip().upper()
    if not symbol:
        return jsonify({"ok": False, "error": "ticker 파라미터가 필요합니다. 예: /extra?ticker=AAPL"}), 400

    diag = {}
    try:
        t = yf.Ticker(symbol)
        news = []
        try:
            news = news_items(t.news or [])
            diag["news"] = "ok"
        except Exception as e:
            diag["news"] = f"ERR {type(e).__name__}: {str(e)[:160]}"
        if not news:
            # 대체 경로: yfinance 검색 엔드포인트의 뉴스
            try:
                news = news_items(yf.Search(symbol, news_count=6).news or [])
                diag["newsFallback"] = f"search {len(news)}"
            except Exception as e:
                diag["newsFallback"] = f"ERR {type(e).__name__}: {str(e)[:160]}"
        cons = consensus_info(t, diag)

        if not news and cons["priceTargets"] is None and cons["ratings"] is None:
            return jsonify({"ok": False, "ticker": symbol,
                            "error": "뉴스·컨센서스 데이터 없음(차단 의심). Render 로그 확인.",
                            "_diag": diag}), 502

        return jsonify({
            "ok": True, "ticker": symbol,
            "news": news,                  # 최대 6건
            "consensus": cons,             # priceTargets / ratings (실패 시 null)
            "source": "yfinance(news, analyst)",
            "_diag": diag,
        })
    except Exception as e:
        return jsonify({"ok": False, "ticker": symbol, "error": f"{type(e).__name__}: {e}"}), 502


# ── Day 6: 모바일 계기판용 /market, /candles ─────────────────────────────
_cache = {}
_locks = {}
_locks_guard = threading.Lock()


def cached(key, ttl, fn):
    """성공 결과만 ttl초 보관. 실패하면 이전 값을 돌려주고, 없으면 예외를 그대로 올린다."""
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:  # 같은 자료를 동시에 두 번 받지 않게
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        try:
            val = fn()
        except Exception:
            if hit:
                return hit[1]
            raise
        if len(_cache) > 60:
            for k in [k for k in list(_cache) if k.startswith("px:")][:30]:
                _cache.pop(k, None)
        _cache[key] = (time.time(), val)
        return val


def fetch_csv(url):
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def fred(series, days=800):
    start = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    df = fetch_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}")
    s = pd.to_numeric(df[series], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    s = s.dropna()
    if s.empty:
        raise ValueError(f"{series} 빈 응답")
    return s


def daily_close(symbol, period="1y"):
    h = yf.Ticker(symbol).history(period=period)
    if h is None or h.empty:
        raise ValueError(f"{symbol} 빈 응답")
    c = h["Close"].dropna()
    c.index = c.index.tz_localize(None)
    return c


def sp500():
    df = fetch_csv("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv")
    return {s.replace(".", "-"): sec for s, sec in zip(df["Symbol"], df["GICS Sector"])}


def us_quotes():
    """시총 20억 달러 이상 미국 종목 시세 (Yahoo 스크리너)."""
    from yfinance import EquityQuery as Q
    q = Q("and", [Q("eq", ["region", "us"]), Q("gt", ["intradaymarketcap", 2e9])])
    keep = ("shortName", "regularMarketPrice", "regularMarketChangePercent", "marketCap", "fiftyDayAverage",
            "twoHundredDayAverage", "forwardPE", "trailingPE", "epsForward", "epsTrailingTwelveMonths", "regularMarketTime")
    def page(off):
        return yf.screen(q, size=250, offset=off, sortField="intradaymarketcap", sortAsc=False)
    first = page(0)
    with ThreadPoolExecutor(3) as ex:
        rest = list(ex.map(page, range(250, min(first["total"], 6000), 250)))
    out = {x["symbol"]: {k: x.get(k) for k in keep} for r in [first] + rest for x in r["quotes"]}
    if not out:
        raise ValueError("스크리너 빈 응답")
    return out


def members():
    sec = cached("sp500", 86400, sp500)
    qs = cached("quotes", 600, us_quotes)
    return [dict(qs[s], symbol=s, sector=sec[s]) for s in sec if s in qs], len(sec)


DUP_CLASS = {"GOOG", "FOX", "NWS"}  # 같은 회사의 두 번째 주식 (시총 중복 방지)


def breadth_info():
    ms, total = members()
    def pct(f):
        h = [m for m in ms if m.get(f) and m.get("regularMarketPrice")]
        return round(100 * sum(m["regularMarketPrice"] > m[f] for m in h) / len(h), 1)
    return {"above50": pct("fiftyDayAverage"), "above200": pct("twoHundredDayAverage"), "n": len(ms), "total": total}


def pe_info():
    ms, total = members()
    # 적자 예상 종목도 이익 합계에 그대로 포함 (지수 P/E = 시총 합 / 이익 합)
    h = [m for m in ms if m["symbol"] not in DUP_CLASS and m.get("forwardPE") and m.get("marketCap")]
    return {"value": round(sum(m["marketCap"] for m in h) / sum(m["marketCap"] / m["forwardPE"] for m in h), 2),
            "n": len(h), "total": total}


def heatmap_info(n=70):
    ms, _ = members()
    ms = sorted((m for m in ms if m["symbol"] not in DUP_CLASS and m.get("marketCap")), key=lambda m: -m["marketCap"])[:n]
    out = {}
    for m in ms:
        out.setdefault(m["sector"], []).append(
            {"s": m["symbol"], "n": m["shortName"], "m": m["marketCap"], "c": fv(m["regularMarketChangePercent"])})
    t = max((m.get("regularMarketTime") or 0) for m in ms)
    return {"time": t or None, "sectors": [{"name": k, "stocks": v} for k, v in out.items()]}


def points(s, n):
    return [[i.strftime("%Y-%m-%d"), fv(v)] for i, v in s.tail(n).items()]


def vix_info():
    s = daily_close("^VIX", "6mo")
    return {"value": fv(s.iloc[-1]), "prev": fv(s.iloc[-2]), "date": s.index[-1].strftime("%Y-%m-%d"), "series": points(s, 90)}


def hy_info():
    """교재 4강 기준 + 엑셀 역발상 판독기 구간. 추세 구간은 최근 1년 고점·저점으로 판정."""
    s = cached("fred:hy", 3600, lambda: fred("BAMLH0A0HYM2"))
    y = s[s.index >= s.index[-1] - pd.Timedelta(days=365)]
    v, hi, lo = float(s.iloc[-1]), float(y.max()), float(y.min())
    if v <= 3: score = 5
    elif hi >= 5 and v <= hi - 1: score = 1
    elif v >= 5: score = 2
    elif v >= lo + 1: score = 4
    else: score = 3
    return {"value": fv(v), "date": s.index[-1].strftime("%Y-%m-%d"), "high1y": fv(hi), "low1y": fv(lo),
            "score": score, "series": points(y, 260)}


def fg_info():
    """FearGreedChart 공개 API(키 없음)를 먼저 쓰고, 안 되면 자체 계산. CNN 지수가 아니다."""
    try:
        r = requests.get("https://feargreedchart.com/api/?action=all", timeout=8)
        r.raise_for_status()
        s = r.json()["score"]
        v = float(s["score"])
        if not 0 <= v <= 100:
            raise ValueError("범위 밖 값")
        ko = {"VOLATILITY": "VIX (20일 평균 대비)", "MOMENTUM": "S&P 500 추세 (125일선 대비)", "PUT/CALL": "VIX와 3개월 VIX 비교",
              "SAFE HAVEN": "주식과 국채 20일 수익률 차이", "JUNK BONDS": "하이일드와 우량 회사채 비교"}
        items = [{"name": ko.get(c["name"], str(c["name"])), "score": num(c["val"]), "weight": num(c.get("wt"))} for c in s["components"]]
        return {"value": v, "source": "FearGreedChart", "items": items, "errors": {}}
    except Exception as e:
        return dict(fg_self(), source="self", sourceError=f"{type(e).__name__}: {str(e)[:120]}")


def fg_self():
    """공포·탐욕 자체 계산(0 공포~100 탐욕). CNN 지수가 아니다.
    각 재료가 최근 1년(252거래일) 안에서 몇 번째 위치인지(백분위)를 0~100으로 바꿔 평균한다."""
    def rank(s, invert=False):
        y = s.dropna().tail(252)
        if len(y) < 200:
            raise ValueError("1년치 자료 부족")
        p = 100 * float((y <= y.iloc[-1]).mean())
        return 100 - p if invert else p
    def momentum():
        c = daily_close("^GSPC", "2y")
        return rank(c / c.rolling(125).mean())
    def vix():
        c = daily_close("^VIX", "2y")
        return rank(c / c.rolling(50).mean(), True)
    def haven():
        j = pd.concat([daily_close("SPY", "2y"), daily_close("TLT", "2y")], axis=1, join="inner").pct_change(20)
        return rank(j.iloc[:, 0] - j.iloc[:, 1])
    jobs = (("S&P 500 추세 (125일선 대비)", momentum), ("VIX (50일 평균 대비)", vix), ("주식과 국채 20일 수익률 차이", haven),
            ("하이일드 스프레드", lambda: rank(cached("fred:hy", 3600, lambda: fred("BAMLH0A0HYM2")), True)),
            ("50일선 위 종목 비율", lambda: breadth_info()["above50"]))
    items, errors = [], {}
    with ThreadPoolExecutor(3) as ex:
        for name, f in [(n, ex.submit(fn)) for n, fn in jobs]:
            try:
                items.append({"name": name, "score": round(f.result(), 1)})
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {str(e)[:120]}"
                items.append({"name": name, "score": None})
    got = [i["score"] for i in items if i["score"] is not None]
    if len(got) < 3:
        raise ValueError(str(errors))
    return {"value": round(sum(got) / len(got), 1), "used": len(got), "total": len(items), "items": items, "errors": errors}


def asof(s, days):
    p = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
    return float(p.iloc[-1])


def liquidity_info():
    """유동성 지수 0~7. 못 받은 항목은 ok=null로 남기고 available에서 뺀다."""
    items, errors = [], {}
    def add(name, loader):
        try:
            s = loader()
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {str(e)[:120]}"
            s = None
        for label, d in (("1주", 7), ("1개월", 30)):
            items.append({"name": name, "label": label, "now": fv(s.iloc[-1]) if s is not None else None,
                          "then": fv(asof(s, d)) if s is not None else None,
                          "ok": bool(s.iloc[-1] < asof(s, d)) if s is not None else None})
        return s
    ten = add("10년 금리", lambda: fred("DGS10", 120))
    # 마디선(교재 1강): 최근 1개월 안에 금리가 새 정수 %대로 올라섰으면 0
    items.insert(2, {"name": "10년 금리", "label": "마디선", "now": fv(ten.iloc[-1]) if ten is not None else None,
                     "then": fv(asof(ten, 30)) if ten is not None else None,
                     "ok": bool(np.floor(ten.iloc[-1]) <= np.floor(asof(ten, 30))) if ten is not None else None})
    add("달러(DXY)", lambda: daily_close("DX-Y.NYB", "3mo"))
    add("금융상황(NFCI)", lambda: fred("NFCI", 120))
    got = [i for i in items if i["ok"] is not None]
    if not got:
        raise ValueError(str(errors))
    return {"score": sum(i["ok"] for i in got), "available": len(got), "max": 7, "items": items, "errors": errors}


@app.route("/market")
def market():
    """전체 시장 페이지용. 못 받은 지표는 null + _diag에 사유."""
    out, diag_ = {"ok": True, "updated": pd.Timestamp.now(tz="UTC").isoformat()}, {}
    jobs = (("vix", 300, vix_info), ("hy", 3600, hy_info), ("liquidity", 1800, liquidity_info), ("fg", 900, fg_info),
            ("breadth", 0, breadth_info), ("pe", 0, pe_info), ("heatmap", 0, heatmap_info))
    with ThreadPoolExecutor(5) as ex:  # Render 30초 제한 안에 끝나도록 동시에 받는다
        futs = {k: ex.submit(cached, k, ttl, fn) if ttl else ex.submit(fn) for k, ttl, fn in jobs}
        for key, f in futs.items():
            try:
                out[key] = f.result()
            except Exception as e:
                out[key] = None
                diag_[key] = f"{type(e).__name__}: {str(e)[:160]}"
    out["_diag"] = diag_
    return jsonify(out)


def price_daily(symbol):
    h = yf.Ticker(symbol).history(period="10y", auto_adjust=True)
    if h is None or h.empty:
        raise ValueError("일별 데이터 없음")
    h = h[["Open", "High", "Low", "Close", "Volume"]].dropna()
    h.index = h.index.tz_localize(None)
    return h


def rsi14(c):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


@app.route("/candles")
def candles():
    """일·주·월 캔들 + 이동평균. 주봉·월봉은 일봉을 묶어 계산. 종목 판독기용 수치도 함께."""
    symbol = (request.args.get("ticker") or "").strip().upper()
    tf = (request.args.get("tf") or "d").lower()
    if not re.fullmatch(r"[A-Z0-9.\-^=]{1,12}", symbol) or tf not in ("d", "w", "m"):
        return jsonify({"ok": False, "error": "예: /candles?ticker=AAPL&tf=d|w|m"}), 400
    try:
        h = cached("px:" + symbol, 600, lambda: price_daily(symbol))
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        b = h if tf == "d" else h.resample("W-FRI" if tf == "w" else "ME").agg(agg).dropna()
        mas = {"d": (20, 50, 200), "w": (10, 40), "m": (12,)}[tf]  # 교재: 50일=10주, 200일=40주
        keep = {"d": 130, "w": 104, "m": 96}[tf]
        ma = {str(n): [fv(x) for x in b["Close"].rolling(n).mean().tail(keep)] for n in mas}
        rows = [[i.strftime("%Y-%m-%d"), fv(r.Open), fv(r.High), fv(r.Low), fv(r.Close), int(r.Volume)]
                for i, r in b.tail(keep).iterrows()]
        c = h["Close"]
        last, hi52 = float(c.iloc[-1]), float(h["High"].tail(252).max())
        m50, m200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
        stats = {"price": fv(last), "prev": fv(c.iloc[-2]) if len(c) > 1 else None, "date": h.index[-1].strftime("%Y-%m-%d"),
                 "high52": fv(hi52), "drawdown": fv((last / hi52 - 1) * 100), "rsi": fv(rsi14(c).iloc[-1]),
                 "gap50": fv((last / m50 - 1) * 100), "gap200": fv((last / m200 - 1) * 100)}
        val = {"name": None, "trailingPE": None, "forwardPE": None, "growth": None, "peg": None}
        try:
            q = cached("quotes", 600, us_quotes).get(symbol)
            if q:
                e0, e1, pe = num(q["epsTrailingTwelveMonths"]), num(q["epsForward"]), num(q["trailingPE"])
                g = (e1 / e0 - 1) * 100 if e0 and e1 and e0 > 0 else None
                val = {"name": q["shortName"], "trailingPE": fv(pe), "forwardPE": fv(num(q["forwardPE"])), "growth": fv(g),
                       "peg": fv(pe / g) if pe and g and g > 0 else None}  # PEG = P/E ÷ 향후 1년 예상 EPS 성장률(%)
        except Exception as e:
            val["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        return jsonify({"ok": True, "ticker": symbol, "tf": tf, "candles": rows, "ma": ma, "stats": stats, "valuation": val})
    except Exception as e:
        return jsonify({"ok": False, "ticker": symbol, "error": f"{type(e).__name__}: {str(e)[:200]}"}), 502


@app.route("/diag")
def diag():
    symbol = (request.args.get("ticker") or "AAPL").strip().upper()
    t = yf.Ticker(symbol)
    out = {}

    def probe(label, fn):
        try:
            v = fn()
            if v is None:
                out[label] = "none"
            elif hasattr(v, "empty"):
                out[label] = "EMPTY" if v.empty else f"shape {tuple(v.shape)}"
            elif isinstance(v, dict):
                out[label] = f"dict {len(v)}"
            else:
                out[label] = f"{type(v).__name__}={v}"
        except Exception as e:
            out[label] = f"ERR {type(e).__name__}"

    probe("fast_info.last_price", lambda: t.fast_info.last_price)
    probe("history_metadata", lambda: t.history_metadata)
    probe("info", lambda: t.info)
    probe("income_stmt(annual)", lambda: t.income_stmt)
    probe("quarterly_income_stmt", lambda: t.quarterly_income_stmt)
    probe("quarterly_balance_sheet", lambda: t.quarterly_balance_sheet)
    probe("dividends", lambda: t.dividends)
    return jsonify({"ticker": symbol, "probe": out})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
