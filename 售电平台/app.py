# -*- coding: utf-8 -*-
"""民营售电交易平台 · Web 服务（江西 5.0 口径）。

启动：python app.py  →  http://127.0.0.1:8765
"""
import os, json, io
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import config, data_gen, engine

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "data", "market.csv")
DISC_DIR = os.path.join(BASE, "data", "disclosure")
if not os.path.exists(DATA_CSV):
    data_gen.generate().to_csv(DATA_CSV, index=False, encoding="utf-8-sig")

DF = pd.read_csv(DATA_CSV)
DF["slot"] = DF["slot"].astype(int)
DATES = sorted(DF["date"].unique())

app = FastAPI(title="民营售电交易平台（江西 5.0）")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


def _j(obj):
    """把 DataFrame / dict / numpy 统一成 JSON 可序列化结构。"""
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.to_json(orient="records"))
    if isinstance(obj, dict):
        return {k: (float(v) if isinstance(v, (np.floating, float)) else
                    int(v) if isinstance(v, (np.integer,)) else
                    _j(v) if isinstance(v, (dict, list, pd.DataFrame)) else v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_j(x) for x in obj]
    return obj


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/meta")
def meta():
    return {
        "dates": DATES, "default_date": DATES[-1],
        "rule_version": config.RULE_VERSION,
        "rule_issue_date": config.RULE_ISSUE_DATE,
        "rule_exec_date": config.RULE_EXEC_DATE,
        "spot_status": config.SPOT_STATUS,
        "price_floor": config.PRICE_FLOOR, "price_cap": config.PRICE_CAP,
        "d2_floor": config.D2_PRICE_FLOOR, "d2_cap": config.D2_PRICE_CAP,
        "da_points": config.DA_POINTS, "ml_points": config.ML_POINTS,
        "dev_band": [config.DEV_BAND_LOW, config.DEV_BAND_HIGH],
        "dam_declare_time": config.DAM_DECLARE_TIME,
        "dam_boundary_time": config.DAM_BOUNDARY_TIME,
        "dam_segments": config.DAM_BID_SEGMENTS,
        "d2_ahead_days": config.D2_AHEAD_DAYS,
        "d2_clear_interval_min": config.D2_CLEAR_INTERVAL_MIN,
        "cfd_mode": config.CFD_MODE,
        "settlement_price": config.SETTLEMENT_PRICE,
        "settlement_cycle": config.SETTLEMENT_CYCLE,
        "spot_price_split": config.SPOT_PRICE_SPLIT,
        "info_disclosure": config.INFO_DISCLOSURE,
        "retail_profit": config.RETAIL_PROFIT,
        "account_compliance": config.ACCOUNT_COMPLIANCE,
        "source_levels": config.SOURCE_LEVELS,
        "disclaimer": config.DISCLAIMER,
        "curve_options": list(engine.CURVE_KEYS.keys()),
        "month_keys": list(engine.FLOAT_COEF.keys()),
        "source": "D 级合成演示数据（data_gen.py，非真实行情）",
    }


@app.get("/api/overview")
def overview(date: str = None, risk: float = 0.5, coverage: float = config.DEV_TARGET_DEFAULT,
             curve: str = "代理工商业", month_key: str = "2026-03"):
    date = date or DATES[-1]
    if date not in DATES:
        date = DATES[-1]
    cur = DF[DF["date"] == date].sort_values("slot").reset_index(drop=True)
    fc, fm = engine.forecast(DF, date)
    spot, ss = engine.spot_strategy(fc, cur, risk_aversion=risk)
    bid, bs = engine.dam_bid(fc, risk_aversion=risk)
    d2, d2s = engine.d2_strategy(fc, cur, target_coverage=coverage,
                                 curve=curve, month_key=month_key, risk_aversion=risk)
    attr = engine.attribution(DF, date)
    val = engine.validate_submission(bid, d2, d2s)
    return {
        "date": date,
        "forecast": _j(fc), "forecast_metrics": fm,
        "spot": _j(spot), "spot_summary": _j(ss),
        "dam_bid": _j(bid), "dam_summary": _j(bs),
        "d2": _j(d2), "d2_summary": _j(d2s),
        "validate": _j(val),
        "attribution": attr,
        "raw": {
            "rt_price": cur["rt_price"].tolist(),
            "dam_price": cur["dam_price"].tolist(),
            "load": cur["load_mw"].tolist(),
            "net_load": cur["net_load_mw"].tolist(),
        },
    }


@app.get("/api/stats")
def stats():
    daily, sp, summary = engine.statistics(DF)
    return {"daily": _j(daily), "slot_profile": _j(sp), "summary": _j(summary)}


@app.post("/api/disclosure")
async def disclosure(req: Request):
    """接收每日信息披露 JSON，一键生成 D-2 申报单 + 日前报价单。"""
    try:
        body = await req.json()
    except Exception:
        # 兼容表单/文本
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "信息披露需为 JSON 对象"}, status_code=400)
    # 落盘留痕
    os.makedirs(DISC_DIR, exist_ok=True)
    stamp = body.get("date") or DATES[-1]
    with open(os.path.join(DISC_DIR, f"disclosure-{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    res = engine.disclosure_drive(body, DF,
                                  risk=float(body.get("risk", 0.5)),
                                  coverage=float(body.get("coverage", config.DEV_TARGET_DEFAULT)))
    return {"ok": True, "date": res["date"],
            "dam_bid": _j(res["dam_bid"]), "dam_summary": _j(res["dam_summary"]),
            "d2_order": _j(res["d2_order"]), "d2_summary": _j(res["d2_summary"]),
            "forecast_metrics": res["forecast_metrics"]}


@app.get("/api/export")
def export(date: str = None, risk: float = 0.5, coverage: float = config.DEV_TARGET_DEFAULT,
           curve: str = "代理工商业", month_key: str = "2026-03"):
    """导出当日完整决策表 + 申报单为 Excel（多 sheet）。"""
    date = date or DATES[-1]
    if date not in DATES:
        date = DATES[-1]
    cur = DF[DF["date"] == date].sort_values("slot").reset_index(drop=True)
    fc, fm = engine.forecast(DF, date)
    spot, ss = engine.spot_strategy(fc, cur, risk_aversion=risk)
    bid, bs = engine.dam_bid(fc, risk_aversion=risk)
    d2, d2s = engine.d2_strategy(fc, cur, target_coverage=coverage,
                                 curve=curve, month_key=month_key, risk_aversion=risk)
    rdd, rsp, rs = engine.retail_profit(DF, coverage=coverage, curve=curve, month_key=month_key)
    # 申报单展平（档位展开成每行一档）
    tier_rows = []
    for _, r in d2.iterrows():
        for t in r["tiers"]:
            tier_rows.append({"时段": r["period"], "时间": r["time"], "档位": t["tier"],
                              "申报价格(元/MWh)": t["price"], "申报电量(MWh)": t["qty"],
                              "方向": r["action"]})
    tier_df = pd.DataFrame(tier_rows) if tier_rows else pd.DataFrame(
        columns=["时段", "时间", "档位", "申报价格(元/MWh)", "申报电量(MWh)", "方向"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        fc.to_excel(w, sheet_name="市场预测", index=False)
        spot.to_excel(w, sheet_name="现货持仓策略", index=False)
        bid.to_excel(w, sheet_name="日前报价单96点", index=False)
        bs_df = pd.DataFrame([bs]); bs_df.to_excel(w, sheet_name="日前申报汇总", index=False)
        d2.drop(columns=["tiers"]).to_excel(w, sheet_name="D2策略48时段", index=False)
        tier_df.to_excel(w, sheet_name="D2五档申报单", index=False)
        pd.DataFrame([d2s]).to_excel(w, sheet_name="D2汇总", index=False)
        rdd.to_excel(w, sheet_name="批零收益逐日", index=False)
        rsp.to_excel(w, sheet_name="批零收益48时段", index=False)
        pd.DataFrame([rs]).to_excel(w, sheet_name="批零收益汇总", index=False)
        pd.DataFrame([{"规则底座": config.RULE_VERSION,
                       "合规边界": config.ACCOUNT_COMPLIANCE,
                       "免责声明": config.DISCLAIMER}]).to_excel(w, sheet_name="口径与免责", index=False)
    buf.seek(0)
    from urllib.parse import quote
    fname = f"江西售电5.0申报单-{date}.xlsx"
    return StreamingResponse(
        buf, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition":
                 f'attachment; filename="jx-d2-{date}.xlsx"; filename*=UTF-8\'\'{quote(fname)}'})


@app.get("/api/retail")
def retail(coverage: float = config.DEV_TARGET_DEFAULT, retail_price: float = 450.0,
           plan: str = "fixed", curve: str = "代理工商业", month_key: str = "2026-03",
           markup: float = 0.08, service_fee: float = 30.0, surplus_share: float = 0.2):
    """批零价差与零售套餐收益测算（结算细则第74条）。"""
    dd, sp, summary = engine.retail_profit(
        DF, coverage=coverage, retail_price=retail_price, plan=plan,
        curve=curve, month_key=month_key, markup=markup,
        service_fee=service_fee, surplus_share=surplus_share)
    return {"daily": _j(dd), "slot_profile": _j(sp), "summary": _j(summary)}


@app.post("/api/import")
async def import_csv(file: UploadFile = File(...)):
    """导入真实数据 CSV（需含 date,slot,load_mw,rt_price 等列）。"""
    global DF, DATES
    content = await file.read()
    try:
        raw = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw = content.decode("gbk")
    new = pd.read_csv(io.StringIO(raw))
    required = {"date", "slot", "load_mw", "rt_price"}
    if not required.issubset(new.columns):
        return JSONResponse({"ok": False, "error": f"缺少必需列：{required - set(new.columns)}"}, status_code=400)
    new["slot"] = new["slot"].astype(int)
    for col in ["dam_price", "holdings_mw", "net_load_mw", "wind_mw", "solar_mw"]:
        if col not in new.columns:
            if col == "holdings_mw" and "load_mw" in new.columns:
                new[col] = 1.00 * new["load_mw"]
            elif col == "net_load_mw" and "load_mw" in new.columns:
                new[col] = new["load_mw"]
            else:
                new[col] = 0.0
    DF = new
    DF.to_csv(DATA_CSV, index=False, encoding="utf-8-sig")
    DATES = sorted(DF["date"].unique())
    return {"ok": True, "rows": len(DF), "days": len(DATES), "dates": DATES[:5], "last": DATES[-1]}


@app.post("/api/reset")
def reset_demo():
    global DF, DATES
    DF = data_gen.generate()
    DF.to_csv(DATA_CSV, index=False, encoding="utf-8-sig")
    DATES = sorted(DF["date"].unique())
    return {"ok": True, "days": len(DATES)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)
