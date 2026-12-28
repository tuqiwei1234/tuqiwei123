# -*- coding: utf-8 -*-
"""江西售电公司 D-2 购电决策台 · Web 服务。

启动：python app.py  →  http://127.0.0.1:8765
"""
import os, json, io
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import config, data_gen, engine

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "data", "market.csv")
if not os.path.exists(DATA_CSV):
    data_gen.generate().to_csv(DATA_CSV, index=False, encoding="utf-8-sig")

DF = pd.read_csv(DATA_CSV)
DF["slot"] = DF["slot"].astype(int)
DATES = sorted(DF["date"].unique())

app = FastAPI(title="江西售电 D-2 购电决策台")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/meta")
def meta():
    return {
        "dates": DATES,
        "default_date": DATES[-1],
        "rule_version": config.RULE_VERSION,
        "rule_exec_date": config.RULE_EXEC_DATE,
        "spot_status": config.SPOT_STATUS,
        "price_floor": config.PRICE_FLOOR,
        "price_cap": config.PRICE_CAP,
        "d2_floor": config.D2_PRICE_FLOOR,
        "d2_cap": config.D2_PRICE_CAP,
        "settlement": config.SETTLEMENT,
        "deviation_assess": config.DEVIATION_ASSESS,
        "retail_surplus_share": config.RETAIL_SURPLUS_SHARE,
        "agent_split": config.AGENT_SPLIT,
        "model_note": config.MODEL_NOTE,
        "source_levels": config.SOURCE_LEVELS,
        "disclaimer": config.DISCLAIMER,
        "source": "D 级合成演示数据（data_gen.py，非真实行情）",
    }


@app.get("/api/overview")
def overview(date: str = None, risk: float = 0.5, coverage: float = 0.85):
    date = date or DATES[-1]
    if date not in DATES:
        date = DATES[-1]
    cur = DF[DF["date"] == date].sort_values("slot").reset_index(drop=True)
    fc, fm = engine.forecast(DF, date)
    spot, ss = engine.spot_strategy(fc, cur, risk_aversion=risk)
    d2, d2s = engine.d2_strategy(fc, cur, target_coverage=coverage)
    attr = engine.attribution(DF, date)
    return {
        "date": date,
        "forecast": json.loads(fc.to_json(orient="records")),
        "forecast_metrics": fm,
        "spot": json.loads(spot.to_json(orient="records")),
        "spot_summary": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in ss.items()},
        "d2": json.loads(d2.to_json(orient="records")),
        "d2_summary": d2s,
        "attribution": attr,
        "raw": {
            "rt_price": cur["rt_price"].tolist(),
            "dam_price": cur["dam_price"].tolist(),
            "load": cur["load_mw"].tolist(),
            "net_load": cur["net_load_mw"].tolist(),
        },
    }


@app.get("/api/export")
def export(date: str = None, risk: float = 0.5, coverage: float = 0.85):
    """导出当日完整决策表为 Excel（多 sheet）。"""
    date = date or DATES[-1]
    if date not in DATES:
        date = DATES[-1]
    cur = DF[DF["date"] == date].sort_values("slot").reset_index(drop=True)
    fc, fm = engine.forecast(DF, date)
    spot, ss = engine.spot_strategy(fc, cur, risk_aversion=risk)
    d2, d2s = engine.d2_strategy(fc, cur, target_coverage=coverage)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        fc.to_excel(w, sheet_name="市场预测", index=False)
        spot.to_excel(w, sheet_name="现货策略", index=False)
        d2.to_excel(w, sheet_name="D-2策略", index=False)
        pd.DataFrame([ss]).to_excel(w, sheet_name="现货汇总", index=False)
        pd.DataFrame([d2s]).to_excel(w, sheet_name="D-2汇总", index=False)
        pd.DataFrame([{"来源级别说明": config.DISCLAIMER, "规则底座": config.RULE_VERSION}]).to_excel(
            w, sheet_name="口径与免责", index=False)
    buf.seek(0)
    from urllib.parse import quote
    fname = f"江西售电D2决策-{date}.xlsx"
    return StreamingResponse(
        buf, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition":
                 f"attachment; filename=\"jx-d2-{date}.xlsx\"; filename*=UTF-8''{quote(fname)}"})


@app.post("/api/import")
async def import_csv(file: UploadFile = File(...)):
    """导入真实数据 CSV（需含 date,slot,load_mw,net_load_mw,rt_price 等列）。"""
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
                new[col] = 0.78 * new["load_mw"]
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
