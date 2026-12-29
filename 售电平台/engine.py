# -*- coding: utf-8 -*-
"""售电公司购电侧决策引擎（江西 5.0 口径）。

依据《江西省电力市场规则（5.0 版）》+ 第七次市管会议题2/3：
  - 现货：D-1 组织，96 点（15 分钟），售电公司「报量报价」，每点最多 5 段阶梯递减需求曲线
  - 中长期 D-2：月内连续开市，标的 D~D+9 日 48 时段，每 15 分钟集中出清，1~5 档报价
  - 中长期-现货衔接：差价合约，仅作结算依据；分时价格 = 年度均价 × 48 时段浮动系数
  - 偏差硬约束：中长期+机制电量占时段省内用电量需落在 [80%,120%]，否则触发用户侧偏差回收
  - 结算：现货全电量按现货价，中长期按合同价与参考点价差；最小单位半小时

模块：
  1. 市场预测分析（96 点负荷/电价 + P10/P50/P90 + 负价/尖峰 + 精度评估）
  2. 现货持仓曲线分解与购电策略
  3. 日前现货报价单生成（96 点 × 5 段阶梯递减，符合第53条）
  4. D-2 交易策略与申报单（48 时段 × 5 档，符合第29/53条 + 80%~120%偏差带）
  5. 数据统计与分析（多日趋势、峰谷价差、负价/尖峰、偏差带达标率、预测精度）
  6. 复盘归因
  7. 信息披露驱动（一键生成 D-2 申报单 + 日前报价单）

方法借鉴：price_forecast / epftoolbox / PriceFM / energy-skills / nexa-bidkit。
模型为可解释统计/分位数模型 + numpy，零重型依赖，便于替换为真实数据上的 LightGBM/Transformer。
"""
import json, os
import numpy as np
import pandas as pd
from config import (DA_POINTS, ML_POINTS, PRICE_FLOOR, PRICE_CAP,
                    D2_PRICE_FLOOR, D2_PRICE_CAP, DEV_BAND_LOW, DEV_BAND_HIGH,
                    DEV_TARGET_DEFAULT, DAM_BID_SEGMENTS, DAM_SEG_MIN_MW,
                    ML_BID_TIERS, ML_TIER_MIN_MWH, BASE_PRICE)

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "data", "typical_curves.json"), encoding="utf-8") as f:
    TYPICAL_CURVES = json.load(f)
with open(os.path.join(BASE, "data", "float_coef.json"), encoding="utf-8") as f:
    FLOAT_COEF = json.load(f)

CURVE_KEYS = {
    "代理工商业": "agent_industrial_commercial",
    "市场化用户": "market_user",
    "居民农业": "resident_agri",
}
SLOT_LABELS = [f"{(i * 30) // 60:02d}:{(i * 30) % 60:02d}" for i in range(ML_POINTS)]  # 0:00,0:30,...


def typical_curve(curve="代理工商业", month=1, holiday=None):
    """返回 48 时段典型曲线占比（归一化后的权重，总和=1）。"""
    seq = TYPICAL_CURVES[CURVE_KEYS.get(curve, curve)]
    col = {"五一": 12, "国庆": 13, "春节": 14}.get(holiday, month - 1)
    vals = np.array([row[col] for row in seq.values()], dtype=float)
    if vals.sum() <= 0:
        vals = np.ones(ML_POINTS)
    return vals / vals.sum()


def float_coef(month_key="2026-03"):
    """返回某月 48 时段中长期价格浮动系数（议题2官方附表）。"""
    if month_key not in FLOAT_COEF:
        month_key = list(FLOAT_COEF.keys())[-1]
    return np.array(FLOAT_COEF[month_key], dtype=float)


def _quantile(x, q):
    return float(np.quantile(x, q)) if len(x) else 0.0


def slot_time(i):
    return f"{(i * 15) // 60:02d}:{(i * 15) % 60:02d}"


# ---------------------------------------------------------------------------
# 1. 市场预测分析
# ---------------------------------------------------------------------------
def forecast(df, target_date, hist_days=14):
    """对 target_date 做 96 点负荷与电价预测，输出概率区间与特征信号。"""
    dates = sorted(df["date"].unique())
    if target_date not in dates:
        target_date = dates[-1]
    idx = dates.index(target_date)
    hist = df[df["date"].isin(dates[max(0, idx - hist_days):idx])]
    cur = df[df["date"] == target_date].sort_values("slot").reset_index(drop=True)

    def slot_stats(col):
        pivot = hist.pivot_table(index="slot", columns="date", values=col)
        med = pivot.median(axis=1).reindex(range(DA_POINTS)).to_numpy()
        p10 = pivot.quantile(0.10, axis=1).reindex(range(DA_POINTS)).to_numpy()
        p90 = pivot.quantile(0.90, axis=1).reindex(range(DA_POINTS)).to_numpy()
        return med, p10, p90

    load_p50, load_p10, load_p90 = slot_stats("load_mw")
    net_p50, _, _ = slot_stats("net_load_mw")
    dam_p50, dam_p10, dam_p90 = slot_stats("dam_price")
    rt_p50, rt_p10, rt_p90 = slot_stats("rt_price")

    if len(hist) > 3:
        h = hist.groupby("slot").agg(net=("net_load_mw", "mean"), rt=("rt_price", "mean"))
        x = h["net"].to_numpy(); y = h["rt"].to_numpy()
        slope = float(np.clip(np.cov(x, y)[0, 1] / np.var(x), 0, 3.0)) if np.std(x) > 1e-6 else 0.8
        cur_net = cur["net_load_mw"].to_numpy()
        net_ref = np.array([np.mean(hist[hist["slot"] == s]["net_load_mw"]) for s in range(DA_POINTS)])
        adj = np.clip(slope * (cur_net - net_ref), -220, 220)
    else:
        adj = np.zeros(DA_POINTS)
    rt_fc = np.clip(rt_p50 + adj, PRICE_FLOOR, PRICE_CAP)
    rt_fc_lo = np.clip(rt_p10 + adj, PRICE_FLOOR, PRICE_CAP)
    rt_fc_hi = np.clip(rt_p90 + adj, PRICE_FLOOR, PRICE_CAP)

    metrics = {}
    if idx >= 1:
        prev = dates[idx - 1]
        p = df[df["date"] == prev].sort_values("slot")
        h2 = df[df["date"].isin(dates[max(0, idx - hist_days):idx - 1])]
        if len(h2):
            pv = h2.pivot_table(index="slot", columns="date", values="rt_price").median(axis=1).reindex(range(DA_POINTS)).to_numpy()
            act = p["rt_price"].to_numpy()
            metrics = {"mae": round(float(np.mean(np.abs(pv - act))), 1),
                       "rmse": round(float(np.sqrt(np.mean((pv - act) ** 2))), 1),
                       "mape": round(float(np.mean(np.abs((pv - act) / np.maximum(np.abs(act), 50))) * 100), 1),
                       "eval_date": prev}

    rows = []
    for i in range(DA_POINTS):
        rows.append({
            "slot": i, "time": cur.loc[i, "time"] if "time" in cur.columns else slot_time(i),
            "load_fc": round(float(load_p50[i]), 1),
            "load_lo": round(float(load_p10[i]), 1),
            "load_hi": round(float(load_p90[i]), 1),
            "net_load": round(float(cur.loc[i, "net_load_mw"]), 1),
            "dam_fc": round(float(dam_p50[i]), 1),
            "rt_fc": round(float(rt_fc[i]), 1),
            "rt_lo": round(float(rt_fc_lo[i]), 1),
            "rt_hi": round(float(rt_fc_hi[i]), 1),
            "neg_price_signal": bool(rt_fc_hi[i] < 0),
            "spike_signal": bool(rt_fc[i] > 900),
        })
    return pd.DataFrame(rows), metrics


# ---------------------------------------------------------------------------
# 2. 现货持仓曲线分解与购电策略（中长期差价合约口径）
# ---------------------------------------------------------------------------
def spot_strategy(fc_df, cur_df, risk_aversion=0.5, hold_ratio=1.0):
    """已签中长期总持仓电量固定，按预测现货价把持仓更多分到高价时段，使敞口落在低价窗口。"""
    load = fc_df["load_fc"].to_numpy()
    rt = fc_df["rt_fc"].to_numpy()
    hold0 = np.clip(cur_df.sort_values("slot")["holdings_mw"].to_numpy() * hold_ratio, 0, None)
    hold_price = float(np.mean(cur_df["rt_price"].to_numpy())) if "rt_price" in cur_df.columns else float(np.mean(rt))
    E_hold = float(np.sum(hold0))
    strength = 1.2 * (1 - 0.6 * risk_aversion)
    w = np.exp(strength * (rt - np.mean(rt)) / max(np.std(rt), 1e-6)) * np.minimum(hold0, load)
    hold_opt = E_hold * w / max(w.sum(), 1e-6)
    hold_opt = np.minimum(hold_opt, load)
    if hold_opt.sum() > 0:
        hold_opt = hold_opt * min(E_hold / hold_opt.sum(), 1.0)
    exposure = load - hold_opt
    rows = []
    for i in range(DA_POINTS):
        p = rt[i]
        if p < 0:
            action, buy = "负价超买", exposure[i] + (0.10 * load[i] * (1 - 0.5 * risk_aversion))
        elif p <= hold_price * 0.6:
            action, buy = "现货多买", exposure[i]
        elif p <= hold_price * 1.3:
            action, buy = "现货补购", exposure[i]
        else:
            action, buy = "持仓覆盖", max(0.0, exposure[i]) * 0.7
        rows.append({
            "slot": i, "time": fc_df.loc[i, "time"],
            "load_fc": round(float(load[i]), 1),
            "holdings": round(float(hold_opt[i]), 1),
            "exposure": round(float(exposure[i]), 1),
            "rt_fc": round(float(p), 1),
            "threshold": round(hold_price, 1),
            "action": action,
            "spot_buy": round(float(buy), 2),
        })
    s = pd.DataFrame(rows)
    act_rt = cur_df.sort_values("slot")["rt_price"].to_numpy() if "rt_price" in cur_df.columns else rt
    cost_strategy = float(np.sum(hold_opt) * hold_price + np.sum(s["spot_buy"] * act_rt))
    cost_base = float(np.sum(hold0) * hold_price + np.sum((load - hold0) * act_rt))
    cost_all_spot = float(np.sum(load * act_rt))
    cost_all_hold = float(np.sum(load) * hold_price)
    tot = max(load.sum(), 1e-6)
    summary = {
        "hold_price": round(hold_price, 1), "E_hold": round(E_hold, 0),
        "cost_strategy": round(cost_strategy, 0), "cost_base": round(cost_base, 0),
        "cost_all_spot": round(cost_all_spot, 0), "cost_all_hold": round(cost_all_hold, 0),
        "save_vs_base": round(cost_base - cost_strategy, 0),
        "save_vs_all_spot": round(cost_all_spot - cost_strategy, 0),
        "avg_price_strategy": round(cost_strategy / tot, 1),
        "avg_price_base": round(cost_base / tot, 1),
        "avg_price_all_spot": round(cost_all_spot / tot, 1),
    }
    return s, summary


# ---------------------------------------------------------------------------
# 3. 日前现货报价单（96 点 × 最多 5 段阶梯递减需求曲线，现货细则第53条）
# ---------------------------------------------------------------------------
def dam_bid(fc_df, risk_aversion=0.5, max_load_mw=None):
    """生成符合第53条的日前 96 点分段电力-电价申报曲线。

    规则约束（A 级）：
      - 全天 96 条分段电力-电价曲线，每 15 分钟最多 5 个负荷段
      - 第一段起始负荷 0，最后一段对应用户申报最大用电需求（≤报装容量）
      - 每段最小负荷区间 1MW，报价随负荷增加单调非递增
      - 每段报价在 [−100, 1200] 元/MWh 内
    构造思路（购电侧需求曲线）：保底负荷段报高价确保出清，超出持仓covered的
    可调节负荷段报价逐段下移，只有市场价足够低才多买，实现低价多购、高价少购。
    """
    load = fc_df["load_fc"].to_numpy()
    rt = fc_df["rt_fc"].to_numpy()
    cap = max_load_mw if max_load_mw else float(np.max(load) * 1.15)

    rows = []
    for i in range(DA_POINTS):
        L = min(float(load[i]), cap)
        p = float(rt[i])
        # 阶梯宽度：把 [0, L] 分成 5 段，第一段占比略高（保底），逐段递减报价
        # 报价基准围绕预测价 p 上下展开：首段愿付 = p + span，末段 = p - span
        span = min(180.0 * (1.0 - 0.35 * risk_aversion), 220.0)
        prices = np.linspace(p + span, p - span, DAM_BID_SEGMENTS)
        prices = np.clip(prices, PRICE_FLOOR, PRICE_CAP)
        # 保证单调非递增
        prices = np.minimum.accumulate(prices)
        # 负荷边界：按权重切分，确保每段≥1MW（不足则合并到前段）
        raw = np.array([0.28, 0.26, 0.22, 0.14, 0.10])
        bounds = np.cumsum(raw * L)
        bounds[-1] = L
        qty = np.diff(np.concatenate([[0.0], bounds]))
        # 若某段 <1MW，归零并把电量并入相邻段（保持总量=L）
        qty = np.where(qty >= DAM_SEG_MIN_MW, qty, 0.0)
        s = qty.sum()
        if s > 0:
            qty = qty * (L / s)
        else:
            qty[0] = L
        for k in range(DAM_BID_SEGMENTS):
            if qty[k] <= 0:
                continue
            rows.append({
                "slot": i, "time": fc_df.loc[i, "time"], "seg": k + 1,
                "load_lo": round(float(bounds[k - 1] if k > 0 else 0.0), 2) if False else round(float(np.sum(qty[:k])), 2),
                "load_hi": round(float(np.sum(qty[:k + 1])), 2),
                "qty_mw": round(float(qty[k]), 2),
                "bid_price": round(float(prices[k]), 1),
            })
    bid = pd.DataFrame(rows)
    summary = {
        "points": DA_POINTS, "max_segments": DAM_BID_SEGMENTS,
        "price_floor": PRICE_FLOOR, "price_cap": PRICE_CAP,
        "declare_time": "D-1 11:00 前", "default_qty_if_late": 0.0,
        "total_mw": round(float(load.sum()), 1),
        "avg_bid_price": round(float(np.average(bid["bid_price"], weights=bid["qty_mw"])), 1),
        "monotone_ok": bool(all(
            all(bid[(bid["slot"] == i)].sort_values("seg")["bid_price"].diff().dropna() <= 1e-6)
            for i in range(DA_POINTS))),
    }
    return bid, summary


# ---------------------------------------------------------------------------
# 4. D-2 交易策略与申报单（48 时段 × 5 档，80%~120% 偏差带，第29/53/92条）
# ---------------------------------------------------------------------------
def d2_strategy(fc_df, cur_df, target_coverage=DEV_TARGET_DEFAULT,
                curve="代理工商业", month_key="2026-03", risk_aversion=0.5):
    """D-2 月内集中竞价 48 时段补仓/减仓 + 1~5 档申报单。

    5.0 口径（A/B 级）：
      - 标的为 D~D+9 日 48 时段；每时段挂 1~5 档，档位价格不得相同，档位电量≥0.001MWh
      - 偏差硬约束：中长期+机制电量占时段用电量需落在 [80%,120%]，否则触发用户侧偏差回收
      - 目标覆盖率默认 1.00（安全带中央），可设 [0.80,1.20]
      - 48 时段分解权重取议题3典型曲线，价格浮动系数取议题2官方附表
    """
    target_coverage = float(np.clip(target_coverage, DEV_BAND_LOW, DEV_BAND_HIGH))
    load = fc_df["load_fc"].to_numpy()
    rt = fc_df["rt_fc"].to_numpy()
    hold = cur_df.sort_values("slot")["holdings_mw"].to_numpy()
    w_curve = typical_curve(curve, 1)           # 48 时段典型曲线权重
    coef = float_coef(month_key)                # 48 时段浮动系数
    contract_avg = BASE_PRICE                   # 年度中长期合同均价（议题2算例 414.3）

    rows = []
    for b in range(ML_POINTS):
        sl = slice(b * 2, b * 2 + 2)
        L = float(np.mean(load[sl]))
        p = float(np.mean(rt[sl]))
        H = float(np.mean(hold[sl]))
        target = target_coverage * L
        gap = target - H
        # 价格：分时中长期参考价 = 年度均价 × 浮动系数；买价不高于现货预测价折扣
        mid_price = float(np.clip(min(contract_avg * coef[b], p * 0.95), D2_PRICE_FLOOR, D2_PRICE_CAP))
        if gap > 0.03 * L:
            action, qty = "D-2补仓", round(gap, 2)
        elif gap < -0.03 * L:
            action, qty = "D-2减仓", round(gap, 2)
        else:
            action, qty = "维持", 0.0
        # 1~5 档报价（价差≥1元/MWh，满足档位价不同；电量≥0.001MWh）
        tiers = []
        if abs(qty) >= ML_TIER_MIN_MWH and action != "维持":
            step = max(2.0, 6.0 * (1 - 0.4 * risk_aversion))
            for k in range(ML_BID_TIERS):
                tp = float(np.clip(mid_price + (2 - k) * step, D2_PRICE_FLOOR, D2_PRICE_CAP))
                tq = round(abs(qty) * [0.15, 0.20, 0.25, 0.22, 0.18][k], 3)
                if tq >= ML_TIER_MIN_MWH:
                    tiers.append({"tier": k + 1, "price": round(tp, 1), "qty": tq})
        rows.append({
            "period": b + 1, "time": SLOT_LABELS[b],
            "load_fc": round(L, 1), "holdings": round(H, 1),
            "target": round(target, 1), "gap": round(gap, 1),
            "curve_w": round(float(w_curve[b]) * 100, 2),
            "float_coef": round(float(coef[b]), 4),
            "mid_price": round(mid_price, 1),
            "rt_fc": round(p, 1),
            "action": action, "qty_mw": qty, "tiers": tiers,
        })
    d2 = pd.DataFrame(rows)
    cov_after = float((d2["holdings"] + d2["qty_mw"]).sum() / max(d2["load_fc"].sum(), 1e-6))
    summary = {
        "target_coverage": target_coverage,
        "dev_band": [DEV_BAND_LOW, DEV_BAND_HIGH],
        "d2_floor": D2_PRICE_FLOOR, "d2_cap": D2_PRICE_CAP,
        "curve": curve, "month_key": month_key,
        "buy_periods": int((d2["action"] == "D-2补仓").sum()),
        "sell_periods": int((d2["action"] == "D-2减仓").sum()),
        "net_buy_mw": round(float(d2["qty_mw"].sum()), 1),
        "cost_est": round(float((d2["qty_mw"].abs() * d2["mid_price"]).sum()), 0),
        "coverage_after": round(cov_after, 3),
        "in_dev_band": bool(DEV_BAND_LOW <= cov_after <= DEV_BAND_HIGH),
        "clear_interval_min": 15, "ahead_days": 9, "max_tiers": ML_BID_TIERS,
    }
    return d2, summary


# ---------------------------------------------------------------------------
# 5. 数据统计与分析
# ---------------------------------------------------------------------------
def statistics(df):
    """全样本数据统计与分时特征分析（5.0 视角）。"""
    dates = sorted(df["date"].unique())
    daily = df.groupby("date").agg(
        load_sum=("load_mw", "sum"),
        rt_avg=("rt_price", "mean"),
        rt_min=("rt_price", "min"),
        rt_max=("rt_price", "max"),
        dam_avg=("dam_price", "mean"),
        net_avg=("net_load_mw", "mean"),
        hold_sum=("holdings_mw", "sum"),
    ).reset_index()
    daily["coverage"] = daily["hold_sum"] / daily["load_sum"].replace(0, np.nan)
    daily["peak_valley"] = daily["rt_max"] - daily["rt_min"]
    daily["neg_points"] = df.assign(n=df["rt_price"] < 0).groupby("date")["n"].sum().reindex(dates).to_numpy()
    daily["spike_points"] = df.assign(n=df["rt_price"] > 900).groupby("date")["n"].sum().reindex(dates).to_numpy()
    daily["in_band"] = daily["coverage"].between(DEV_BAND_LOW, DEV_BAND_HIGH)

    # 分时（48 半小时时段）均价：15分钟点两两平均
    slot_profile = []
    for b in range(ML_POINTS):
        sub = df[df["slot"].isin([b * 2, b * 2 + 1])]
        slot_profile.append({
            "period": b + 1, "time": SLOT_LABELS[b],
            "rt_avg": round(float(sub["rt_price"].mean()), 1),
            "dam_avg": round(float(sub["dam_price"].mean()), 1),
            "load_avg": round(float(sub["load_mw"].mean()), 1),
            "net_avg": round(float(sub["net_load_mw"].mean()), 1),
        })
    sp = pd.DataFrame(slot_profile)
    peak = sp.loc[sp["rt_avg"].idxmax()]
    valley = sp.loc[sp["rt_avg"].idxmin()]
    summary = {
        "days": len(dates), "points": len(df),
        "rt_avg": round(float(df["rt_price"].mean()), 1),
        "rt_min": round(float(df["rt_price"].min()), 1),
        "rt_max": round(float(df["rt_price"].max()), 1),
        "dam_avg": round(float(df["dam_price"].mean()), 1),
        "neg_ratio": round(float((df["rt_price"] < 0).mean() * 100), 2),
        "spike_ratio": round(float((df["rt_price"] > 900).mean() * 100), 2),
        "avg_peak_valley": round(float(daily["peak_valley"].mean()), 1),
        "peak_period": f"{peak['time']}({peak['rt_avg']})",
        "valley_period": f"{valley['time']}({valley['rt_avg']})",
        "avg_coverage": round(float(daily["coverage"].mean()), 3),
        "band_pass_rate": round(float(daily["in_band"].mean() * 100), 1),
        "price_floor": PRICE_FLOOR, "price_cap": PRICE_CAP,
    }
    return daily, sp, summary


# ---------------------------------------------------------------------------
# 6. 复盘归因
# ---------------------------------------------------------------------------
def attribution(df, target_date):
    dates = sorted(df["date"].unique())
    idx = dates.index(target_date) if target_date in dates else len(dates) - 1
    cur = df[df["date"] == dates[idx]].sort_values("slot").reset_index(drop=True)
    fc, metrics = forecast(df, dates[idx])
    load_fc = fc["load_fc"].to_numpy(); rt_fc = fc["rt_fc"].to_numpy()
    load_act = cur["load_mw"].to_numpy(); rt_act = cur["rt_price"].to_numpy()
    hold = cur["holdings_mw"].to_numpy()
    load_err = load_fc - load_act; price_err = rt_fc - rt_act
    dev_cost = float(np.sum(load_err * rt_act) / 1000)
    exposure = np.maximum(load_fc - hold, 0)
    price_cost = float(np.sum(price_err * exposure) / 1000)
    _, ssum = spot_strategy(fc, cur)
    coverage = float(hold.sum() / max(load_act.sum(), 1e-6))
    # 用户侧偏差回收提示：覆盖率低于80%需补足
    dev_recover_flag = coverage < DEV_BAND_LOW
    return {
        "date": dates[idx],
        "load_mae_mw": round(float(np.mean(np.abs(load_err))), 1),
        "load_mape": round(float(np.mean(np.abs(load_err) / np.maximum(load_act, 1)) * 100), 2),
        "price_mae": round(float(np.mean(np.abs(price_err))), 1),
        "price_mape": round(float(np.mean(np.abs(price_err) / np.maximum(np.abs(rt_act), 50)) * 100), 2),
        "dev_cost_k": round(dev_cost, 1), "price_cost_k": round(price_cost, 1),
        "coverage": round(coverage, 3), "dev_recover_flag": dev_recover_flag,
        "save_vs_base": ssum["save_vs_base"], "save_vs_all_spot": ssum["save_vs_all_spot"],
        "avg_price_strategy": ssum["avg_price_strategy"],
        "avg_price_base": ssum["avg_price_base"],
        "avg_price_all_spot": ssum["avg_price_all_spot"],
        "fc_metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 7. 信息披露驱动：一键生成 D-2 申报单 + 日前报价单
# ---------------------------------------------------------------------------
def disclosure_drive(disclosure, df, risk=0.5, coverage=DEV_TARGET_DEFAULT):
    """依据每日信息披露生成申报单。

    disclosure 可含：date, load_fc_96(96点负荷预测), net_load_96, renew_96,
    price_fc_96(可选自有电价预测), limit_floor, limit_cap, curve, month_key
    未提供电价预测时用模型的 forecast() 补齐；负荷预测优先用披露值。
    """
    dates = sorted(df["date"].unique())
    date = disclosure.get("date") or dates[-1]
    if date not in dates:
        date = dates[-1]
    cur = df[df["date"] == date].sort_values("slot").reset_index(drop=True)
    fc, fm = forecast(df, date)
    # 用信息披露的 96 点负荷预测覆盖（如提供）
    if disclosure.get("load_fc_96"):
        arr = np.asarray(disclosure["load_fc_96"], dtype=float)
        if len(arr) == DA_POINTS:
            fc["load_fc"] = np.round(arr, 1)
    if disclosure.get("price_fc_96"):
        arr = np.asarray(disclosure["price_fc_96"], dtype=float)
        if len(arr) == DA_POINTS:
            fc["rt_fc"] = np.round(np.clip(arr, PRICE_FLOOR, PRICE_CAP), 1)
    bid, bs = dam_bid(fc, risk_aversion=risk, max_load_mw=disclosure.get("max_load_mw"))
    d2, d2s = d2_strategy(fc, cur, target_coverage=coverage,
                          curve=disclosure.get("curve", "代理工商业"),
                          month_key=disclosure.get("month_key", "2026-03"),
                          risk_aversion=risk)
    return {"date": date, "dam_bid": bid, "dam_summary": bs,
            "d2_order": d2, "d2_summary": d2s, "forecast_metrics": fm}


# ---------------------------------------------------------------------------
# 8. 申报合规校验闸门（5.0 规则逐条红绿灯）
# ---------------------------------------------------------------------------
def validate_submission(bid_df, d2_df, d2s, max_load_mw=None):
    """对日前 96 点报价单与 D-2 五档申报单做 5.0 规则逐条校验。

    依据：现货细则第46/53/55条、中长期细则第29/53/59条、结算细则第92/93条。
    返回逐条检查结果（pass/fail/warn）与总体是否可填报。
    """
    checks = []

    def add(cat, name, ok, detail, level="hard"):
        checks.append({"cat": cat, "name": name,
                       "status": "通过" if ok else ("不通过" if level == "hard" else "提示"),
                       "ok": bool(ok), "detail": detail, "level": level})

    # ---- 日前报价单 ----
    pts = sorted(bid_df["slot"].unique())
    add("日前报价", "96 点全覆盖", len(pts) == DA_POINTS, f"实际 {len(pts)} 点（须 96 点，第33条）")
    segs_ok = True; seg_max = 0
    for i in pts:
        n = int((bid_df["slot"] == i).sum()); seg_max = max(seg_max, n)
        if n > DAM_BID_SEGMENTS: segs_ok = False
    add("日前报价", "每点≤5 个负荷段", segs_ok, f"最多 {seg_max} 段（第53条）")
    price_ok = bool(((bid_df["bid_price"] >= PRICE_FLOOR - 1e-6) &
                     (bid_df["bid_price"] <= PRICE_CAP + 1e-6)).all())
    add("日前报价", "报价在限价内", price_ok, f"[{PRICE_FLOOR:.0f}, {PRICE_CAP:.0f}] 元/MWh（第46条）")
    qty_ok = bool((bid_df["qty_mw"] >= DAM_SEG_MIN_MW - 1e-6).all())
    add("日前报价", "每段≥1MW", qty_ok, f"最小负荷区间 {DAM_SEG_MIN_MW}MW（第53条）")
    mono_ok = True
    for i in pts:
        p = bid_df[bid_df["slot"] == i].sort_values("seg")["bid_price"].to_numpy()
        if len(p) > 1 and np.any(np.diff(p) > 1e-6): mono_ok = False
    add("日前报价", "随负荷增加单调非递增", mono_ok, "用电侧需求曲线，价格随量递减（第53条）")
    if max_load_mw:
        hi_ok = bool((bid_df["load_hi"] <= max_load_mw + 1e-6).all())
        add("日前报价", "不超报装容量上限", hi_ok, f"上限 {max_load_mw} MW（第53条）")

    # ---- D-2 申报单 ----
    add("D-2申报", "48 时段全覆盖", len(d2_df) == ML_POINTS, f"实际 {len(d2_df)} 时段（须 48 时段，第53条）")
    tier_bad = []
    for _, r in d2_df.iterrows():
        ts = r["tiers"]
        if not ts: continue
        if not (1 <= len(ts) <= ML_BID_TIERS): tier_bad.append((r["period"], "档数"))
        ps = [t["price"] for t in ts]
        if len(set(ps)) < len(ps): tier_bad.append((r["period"], "档位价相同"))
        if any(t["qty"] < ML_TIER_MIN_MWH for t in ts): tier_bad.append((r["period"], "电量<0.001MWh"))
        if any(t["price"] < D2_PRICE_FLOOR - 1e-6 or t["price"] > D2_PRICE_CAP + 1e-6 for t in ts):
            tier_bad.append((r["period"], "价格越限"))
    add("D-2申报", "1~5 档/档位价不同/电量≥0.001MWh/限价内",
        len(tier_bad) == 0,
        "全部合规" if not tier_bad else f"{len(tier_bad)} 处异常，例：{tier_bad[:3]}（第29/46条）")
    add("D-2申报", "覆盖率在偏差安全带[80%,120%]",
        d2s["in_dev_band"], f"执行后覆盖率 {d2s['coverage_after']:.3f}（结算细则第92/93条）")
    add("D-2申报", "D-2 连续开市口径", True,
        "标的 D~D+9 日 48 时段，每日开市起每 15 分钟集中出清（第53条）", level="soft")
    add("合规", "人工复核后填报", True,
        "本平台不提供自动登录代填；须授权交易员复核后在官方平台填报（零售细则第69~72条）", level="soft")

    hard_fail = [c for c in checks if c["level"] == "hard" and not c["ok"]]
    return {"checks": checks, "can_submit": len(hard_fail) == 0,
            "hard_fail_count": len(hard_fail),
            "pass_count": sum(1 for c in checks if c["ok"]),
            "total": len(checks)}


# ---------------------------------------------------------------------------
# 9. 批零价差与零售套餐收益测算（结算细则第74条，A）
# ---------------------------------------------------------------------------
def retail_profit(df, coverage=DEV_TARGET_DEFAULT, retail_price=450.0,
                  plan="fixed", curve="代理工商业", month_key="2026-03",
                  markup=0.08, service_fee=30.0, surplus_share=0.2):
    """售电收益 = 零售市场收入 − 批发市场支出（结算细则第74条）。

    批发侧（5.0 差价合约口径）：
      - 现货全电量按现货价结算（售电公司日前按日前出清价、实时按统一结算点电价，
        结算细则第10条），最小结算单位半小时（第11条）→ 以 48 时段半小时均价近似
      - 中长期为差价合约：合同电量按分时合同价（年度均价×48时段浮动系数，议题2），
        敞口部分按现货价 → 批发支出 = Σ Q_ml·P_ml + Σ (Q−Q_ml)·P_spot
    零售侧（结算细则第74条 / AGENT_SPLIT）：
      - 固定价套餐 fixed：全天统一零售价 retail_price
      - 峰谷分时 tou：按 48 时段典型负荷权重分峰平谷（峰1.35/平1.0/谷0.70）
      - 指数联动 index：P_spot×(1+markup) + service_fee（挂钩现货、锁定批零价差）
    收益分享：批零价差超阈值的部分按 surplus_share 与用户分享（第74条/零售细则）。
    """
    coverage = float(np.clip(coverage, DEV_BAND_LOW, DEV_BAND_HIGH))
    coef = float_coef(month_key)
    w_curve = typical_curve(curve, 1)
    dates = sorted(df["date"].unique())
    contract_avg = BASE_PRICE
    # 峰平谷分段（按典型曲线权重排序：前 1/3 谷、中段平、后 1/3 峰）
    order = np.argsort(w_curve)
    tou_mult = np.ones(ML_POINTS)
    tou_mult[order[:16]] = 0.70       # 谷
    tou_mult[order[32:]] = 1.35       # 峰

    daily = []
    for d in dates:
        sub = df[df["date"] == d].sort_values("slot")
        q = (sub.groupby(sub["slot"] // 2)["load_mw"].mean().to_numpy() * 0.5)  # MWh/半小时
        p_spot = sub.groupby(sub["slot"] // 2)["rt_price"].mean().to_numpy()
        p_dam = sub.groupby(sub["slot"] // 2)["dam_price"].mean().to_numpy()
        p_ml = contract_avg * coef[:len(q)]
        q_ml = q * coverage
        # 批发支出（差价合约）
        ws_ml = float(np.sum(q_ml * p_ml))
        ws_spot = float(np.sum(np.maximum(q - q_ml, 0) * p_spot))
        # 覆盖>1 时多签合同按现货回购（敞口反向）
        if coverage > 1.0:
            ws_spot -= float(np.sum((q_ml - q) * p_spot))
        wholesale = ws_ml + ws_spot
        # 零售价
        if plan == "tou":
            p_ret = retail_price * tou_mult[:len(q)]
        elif plan == "index":
            p_ret = np.clip(p_spot * (1 + markup) + service_fee, PRICE_FLOOR, PRICE_CAP)
        else:
            p_ret = np.full(len(q), retail_price)
        retail_rev = float(np.sum(q * p_ret))
        profit = retail_rev - wholesale
        q_sum = float(np.sum(q))
        retail_avg = retail_rev / max(q_sum, 1e-6)
        wholesale_avg = wholesale / max(q_sum, 1e-6)
        spread = retail_avg - wholesale_avg
        daily.append({
            "date": d, "qty_mwh": round(q_sum, 1),
            "retail_rev": round(retail_rev, 0), "wholesale_cost": round(wholesale, 0),
            "ws_ml": round(ws_ml, 0), "ws_spot": round(ws_spot, 0),
            "profit": round(profit, 0), "retail_avg": round(retail_avg, 1),
            "wholesale_avg": round(wholesale_avg, 1), "spread": round(spread, 1),
            "spread_kwh": round(spread / 1000, 4),
            "coverage": round(coverage, 3),
        })
    dd = pd.DataFrame(daily)
    # 48 时段均价剖面（全样本）
    q_all = (df.groupby(df["slot"] // 2)["load_mw"].mean().to_numpy() * 0.5)
    ps_all = df.groupby(df["slot"] // 2)["rt_price"].mean().to_numpy()
    pd_all = df.groupby(df["slot"] // 2)["dam_price"].mean().to_numpy()
    pml_all = contract_avg * coef[:ML_POINTS]
    if plan == "tou":
        pret_all = retail_price * tou_mult
    elif plan == "index":
        pret_all = np.clip(ps_all * (1 + markup) + service_fee, PRICE_FLOOR, PRICE_CAP)
    else:
        pret_all = np.full(ML_POINTS, retail_price)
    slot_rows = []
    for b in range(ML_POINTS):
        q = q_all[b]; qml = q * coverage
        wcost = qml * pml_all[b] + (q - qml) * ps_all[b]
        rrev = q * pret_all[b]
        slot_rows.append({
            "period": b + 1, "time": SLOT_LABELS[b],
            "qty_mwh": round(q, 1), "spot": round(float(ps_all[b]), 1),
            "dam": round(float(pd_all[b]), 1), "ml_price": round(float(pml_all[b]), 1),
            "retail_price": round(float(pret_all[b]), 1),
            "wholesale_cost": round(float(wcost), 0), "retail_rev": round(float(rrev), 0),
            "spread": round(float(pret_all[b] - (qml * pml_all[b] + (q - qml) * ps_all[b]) / max(q, 1e-6)), 1),
        })
    sp = pd.DataFrame(slot_rows)
    tot_q = float(dd["qty_mwh"].sum())
    tot_rev = float(dd["retail_rev"].sum()); tot_cost = float(dd["wholesale_cost"].sum())
    tot_profit = tot_rev - tot_cost
    spread_avg = (tot_rev - tot_cost) / max(tot_q, 1e-6)
    # 超额收益分享阈值：批零价差 > 0.05 元/kWh（50 元/MWh）的部分按 share 分享
    surplus_thr = 50.0
    surplus = max(spread_avg - surplus_thr, 0.0) * tot_q * surplus_share
    # 三套餐情景对比（同覆盖率、同批发成本）
    scen = []
    for pm, label in [("fixed", "固定价"), ("tou", "峰谷分时"), ("index", "现货指数联动")]:
        if pm == "fixed":
            pr = retail_price * w_curve * 0 + retail_price
        elif pm == "tou":
            pr = retail_price * tou_mult
        else:
            pr = np.clip(ps_all * (1 + markup) + service_fee, PRICE_FLOOR, PRICE_CAP)
        rrev = float(np.sum(q_all * pr))
        wcost = float(np.sum(q_all * coverage * pml_all + np.maximum(q_all - q_all * coverage, 0) * ps_all))
        if coverage > 1.0:
            wcost -= float(np.sum((q_all * coverage - q_all) * ps_all))
        pf = rrev - wcost
        spd = pf / max(float(np.sum(q_all)), 1e-6)
        scen.append({"plan": pm, "label": label, "retail_avg": round(rrev / max(float(np.sum(q_all)), 1e-6), 1),
                     "retail_rev": round(rrev, 0), "wholesale_cost": round(wcost, 0),
                     "profit_per_day": round(pf / len(dates), 0),
                     "spread_kwh": round(spd / 1000, 4)})
    summary = {
        "plan": plan, "plan_label": {"fixed": "固定价", "tou": "峰谷分时", "index": "现货指数联动"}[plan],
        "coverage": coverage, "curve": curve, "month_key": month_key,
        "retail_price": retail_price, "contract_avg": contract_avg,
        "markup": markup, "service_fee": service_fee,
        "days": len(dates), "qty_mwh": round(tot_q, 0),
        "retail_rev": round(tot_rev, 0), "wholesale_cost": round(tot_cost, 0),
        "profit": round(tot_profit, 0), "profit_per_day": round(tot_profit / len(dates), 0),
        "retail_avg": round(tot_rev / max(tot_q, 1e-6), 1),
        "wholesale_avg": round(tot_cost / max(tot_q, 1e-6), 1),
        "spread": round(spread_avg, 1), "spread_kwh": round(spread_avg / 1000, 4),
        "margin_pct": round(tot_profit / max(tot_rev, 1e-6) * 100, 2),
        "surplus_share": surplus_share, "surplus_thr_kwh": surplus_thr / 1000,
        "surplus_to_user": round(surplus, 0), "profit_after_share": round(tot_profit - surplus, 0),
        "scenarios": scen,
        "rule": "售电收益 = 零售市场收入 − 批发市场支出（结算细则第74条，A）",
        "source": "D 级合成演示数据，非真实经营数据",
    }
    return dd, sp, summary


if __name__ == "__main__":
    import data_gen
    df = data_gen.generate()
    d = sorted(df["date"].unique())[-1]
    fc, m = forecast(df, d)
    print("forecast metrics:", m, "负价信号点:", int(fc["neg_price_signal"].sum()), "尖峰信号点:", int(fc["spike_signal"].sum()))
    bid, bs = dam_bid(fc)
    print("dam_bid rows:", len(bid), "summary:", bs)
    d2, d2s = d2_strategy(fc, df[df["date"] == d])
    print("d2 summary:", d2s)
    v = validate_submission(bid, d2, d2s)
    print("validate:", v["can_submit"], v["pass_count"], "/", v["total"])
    daily, sp, st = statistics(df)
    print("statistics:", st)
