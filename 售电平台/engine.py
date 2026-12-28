# -*- coding: utf-8 -*-
"""售电公司购电侧决策引擎（江西 4.0 口径）。

四大模块：
  1. 市场预测分析：负荷预测 + 电价预测（P10/P50/P90 概率区间、负价/尖峰识别、精度评估）
  2. 现货报价策略（购电侧）：中长期持仓分解 → 现货敞口 → 分时段购电/报价建议
  3. D-2 交易策略：江西中长期 D-2 窗口（下限 0、上限联动现货）补仓/减仓决策与风控
  4. 复盘归因：预测偏差 + 策略收益 vs 基准归因

方法借鉴：
  - price_forecast（净负荷、负价识别、尖峰捕捉、分时段精度、Excel 报告）
  - epftoolbox / PriceFM（概率区间、分位数评估）
  - energy-skills《售电零售与风险专家》《现货报价量化专家》（购电侧口径、偏差风控）
  - nexa-bidkit（曲线构造与申报前校验的工程范式）
模型为可解释的统计/分位数模型 + numpy 实现，零重型依赖，便于替换为真实数据上的 LightGBM/Transformer。
"""
import numpy as np
import pandas as pd
from config import (DA_POINTS, PRICE_FLOOR, PRICE_CAP,
                    D2_PRICE_FLOOR, D2_PRICE_CAP)


def _quantile(x, q):
    return float(np.quantile(x, q)) if len(x) else 0.0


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

    # 电价预测：以净负荷相对历史的偏移做线性修正（净负荷越高电价越高的单调关系）
    if len(hist) > 3:
        h = hist.groupby("slot").agg(net=("net_load_mw", "mean"), rt=("rt_price", "mean"))
        x = h["net"].to_numpy(); y = h["rt"].to_numpy()
        if np.std(x) > 1e-6:
            slope = np.cov(x, y)[0, 1] / np.var(x)
            slope = float(np.clip(slope, 0, 3.0))  # 约束单调正向
        else:
            slope = 0.8
        cur_net = cur["net_load_mw"].to_numpy()
        net_ref = np.array([np.mean(hist[hist["slot"] == s]["net_load_mw"]) for s in range(DA_POINTS)])
        adj = np.clip(slope * (cur_net - net_ref), -220, 220)
    else:
        adj = np.zeros(DA_POINTS)
    rt_fc = np.clip(rt_p50 + adj, PRICE_FLOOR, PRICE_CAP)
    rt_fc_lo = np.clip(rt_p10 + adj, PRICE_FLOOR, PRICE_CAP)
    rt_fc_hi = np.clip(rt_p90 + adj, PRICE_FLOOR, PRICE_CAP)

    # 精度评估（用历史最近一日做样本外检验）
    metrics = {}
    if len(dates) > idx >= 1:
        prev = dates[idx - 1]
        p = df[df["date"] == prev].sort_values("slot")
        # 用更早历史预测 prev
        h2 = df[df["date"].isin(dates[max(0, idx - hist_days):idx - 1])]
        if len(h2):
            pv = h2.pivot_table(index="slot", columns="date", values="rt_price").median(axis=1).reindex(range(DA_POINTS)).to_numpy()
            act = p["rt_price"].to_numpy()
            mae = float(np.mean(np.abs(pv - act)))
            rmse = float(np.sqrt(np.mean((pv - act) ** 2)))
            mape = float(np.mean(np.abs((pv - act) / np.maximum(np.abs(act), 50))) * 100)
            metrics = {"mae": round(mae, 1), "rmse": round(rmse, 1),
                       "mape": round(mape, 1), "eval_date": prev}

    rows = []
    for i in range(DA_POINTS):
        rows.append({
            "slot": i, "time": cur.loc[i, "time"],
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
# 2. 现货报价策略（购电侧）
# ---------------------------------------------------------------------------
def spot_strategy(fc_df, cur_df, risk_aversion=0.5, hold_ratio=1.0):
    """购电侧「中长期持仓曲线分解优化 + 现货敞口」策略。

    业务口径：已签中长期合同总持仓电量固定，通过把持仓曲线更多分配到
    高现货价时段、少分配到低/负价时段，使现货敞口自然落在低价窗口，
    降低综合购电成本。这是售电公司真实做的持仓曲线分解优化。
    risk_aversion ∈ [0,1]：越高越保守（分解倾斜更温和、负价超买更克制）。
    """
    load = fc_df["load_fc"].to_numpy()
    rt = fc_df["rt_fc"].to_numpy()
    hold0 = np.clip(cur_df.sort_values("slot")["holdings_mw"].to_numpy() * hold_ratio, 0, None)
    # 中长期合约价：以全样本现货均价近似（代表锁价水平），演示口径
    hold_price = float(np.mean(cur_df["rt_price"].to_numpy())) if "rt_price" in cur_df.columns else float(np.mean(rt))
    E_hold = float(np.sum(hold0))  # 总持仓电量固定

    # 按预测现货价高低给持仓分配权重（价越高分得越多），风险厌恶抑制倾斜幅度
    strength = 1.2 * (1 - 0.6 * risk_aversion)
    w = np.exp(strength * (rt - np.mean(rt)) / max(np.std(rt), 1e-6))
    w = w * np.minimum(hold0, load)  # 不超过该时段负荷
    hold_opt = E_hold * w / max(w.sum(), 1e-6)
    hold_opt = np.minimum(hold_opt, load)
    # 归一化到总持仓电量（受单时段上限约束后）
    if hold_opt.sum() > 0:
        hold_opt = hold_opt * min(E_hold / hold_opt.sum(), 1.0)
    exposure = load - hold_opt  # 现货净购入

    rows = []
    for i in range(DA_POINTS):
        p = rt[i]
        if p < 0:
            action = "负价超买"
            buy = exposure[i] + (0.10 * load[i] * (1 - 0.5 * risk_aversion))
        elif p <= hold_price * 0.6:
            action = "现货多买"
            buy = exposure[i]
        elif p <= hold_price * 1.3:
            action = "现货补购"
            buy = exposure[i]
        else:
            action = "持仓覆盖"
            buy = max(0.0, exposure[i]) * 0.7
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
    # 事后检验成本：用当日实际现货价
    act_rt = cur_df.sort_values("slot")["rt_price"].to_numpy() if "rt_price" in cur_df.columns else rt
    cost_strategy = float(np.sum(hold_opt) * hold_price + np.sum(s["spot_buy"] * act_rt))
    cost_base = float(np.sum(hold0) * hold_price + np.sum((load - hold0) * act_rt))
    cost_all_spot = float(np.sum(load * act_rt))
    cost_all_hold = float(np.sum(load) * hold_price)
    tot = max(load.sum(), 1e-6)
    summary = {
        "hold_price": round(hold_price, 1),
        "E_hold": round(E_hold, 0),
        "cost_strategy": round(cost_strategy, 0),
        "cost_base": round(cost_base, 0),
        "cost_all_spot": round(cost_all_spot, 0),
        "cost_all_hold": round(cost_all_hold, 0),
        "save_vs_base": round(cost_base - cost_strategy, 0),
        "save_vs_all_spot": round(cost_all_spot - cost_strategy, 0),
        "avg_price_strategy": round(cost_strategy / tot, 1),
        "avg_price_base": round(cost_base / tot, 1),
        "avg_price_all_spot": round(cost_all_spot / tot, 1),
    }
    return s, summary


# ---------------------------------------------------------------------------
# 3. D-2 交易策略（江西中长期 D-2 窗口）
# ---------------------------------------------------------------------------
def d2_strategy(fc_df, cur_df, target_coverage=0.85):
    """江西中长期 D-2 窗口决策：各半小时时段补仓/减仓/维持 + 报价区间 + 偏差风控。

    江西 4.0 口径：D-2 时段价格下限 0 元/MWh、上限与现货上限一致（A 级）。
    D-2 买电量以「目标覆盖率 × 预测负荷 − 已有持仓」确定，
    报价不高于 D-2 上限、不低于 0，并按价格预测给出分档报价。
    """
    load = fc_df["load_fc"].to_numpy()
    rt = fc_df["rt_fc"].to_numpy()
    hold = cur_df.sort_values("slot")["holdings_mw"].to_numpy()
    # 聚合到半小时（每 2 个 15 分钟点为 1 个 30 分钟合同时段）
    rows = []
    for b in range(DA_POINTS // 2):
        sl = slice(b * 2, b * 2 + 2)
        L = float(np.mean(load[sl]))
        p = float(np.mean(rt[sl]))
        H = float(np.mean(hold[sl]))
        target = target_coverage * L
        gap = target - H                      # >0 需补仓，<0 可减仓
        # 报价：不高于现货预测价的一定折扣，且在 [0, D2上限] 内
        bid = float(np.clip(min(p * 0.92, D2_PRICE_CAP), D2_PRICE_FLOOR, D2_PRICE_CAP))
        if gap > 0.03 * L:
            action = "D-2补仓"
        elif gap < -0.03 * L:
            action = "D-2减仓"
        else:
            action = "维持"
        qty = round(max(gap, 0) if action == "D-2补仓" else (min(gap, 0) if action == "D-2减仓" else 0), 2)
        rows.append({
            "period": b + 1,
            "time": f"{fc_df.loc[b*2, 'time']}-{fc_df.loc[b*2+1, 'time'][-2:]}",
            "load_fc": round(L, 1),
            "holdings": round(H, 1),
            "target": round(target, 1),
            "gap": round(gap, 1),
            "rt_fc": round(p, 1),
            "bid_price": round(bid, 1),
            "action": action,
            "qty_mw": qty,
        })
    d2 = pd.DataFrame(rows)
    summary = {
        "target_coverage": target_coverage,
        "d2_floor": D2_PRICE_FLOOR,
        "d2_cap": D2_PRICE_CAP,
        "buy_periods": int((d2["action"] == "D-2补仓").sum()),
        "sell_periods": int((d2["action"] == "D-2减仓").sum()),
        "net_buy_mw": round(float(d2["qty_mw"].sum()), 1),
        "cost_est": round(float((d2["qty_mw"] * d2["bid_price"]).sum()), 0),
        "coverage_after": round(float((d2["holdings"] + d2["qty_mw"]).sum() / max(d2["load_fc"].sum(), 1e-6)), 3),
    }
    return d2, summary


# ---------------------------------------------------------------------------
# 4. 复盘归因
# ---------------------------------------------------------------------------
def attribution(df, target_date):
    """预测 vs 实际、策略收益 vs 全现货基准的偏差归因。"""
    dates = sorted(df["date"].unique())
    idx = dates.index(target_date) if target_date in dates else len(dates) - 1
    cur = df[df["date"] == dates[idx]].sort_values("slot").reset_index(drop=True)
    fc, metrics = forecast(df, dates[idx])
    load_fc = fc["load_fc"].to_numpy()
    rt_fc = fc["rt_fc"].to_numpy()
    load_act = cur["load_mw"].to_numpy()
    rt_act = cur["rt_price"].to_numpy()
    hold = cur["holdings_mw"].to_numpy()

    load_err = load_fc - load_act
    price_err = rt_fc - rt_act
    # 偏差电量成本 = 负荷预测偏差 × 实时价
    dev_cost = float(np.sum(load_err * rt_act) / 1000)  # 千元
    # 价格预测偏差对现货补购部分的影响
    exposure = np.maximum(load_fc - hold, 0)
    price_cost = float(np.sum(price_err * exposure) / 1000)
    # 策略 vs 全现货（用当日实际价，事后检验）
    _, ssum = spot_strategy(fc, cur)
    return {
        "date": dates[idx],
        "load_mae_mw": round(float(np.mean(np.abs(load_err))), 1),
        "load_mape": round(float(np.mean(np.abs(load_err) / np.maximum(load_act, 1)) * 100), 2),
        "price_mae": round(float(np.mean(np.abs(price_err))), 1),
        "price_mape": round(float(np.mean(np.abs(price_err) / np.maximum(np.abs(rt_act), 50)) * 100), 2),
        "dev_cost_k": round(dev_cost, 1),
        "price_cost_k": round(price_cost, 1),
        "save_vs_base": ssum["save_vs_base"],
        "save_vs_all_spot": ssum["save_vs_all_spot"],
        "avg_price_strategy": ssum["avg_price_strategy"],
        "avg_price_base": ssum["avg_price_base"],
        "avg_price_all_spot": ssum["avg_price_all_spot"],
        "fc_metrics": metrics,
    }


if __name__ == "__main__":
    import data_gen
    df = data_gen.generate()
    d = sorted(df["date"].unique())[-1]
    fc, m = forecast(df, d)
    print("forecast metrics:", m, "负价信号点:", int(fc["neg_price_signal"].sum()), "尖峰信号点:", int(fc["spike_signal"].sum()))
    s, ss = spot_strategy(fc, df[df["date"] == d])
    print("spot summary:", ss)
    d2, d2s = d2_strategy(fc, df[df["date"] == d])
    print("d2 summary:", d2s)
    print("attribution:", attribution(df, d))
