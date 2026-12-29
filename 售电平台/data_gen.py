# -*- coding: utf-8 -*-
"""D 级合成演示数据生成（非真实行情），按江西 5.0 价格边界与净负荷逻辑构造。

生成 30 天 × 96 点（15 分钟）的：
  - 代理用户负荷 load_mw
  - 风电 wind_mw / 光伏 solar_mw
  - 净负荷 net_load_mw = load - wind - solar
  - 日前电价 dam_price (元/MWh) / 实时电价 rt_price (元/MWh)
  - 中长期持仓曲线 holdings_mw（半小时平台，映射到 96 点）
并支持从 CSV 导入真实数据（字段见 README）。
"""
import numpy as np
import pandas as pd
from config import (DA_POINTS, PRICE_FLOOR, PRICE_CAP, BASE_PRICE)

RNG = np.random.default_rng(20261228)


def _day_shape():
    """典型江西日负荷/光伏/风电形状（96 点归一化）。"""
    t = np.linspace(0, 24, DA_POINTS, endpoint=False)
    # 负荷：早峰 8-11、午峰 14-17、晚峰 19-22，凌晨谷
    load = (
        0.62
        + 0.22 * np.exp(-((t - 9.5) / 2.2) ** 2)
        + 0.26 * np.exp(-((t - 15.5) / 2.8) ** 2)
        + 0.34 * np.exp(-((t - 20.0) / 2.0) ** 2)
        - 0.14 * np.exp(-((t - 3.5) / 2.5) ** 2)
    )
    # 光伏：6-18 点钟形，午间峰
    solar = np.clip(np.sin(np.pi * (t - 6) / 12), 0, None) ** 1.4
    # 风电：夜间偏强，午后偏弱
    wind = 0.55 + 0.25 * np.cos(2 * np.pi * (t - 2) / 24)
    return load, solar, wind


def _price_from_netload(net_norm, day_seed, is_rt=False):
    """由净负荷单调映射出电价，含午间负价与晚峰尖峰，限幅到江西边界。"""
    rng = np.random.default_rng(day_seed)
    # 净负荷越高电价越高；午间光伏大发压到负价
    base = 60 + 760 * (net_norm ** 2.1)
    # 晚峰尖峰脉冲
    spike = 220 * np.exp(-((np.arange(DA_POINTS) - 80) / 3.0) ** 2) * (rng.random() < 0.35)
    noise = rng.normal(0, 28 if is_rt else 18, DA_POINTS)
    p = base + spike + noise
    if is_rt:
        p = p + rng.normal(0, 22, DA_POINTS)
    return np.clip(p, PRICE_FLOOR, PRICE_CAP)


def generate(days=30, start="2026-12-01", base_load_mw=820.0):
    """生成 D 级合成数据，返回 DataFrame（长表：date, slot, time, ...）。"""
    load_s, solar_s, wind_s = _day_shape()
    rows = []
    dates = pd.date_range(start, periods=days, freq="D")
    for di, d in enumerate(dates):
        seed = 1000 + di
        rng = np.random.default_rng(seed)
        weekend = d.weekday() >= 5
        # 天气/负荷日因子
        lf = (0.90 if weekend else 1.0) * rng.uniform(0.95, 1.05)
        wf = rng.uniform(0.55, 1.35)   # 风电波动大
        sf = rng.uniform(0.45, 1.15)   # 光伏受天气影响
        load = base_load_mw * lf * load_s * (1 + rng.normal(0, 0.015, DA_POINTS))
        solar = base_load_mw * 0.42 * sf * solar_s
        wind = base_load_mw * 0.28 * wf * wind_s
        net = load - solar - wind
        # 净负荷归一化到 [0,1] 用于电价映射
        net_norm = (net - net.min()) / max(net.max() - net.min(), 1e-6)
        dam = _price_from_netload(net_norm, seed, is_rt=False)
        rt = _price_from_netload(net_norm, seed + 50000, is_rt=True)
        # 中长期持仓：覆盖约 100% 负荷（落在 5.0 偏差安全带 80%~120% 中央），按半小时阶梯
        hold = 1.00 * load * rng.uniform(0.94, 1.06)
        hold = np.repeat(hold.reshape(-1, 2).mean(axis=1), 2)
        for i in range(DA_POINTS):
            hh, mm = divmod(i * 15, 60)
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "slot": i,
                "time": f"{hh:02d}:{mm:02d}",
                "load_mw": round(float(load[i]), 2),
                "wind_mw": round(float(wind[i]), 2),
                "solar_mw": round(float(solar[i]), 2),
                "net_load_mw": round(float(net[i]), 2),
                "dam_price": round(float(dam[i]), 2),
                "rt_price": round(float(rt[i]), 2),
                "holdings_mw": round(float(hold[i]), 2),
            })
    return pd.DataFrame(rows)


def load_csv(path):
    """导入真实数据 CSV；需含列 date,slot,load_mw,net_load_mw,dam_price,rt_price 等。"""
    return pd.read_csv(path)


if __name__ == "__main__":
    df = generate()
    print("rows:", len(df), "days:", df["date"].nunique())
    print("rt_price min/max/mean:", df["rt_price"].min(), df["rt_price"].max(), round(df["rt_price"].mean(), 1))
    print("负价点数:", int((df["rt_price"] < 0).sum()), "尖峰点数(>1000):", int((df["rt_price"] > 1000).sum()))
    print(df.head(3).to_string())
