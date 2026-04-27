import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 设置中文字体，防止图表中的中文显示为方块
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows默认黑体
plt.rcParams['axes.unicode_minus'] = False

def plot_dispatch_profile(mg, op_stats, start_hour=4000, duration=72):
    """
    绘制指定时段内的微电网运行调度详细曲线（多子图联合分析）
    这在EMS开发中被称为 "Dispatch Plot" 或 "Energy Balance Plot"
    """
    end_hour = start_hour + duration
    time_axis = np.arange(duration)
    
    # 提取所需时间段的时序数据
    load = mg.load[start_hour:end_hour]
    # 如果有多个新能源设备，全部加起来
    pv = sum([nd.production()[start_hour:end_hour] for nd in mg.nondispatchables.values()])
    
    p_sto = op_stats.Psto_kw[start_hour:end_hour]      # 电池充放电功率 (>0为放电)
    grid_imp = op_stats.grid_import_kw[start_hour:end_hour] # 电网买电
    soc = op_stats.SoC[start_hour:end_hour]            # 电池荷电状态
    price = mg.grid.buy_price[start_hour:end_hour]     # 分时电价
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [2, 1, 1]})
    
    # --- 子图 1：功率平衡 (Power Balance) ---
    ax1.set_title(f"微电网连续 {duration} 小时精细化调度曲线 (从第 {start_hour} 小时起)", fontsize=14)
    ax1.plot(time_axis, load, label='负荷需求 (Load)', color='black', linewidth=2, zorder=5)
    ax1.plot(time_axis, pv, label='光伏发电 (PV)', color='orange', linestyle='--', linewidth=1.5)
    
    # 用面积图展示能源供给来源
    ax1.fill_between(time_axis, 0, grid_imp, color='gray', alpha=0.3, label='电网购电 (Grid Import)')
    
    # 电池放电(>0)和充电(<0)
    p_sto_discharge = np.maximum(p_sto, 0)
    p_sto_charge = np.minimum(p_sto, 0)
    ax1.bar(time_axis, p_sto_discharge, color='red', alpha=0.6, label='电池放电 (Discharge)', width=1.0)
    ax1.bar(time_axis, p_sto_charge, color='green', alpha=0.6, label='电池充电 (Charge)', width=1.0)
    
    ax1.set_ylabel('功率 (kW)')
    ax1.legend(loc='upper right', ncol=2)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # --- 子图 2：电池状态 (State of Charge) ---
    ax2.plot(time_axis, soc * 100, color='blue', linewidth=2, label='SoC (%)')
    ax2.axhline(y=mg.storage.SoC_min * 100, color='red', linestyle='--', alpha=0.5, label='SoC 下限')
    ax2.set_ylabel('电池电量 (%)')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    # --- 子图 3：电价引导 (Price Arbitrage) ---
    ax3.step(time_axis, price, color='purple', linewidth=2, where='mid', label='分时电价 (TOU Price)')
    ax3.set_ylabel('电价 (元/kWh)')
    ax3.set_xlabel('时间 (小时)')
    ax3.legend(loc='upper right')
    ax3.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.show()

def plot_monthly_energy_balance(mg, op_stats):
    """
    绘制每月的能量平衡柱状图 (宏观统计)
    """
    # 将8760小时的数据按月折叠 (假设非闰年)
    days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    hours_in_month = [d * 24 for d in days_in_month]
    
    # 切分数组
    splits = np.cumsum(hours_in_month)[:-1]
    
    load_monthly = [np.sum(x) for x in np.split(mg.load, splits)]
    pv_monthly = [np.sum(x) for x in np.split(sum([nd.production() for nd in mg.nondispatchables.values()]), splits)]
    grid_imp_monthly = [np.sum(x) for x in np.split(op_stats.grid_import_kw, splits)]
    
    months = ['1月', '2月', '3月', '4月', '5月', '6月', '7月', '8月', '9月', '10月', '11月', '12月']
    x = np.arange(len(months))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.35
    
    ax.bar(x - width/2, load_monthly, width, label='总负荷需求', color='black', alpha=0.7)
    ax.bar(x + width/2, pv_monthly, width, label='光伏总发电', color='orange', alpha=0.8)
    ax.bar(x + width/2, grid_imp_monthly, width, bottom=pv_monthly, label='电网补充', color='gray', alpha=0.5)
    
    ax.set_ylabel('电量 (kWh)')
    ax.set_title('全年各月微电网能源供给结构')
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.legend()
    plt.show()