""" Microgrid operation modeling
"""
# Copyright (c) 2022, Evelise de G. Antunes, Nabil Sadou and Pierre Haessig
# Distributed under the terms of the MIT License.
# The full license is in the file LICENSE.txt, distributed with this software.

from dataclasses import dataclass

import numpy as np

from .components import Microgrid

__all__ = ['sim_operation']


@dataclass
class OperationStats:
    """Aggregated statistics over the simulated Microgrid operation

    (simulation duration is assumed to be 1 year)
    """
    # Load statistics
    served_energy: float = 0.0
    "energy actually served to the load (kWh/y)"
    shed_energy: float = 0.0
    "shed energy, that is not served to the load (kWh/y)"
    shed_max: float = 0.0
    "maximum load shedding power (kW)"
    shed_hours: float = 0.0
    "cumulated duration of load shedding (h/y)"
    shed_duration_max: float = 0.0
    "maximum consecutive duration of load shedding (h)"
    shed_rate: float = 0.0
    "ratio of shed energy to the desired load (∈ [0,1])"

    # Main Grid statistics
    grid_import_energy: float = 0.0
    "energy imported from the main grid (kWh/y)"
    grid_export_energy: float = 0.0
    "energy exported to the main grid (kWh/y)"
    grid_import_kw: np.ndarray = None
    "hourly grid import time series (kW)"
    grid_export_kw: np.ndarray = None
    "hourly grid export time series (kW)"

    # Time-series for visualization
    Psto_kw: np.ndarray = None
    "hourly battery charge/discharge power (kW, >0 is discharge)"
    SoC: np.ndarray = None
    "hourly State of Charge (p.u. ∈ [0,1])"
    Pspill_kw: np.ndarray = None
    "hourly spilled power (kW)"

    # Energy storage (e.g. battery) statistics
    storage_cycles: float = 0.0
    "cycling of the energy storage (cycles/y)"
    storage_char_energy: float = 0.0
    "energy charged into the energy storage (kWh/y)"
    storage_dis_energy: float = 0.0
    "energy discharged out of the energy storage (kWh/y)"
    storage_loss_energy: float = 0.0
    "energy lossed in the energy storage (kWh/y)"

    # Non-dispatchable (typ. renewables) sources statistics
    spilled_energy: float = 0.0
    "spilled energy (typ. from excess of renewables) (kWh/y)"
    spilled_max: float = 0.0
    "maximum spilled power (typ. from excess of renewables) (kW)"
    spilled_rate: float = 0.0
    "ratio of spilled energy to the energy potentially supplied by renewables (∈ [0,1])"
    renew_potential_energy: float = 0.0
    "energy potentially supplied by renewables in the absence spillage (kWh/y)"
    renew_energy: float = 0.0
    "energy actually supplied by renewables when substracting spillage (kWh/y)"
    renew_rate: float = 0.0
    "ratio of energy actually supplied by renewables (net of storage loss) to the energy served to the load (∈ [0,1])"





def dispatch(Pnl_req, Psto_cmax, Psto_dmax, Pgrid_max, current_price) -> tuple[float, float, float, float, float]:
    """Energy dispatch decision for a Grid-tied Solar-Storage system with TOU Arbitrage.

    Parameters
    ----------
    Pnl_req: float
        Requested net load (desired load - non dispatchable potential) (kW).
    Psto_cmax: float
        Maximum storage charge power (kW, < 0).
    Psto_dmax: float
        Maximum storage discharge power (kW).
    Pgrid_max: float
        Transformer capacity limit of the main grid (kW).
    current_price: float
        Current grid electricity buy price (RMB/kWh).
    """
    Pgrid_import = 0.0
    Pgrid_export = 0.0
    Psto = 0.0
    Pspill = 0.0
    Pshed = 0.0
    
    # 设定大湾区峰谷电价阈值
    VALLEY_PRICE_THRESHOLD = 0.30  # 谷电低于 0.30 元
    PEAK_PRICE_THRESHOLD = 1.00    # 峰电高于 1.00 元

    # --- 1. 谷电时段：强制充电套利 (只要电池没满) ---
    if current_price <= VALLEY_PRICE_THRESHOLD:
        # 电池充电不能导致变压器过载而切断用户负荷
        if Pnl_req >= Pgrid_max:
            Psto = 0.0 # 变压器连负荷都保不住，别提充电了
        else:
            # Psto_cmax是负数，-(Pgrid_max - Pnl_req)也是负数
            # max() 即取绝对值较小的一个，防止充电功率超过变压器剩余容量
            Psto = max(Psto_cmax, -(Pgrid_max - Pnl_req))
            
        net_load = Pnl_req - Psto # 更新需要向电网请求的净功率
        
        if net_load >= 0.0:
            if net_load >= Pgrid_max:
                Pgrid_import = Pgrid_max
                Pshed = net_load - Pgrid_import
            else:
                Pgrid_import = net_load
        else:
            surplus = -net_load
            if surplus >= Pgrid_max:
                Pgrid_export = Pgrid_max
                Pspill = surplus - Pgrid_export
            else:
                Pgrid_export = surplus

    # --- 2. 峰电时段：放电套利 (顶替昂贵的电网买电) ---
    elif current_price >= PEAK_PRICE_THRESHOLD:
        # 只有当有净负荷需求时才放电，且最多只放 Pnl_req (防逆流，不贱卖给电网)
        if Pnl_req > 0.0:
            Psto = min(Psto_dmax, Pnl_req) 
        else:
            Psto = 0.0 # 光伏已经够了，电池不放电
            
        net_load = Pnl_req - Psto
        
        if net_load >= 0.0:
            if net_load >= Pgrid_max:
                Pgrid_import = Pgrid_max
                Pshed = net_load - Pgrid_import
            else:
                Pgrid_import = net_load
        else:
            surplus = -net_load
            if surplus >= Pgrid_max:
                Pgrid_export = Pgrid_max
                Pspill = surplus - Pgrid_export
            else:
                Pgrid_export = surplus

    # --- 3. 平电时段：保守自用 (吸收多余光伏，留电量给峰段) ---
    else:
        if Pnl_req < 0.0:
            # 光伏有富余，优先充入电池 (Pnl_req是负数，Psto_cmax也是负数)
            Psto = max(Psto_cmax, Pnl_req)
        else:
            # 光伏不足，按理说不放电(留到峰段)，但要防止变压器过载
            if Pnl_req > Pgrid_max:
                # 变压器超载了，电池必须帮忙放电保供电
                Psto = min(Psto_dmax, Pnl_req - Pgrid_max)
            else:
                Psto = 0.0
                
        net_load = Pnl_req - Psto
        
        if net_load >= 0.0:
            if net_load >= Pgrid_max:
                Pgrid_import = Pgrid_max
                Pshed = net_load - Pgrid_import
            else:
                Pgrid_import = net_load
        else:
            surplus = -net_load
            if surplus >= Pgrid_max:
                Pgrid_export = Pgrid_max
                Pspill = surplus - Pgrid_export
            else:
                Pgrid_export = surplus

    return Pgrid_import, Pgrid_export, Psto, Pspill, Pshed


def sim_operation(mg: Microgrid) -> OperationStats:
    """Simulate the operation of Microgrid project `mg`.

    Returns operational statistics.
    """
    # Renewable power generation
    # (remark on naming convention: all non-dispatchable sources are assumed renewable!)
    renew_productions = [nd.production() for nd in mg.nondispatchables.values()]
    renew_potential = sum(renew_productions)

    # Desired net load
    Pnl_request = mg.load - renew_potential

    # Fixed parameters and short aliases
    K = len(mg.load)
    dt = mg.project.timestep
    Psto_pmax =  mg.storage.discharge_rate * mg.storage.energy_rated
    Psto_pmin = -mg.storage.charge_rate * mg.storage.energy_rated # <0 in line with the generator convention for Psto
    Esto_max = mg.storage.energy_rated
    Esto_min = mg.storage.SoC_min * mg.storage.energy_rated
    sto_loss = mg.storage.loss_factor


    # Initialization of loop variables
    # Initial storage state
    Esto_ini = mg.storage.SoC_ini * mg.storage.energy_rated
    Esto = Esto_ini
    # Operation statistics counters initialiazed at zero
    op_st = OperationStats()
    op_st.grid_import_kw = np.zeros(K)
    op_st.grid_export_kw = np.zeros(K)
    op_st.Psto_kw = np.zeros(K)
    op_st.SoC = np.zeros(K)
    op_st.Pspill_kw = np.zeros(K)
    
    shed_duration = 0.0 # duration of current load shedding event (h)

    ### Operation simulation loop
    for k in range(K):

        ### Decide energy dispatch

        # Storage energy and power limits (TODO: move to dispatch)
        Psto_emin = - (Esto_max - Esto) / ((1 - sto_loss) * dt)
        Psto_emax = (Esto - Esto_min) / ((1 + sto_loss) * dt)
        Psto_dmax = min(Psto_emax, Psto_pmax)
        Psto_cmax = max(Psto_emin, Psto_pmin)

        # 获取当前时刻的电价
        current_price = mg.grid.buy_price[k]

        Pgrid_import, Pgrid_export, Psto, Pspill, Pshed = dispatch(
            Pnl_request[k],
            Psto_cmax, Psto_dmax,
            mg.grid.grid_capacity,
            current_price)

        # Storage dynamics
        Esto = Esto - (Psto + sto_loss*abs(Psto))*dt

        ### Aggregate operation statistics
        
        # Record hourly grid interactions into the arrays
        op_st.grid_import_kw[k] = Pgrid_import
        op_st.grid_export_kw[k] = Pgrid_export
        op_st.Psto_kw[k] = Psto
        op_st.SoC[k] = Esto / mg.storage.energy_rated if mg.storage.energy_rated > 0 else 0.0
        op_st.Pspill_kw[k] = Pspill
        
        op_st.grid_import_energy += Pgrid_import * dt
        op_st.grid_export_energy += Pgrid_export * dt

        # Load statistics
        op_st.shed_energy += Pshed*dt
        op_st.shed_max = max(op_st.shed_max, Pshed)
        if Pshed > 0.0:
            op_st.shed_hours += dt
            shed_duration += dt
            op_st.shed_duration_max = max(op_st.shed_duration_max, shed_duration)
        else:
            # reset duration of current load shedding event
            shed_duration = 0.0

        # Dispatchable generator statistics
        # Removed Diesel generator logic in favor of Main Grid logic

        # Energy storage (e.g. battery) statistics
        if Psto > 0.0: # discharge
            op_st.storage_dis_energy += Psto*dt
        else:
            op_st.storage_char_energy -= Psto*dt

        # Non-dispatchable (typ. renewables) sources statistics
        op_st.spilled_energy += Pspill*dt
        op_st.spilled_max = max(op_st.spilled_max, Pspill)
    # end for each instant k

    # Some more aggregated operation statistics
    load_energy = np.sum(mg.load)*dt
    op_st.served_energy = load_energy - op_st.shed_energy
    op_st.shed_rate = op_st.shed_energy / load_energy \
        if load_energy != 0.0 else np.nan

    op_st.storage_loss_energy = op_st.storage_char_energy \
        - op_st.storage_dis_energy - (Esto - Esto_ini)
    storage_throughput = op_st.storage_char_energy + op_st.storage_dis_energy
    op_st.storage_cycles = storage_throughput / (2*mg.storage.energy_rated) \
        if mg.storage.energy_rated != 0.0 else np.nan

    op_st.renew_potential_energy = np.sum(renew_potential)
    op_st.renew_energy = op_st.renew_potential_energy - op_st.spilled_energy
    op_st.renew_rate = 1 - op_st.grid_import_energy/op_st.served_energy \
        if op_st.served_energy != 0.0 else np.nan
    op_st.spilled_rate = op_st.spilled_energy / op_st.renew_potential_energy \
        if op_st.renew_potential_energy != 0.0 else np.inf
    return op_st
