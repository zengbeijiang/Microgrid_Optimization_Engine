import time
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import differential_evolution

from microgrids.components import Project, Microgrid, Battery, Photovoltaic, MainGrid
import microgrids
from visualization import plot_dispatch_profile, plot_monthly_energy_balance

def load_data(project_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 8760-hour time-series data for PV, load, and electricity prices."""
    print("Loading 8760-hour meteorological and load/price data...")
    pv_data = pd.read_csv(project_root / "data" / "Shenzhen_PV_2023_Clean.csv")
    load_price_data = pd.read_csv(project_root / "data" / "Synthetic_Load_Price_2023.csv")
    
    return (
        pv_data['PV_Power_kWp'].values,
        load_price_data['Load_kW'].values,
        load_price_data['Price_RMB_per_kWh'].values
    )

def create_microgrid(pv_pu: np.ndarray, load_kw: np.ndarray, tou_price: np.ndarray, 
                     pv_size: float = 800.0, bat_size: float = 1000.0) -> Microgrid:
    """Instantiate the microgrid physical model with given PV and Battery capacities."""
    my_project = Project(lifetime=25, discount_rate=0.05, timestep=1.0, currency="RMB")
    
    # Grid parameters: zero feed-in tariff to simulate anti-backflow constraint
    my_grid = MainGrid(grid_capacity=1250.0, buy_price=tou_price, sell_price=0.0)
    
    # Battery parameters (investment price includes soft costs)
    my_battery = Battery(
        energy_rated=bat_size, investment_price=1800.0, om_price=20.0,
        lifetime_calendar=10.0, lifetime_cycles=6000.0,
        charge_rate=0.5, discharge_rate=0.5, loss_factor=0.05,
        SoC_min=0.1, SoC_ini=0.5
    )
    
    # PV parameters (investment price includes soft costs)
    my_pv = Photovoltaic(
        power_rated=pv_size, irradiance=pv_pu,
        investment_price=5500.0, om_price=50.0, lifetime=25.0
    )
    
    return Microgrid(
        project=my_project, load=load_kw, grid=my_grid,
        storage=my_battery, nondispatchables={'PV': my_pv}
    )

def evaluate_microgrid(x: tuple[float, float], pv_pu: np.ndarray, load_kw: np.ndarray, tou_price: np.ndarray) -> float:
    """
    Objective function for optimization.
    x: (PV capacity kW, Battery capacity kWh)
    Returns: Net Present Cost (NPC)
    """
    pv_size, bat_size = x
    mg = create_microgrid(pv_pu, load_kw, tou_price, pv_size, bat_size)
    _, costs = mg.simulate()
    return costs.npc

def run_optimization() -> None:
    """Main execution function: data loading, baseline simulation, and capacity optimization."""
    project_root = Path(__file__).parent
    pv_pu, load_kw, tou_price = load_data(project_root)
    
    # 1. Baseline Simulation
    print("\n--- Baseline Simulation (PV: 800kW, Bat: 1000kWh) ---")
    base_mg = create_microgrid(pv_pu, load_kw, tou_price, pv_size=800.0, bat_size=1000.0)
    op_stats, mg_costs = base_mg.simulate()
    
    print(f"Total Load Demand:    {np.sum(load_kw):.0f} kWh/y")
    print(f"Total PV Generation:  {op_stats.renew_potential_energy:.0f} kWh/y")
    print(f"Grid Import Energy:   {op_stats.grid_import_energy:.0f} kWh/y")
    print(f"PV Spill Rate:        {op_stats.spilled_rate * 100:.2f} %")
    print(f"Net Present Cost:     {mg_costs.npc / 1e4:.2f} 万元")
    
    # 3. Visualization (可视化分析)
    print("\n--- Generating Visualization Plots ---")
    # 可视化夏季某三天(第4000小时起)的72小时连续运行情况
    plot_dispatch_profile(base_mg, op_stats, start_hour=4000, duration=72)
    # 可视化全年12个月的能量平衡结构
    plot_monthly_energy_balance(base_mg, op_stats)
    
    # 4. Capacity Optimization (原先的第2步变成了第4步)
    print("\n--- Differential Evolution Optimization ---")
    bounds = [(0, 5000), (0, 5000)]
    start_time = time.time()
    
    print("Starting optimization algorithm. This may take 10-30 seconds...\n")
    result = differential_evolution(
        evaluate_microgrid, 
        bounds, 
        args=(pv_pu, load_kw, tou_price),
        strategy='best1bin', 
        maxiter=10, 
        popsize=5, 
        polish=True, 
        disp=True
    )
    
    end_time = time.time()
    
    print("\n--- Optimization Results ---")
    if result.success:
        print(f"Optimization successful! Time elapsed: {end_time - start_time:.1f} s")
        print(f"Optimal PV Capacity:      {result.x[0]:.2f} kW")
        print(f"Optimal Battery Capacity: {result.x[1]:.2f} kWh")
        print(f"Optimized NPC:            {result.fun / 1e4:.2f} 万元")
    else:
        print(f"Optimization failed: {result.message}")

if __name__ == "__main__":
    run_optimization()

