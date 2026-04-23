import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

def generate_guangdong_tou(days=365):
    """
    Generate typical Time-of-Use (TOU) electricity pricing array for Guangdong C&I.
    - Valley (00:00-08:00): 0.25 RMB/kWh
    - Flat (08:00-10:00, 12:00-14:00, 19:00-24:00): 0.65 RMB/kWh
    - Peak (10:00-12:00, 14:00-19:00): 1.15 RMB/kWh
    """
    daily_price = np.zeros(24)
    daily_price[0:8] = 0.25
    daily_price[8:10] = 0.65
    daily_price[12:14] = 0.65
    daily_price[19:24] = 0.65
    daily_price[10:12] = 1.15
    daily_price[14:19] = 1.15
    
    return np.tile(daily_price, days)

def generate_industrial_load(peak_load_kw=1000, days=365):
    """
    Generate a typical industrial day-shift load profile with Gaussian noise.
    peak_load_kw: Peak load of the industrial park (default 1000kW).
    """
    # 1. Base 24-hour daily profile (per unit, 0-1)
    daily_profile_pu = np.array([
        0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15, 0.4,  # 00:00 - 07:00
        0.8, 0.9, 1.0, 0.95,                       # 08:00 - 11:00
        0.6, 0.6,                                  # 12:00 - 13:00
        0.9, 0.95, 1.0, 0.85,                      # 14:00 - 17:00
        0.5, 0.3, 0.2, 0.15, 0.1, 0.1              # 18:00 - 23:00
    ])
    
    # 2. Scale to actual power and tile to 365 days
    base_annual_load = np.tile(daily_profile_pu * peak_load_kw, days)
    
    # 3. Add Gaussian noise (mean=0, std=5% of peak load) to simulate real-world variance
    noise_std_dev = peak_load_kw * 0.05
    noise = np.random.normal(loc=0.0, scale=noise_std_dev, size=24 * days)
    
    # Apply noise and clip to prevent negative load values
    realistic_annual_load = np.clip(base_annual_load + noise, a_min=0.0, a_max=None)
    
    return realistic_annual_load

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent
    OUTPUT_CSV = PROJECT_ROOT / "data" / "Synthetic_Load_Price_2023.csv"
    
    print("Generating synthetic load and TOU price data...")
    
    # 1. Generate 8760-hour data
    tou_8760 = generate_guangdong_tou()
    load_8760 = generate_industrial_load(peak_load_kw=1200)
    
    # 2. Generate local timestamps
    local_time = pd.date_range(start='2023-01-01 00:00:00', periods=8760, freq='h')
    
    # 3. Assemble and export to CSV
    df_synthetic = pd.DataFrame({
        'Time_Local': local_time,
        'Load_kW': load_8760,
        'Price_RMB_per_kWh': tou_8760
    })
    
    df_synthetic.to_csv(OUTPUT_CSV, index=False, float_format='%.4f')
    print(f"Data generation complete. File saved to: {OUTPUT_CSV}")
    
    # 4. Visualize the first 48 hours
    plt.figure(figsize=(12, 5))
    plt.plot(df_synthetic['Load_kW'][:48], label='Industrial Load (kW)', color='blue', linewidth=2)
    plt.step(range(48), df_synthetic['Price_RMB_per_kWh'][:48] * 1000, where='post', 
             label='TOU Price (scaled x1000 for visibility)', color='red', linestyle='--')
    plt.title("Synthetic Industrial Load vs TOU Price (First 48 Hours)")
    plt.xlabel("Hour")
    plt.ylabel("Power (kW) / Scaled Price")
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.show()