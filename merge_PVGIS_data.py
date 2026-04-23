import pandas as pd
import numpy as np
from pathlib import Path

def clean_pvgis_data(input_path, output_path):
    """
    Clean raw PVGIS data and export as a standardized CSV file.
    """
    print(f"Reading raw data from: {input_path}...")
    
    # 1. Read raw data, skip the first 10 rows of metadata
    df_raw = pd.read_csv(input_path, skiprows=10)
    
    # Drop empty rows or footer metadata
    df_raw = df_raw.dropna(subset=['P'])
    
    # Force conversion to numeric types, coercing errors to NaN
    df_raw['P'] = pd.to_numeric(df_raw['P'], errors='coerce')
    df_raw['T2m'] = pd.to_numeric(df_raw['T2m'], errors='coerce')
    
    # Drop rows that failed numeric conversion
    df_raw = df_raw.dropna(subset=['P', 'T2m'])
    
    # Ensure exactly 8760 hours (1 year)
    if len(df_raw) > 8760:
        df_raw = df_raw.iloc[:8760]

    # 2. Unit conversion (W -> kW)
    pv_kw = df_raw['P'].values / 1000.0
    temp_c = df_raw['T2m'].values

    # 3. Timezone conversion (UTC -> UTC+8)
    pv_kw_local = np.roll(pv_kw, 8)
    temp_c_local = np.roll(temp_c, 8)

    # 4. Generate local timestamp index
    local_time = pd.date_range(start='2023-01-01 00:00:00', periods=8760, freq='h')

    # 5. Assemble clean dataframe
    df_clean = pd.DataFrame({
        'Time_Local': local_time,
        'PV_Power_kWp': pv_kw_local,
        'Temperature_C': temp_c_local
    })

    # 6. Export to CSV
    df_clean.to_csv(output_path, index=False, float_format='%.4f')
    print(f"Data successfully saved to: {output_path}")
    
    print("\nData preview (first 5 rows):")
    print(df_clean.head())

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent
    
    RAW_CSV = PROJECT_ROOT / "data" / "Shenzhen_PV_2023.csv"
    CLEAN_CSV = PROJECT_ROOT / "data" / "Shenzhen_PV_2023_Clean.csv"
    
    try:
        if not RAW_CSV.exists():
            raise FileNotFoundError
            
        clean_pvgis_data(RAW_CSV, CLEAN_CSV)
    except FileNotFoundError:
        print(f"Error: File not found.")
        print(f"Please ensure the raw data file exists at the following path:")
        print(f"{RAW_CSV}")