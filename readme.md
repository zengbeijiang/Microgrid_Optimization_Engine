# IPGBA_MG: Industrial Park Microgrid Optimization Engine

IPGBA_MG is a Python-based simulation and capacity optimization engine tailored for Commercial and Industrial (C&I) microgrids in the Greater Bay Area (GBA), China. 

This project is built from scratch using an Object-Oriented Programming (OOP) approach to model the physical components and economic constraints of a modern grid-tied microgrid.

## 🚀 Key Features
- **OOP Architecture**: Modular design separating `Microgrid`, `MainGrid`, `Battery`, and `Photovoltaic` components.
- **TOU Arbitrage Logic**: Native support for Guangdong Province's Time-of-Use (TOU) electricity pricing for peak-valley arbitrage.
- **Heuristic Optimization**: Integrates Scipy's Differential Evolution algorithm to automatically determine the most economically viable sizing (Net Present Cost minimization) for PV and Energy Storage Systems (ESS).

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/IPGBA_MG.git
cd IPGBA_MG
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## ⚡ Usage

Run the main optimization engine directly:
```bash
python IPGBA_MG.py
```

*Data generation scripts (`merge_PVGIS_data.py` and `synthetic_data_generator.py`) are provided in the root directory for reproducibility.*