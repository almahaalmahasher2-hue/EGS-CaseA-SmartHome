"""
EGS Coursework – Case A: Smart Home Energy Management (PV + Battery)
Extension: EV Integration

Policies implemented:
  1. Self-Consumption First (SCF)  – greedy rule-based dispatch
  2. Tariff-Aware LP Optimisation  – minimise total electricity cost via linear programming

Extension: EV integration using caseA_ev_events.csv
  - EV must be fully charged by departure
  - EV scheduled during cheapest hours within arrival–departure window

Author: Almaha Almahasher
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.optimize import linprog
import warnings, os
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# 0. PATHS & OUTPUT DIRECTORY
# ──────────────────────────────────────────────
MAIN_CSV = "/mnt/user-data/uploads/caseA_smart_home_30min_summer.csv"
EV_CSV   = "/mnt/user-data/uploads/caseA_ev_events.csv"
OUT_DIR  = "/mnt/user-data/outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# 1. SYSTEM PARAMETERS
# ──────────────────────────────────────────────
BAT_CAP      = 5.0    # kWh  – usable battery capacity
BAT_MAX_CH   = 2.5    # kW   – max charge power
BAT_MAX_DIS  = 2.5    # kW   – max discharge power
ETA_CH       = 0.95   # charge efficiency
ETA_DIS      = 0.95   # discharge efficiency
SOC_INIT     = 0.50   # initial SOC as fraction of capacity
SOC_MIN      = 0.0    # minimum SOC (fraction)
SOC_MAX      = 1.0    # maximum SOC (fraction)
DT           = 0.5    # timestep hours (30 min)

SOC_INIT_KWH = SOC_INIT * BAT_CAP   # = 2.5 kWh

# ──────────────────────────────────────────────
# 2. LOAD DATA
# ──────────────────────────────────────────────
df = pd.read_csv(MAIN_CSV, parse_dates=['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)

T       = len(df)                                        # number of timesteps
pv      = df['pv_kw'].values                             # kW
load    = df['base_load_kw'].values                      # kW
tariff  = df['import_tariff_gbp_per_kwh'].values         # £/kWh
export  = df['export_price_gbp_per_kwh'].values          # £/kWh
time    = df['timestamp']

ev_df = pd.read_csv(EV_CSV, parse_dates=['arrival_time','departure_time'])

print("=" * 60)
print("CASE A – SMART HOME ENERGY MANAGEMENT")
print("=" * 60)
print(f"Timesteps : {T} ({T*DT/24:.0f} days, Δt = {DT*60:.0f} min)")
print(f"PV peak   : {pv.max():.2f} kW")
print(f"Load peak : {load.max():.2f} kW")
print(f"Import tariff: {tariff.min()*100:.1f}p – {tariff.max()*100:.1f}p /kWh")
print(f"Export price : {export.min()*100:.1f}p – {export.max()*100:.1f}p /kWh")
print()

# ──────────────────────────────────────────────
# 3. POLICY 1 – SELF-CONSUMPTION FIRST (SCF)
# ──────────────────────────────────────────────
# Rule logic (per timestep):
#   net = pv - load
#   if net > 0 (PV surplus):
#       charge battery up to min(net, BAT_MAX_CH, headroom)
#       remaining surplus → export to grid
#   if net < 0 (PV deficit):
#       discharge battery up to min(|net|, BAT_MAX_DIS, available)
#       remaining deficit  → import from grid

def run_scf(pv, load, tariff, export):
    soc   = np.zeros(T+1)
    soc[0] = SOC_INIT_KWH
    p_ch  = np.zeros(T)   # kW into battery
    p_dis = np.zeros(T)   # kW out of battery
    p_imp = np.zeros(T)   # kW imported from grid
    p_exp = np.zeros(T)   # kW exported to grid

    for t in range(T):
        net = pv[t] - load[t]   # positive = surplus, negative = deficit

        if net >= 0:
            # Surplus: charge battery first
            headroom  = (SOC_MAX * BAT_CAP - soc[t]) / (ETA_CH * DT)
            ch        = min(net, BAT_MAX_CH, headroom)
            ch        = max(ch, 0.0)
            p_ch[t]   = ch
            surplus   = net - ch
            p_exp[t]  = surplus   # remainder exported

        else:
            # Deficit: discharge battery first
            deficit   = -net
            available = (soc[t] - SOC_MIN * BAT_CAP) * ETA_DIS / DT
            dis       = min(deficit, BAT_MAX_DIS, available)
            dis       = max(dis, 0.0)
            p_dis[t]  = dis
            shortfall = deficit - dis
            p_imp[t]  = shortfall   # remainder imported

        # SOC update
        soc[t+1] = soc[t] + (p_ch[t] * ETA_CH - p_dis[t] / ETA_DIS) * DT

    cost_import = np.sum(p_imp * tariff * DT)
    rev_export  = np.sum(p_exp * export  * DT)
    net_cost    = cost_import - rev_export

    return dict(soc=soc, p_ch=p_ch, p_dis=p_dis, p_imp=p_imp, p_exp=p_exp,
                cost_import=cost_import, rev_export=rev_export, net_cost=net_cost)

scf = run_scf(pv, load, tariff, export)
print("Policy 1 – Self-Consumption First (SCF)")
print(f"  Import cost : £{scf['cost_import']:.2f}")
print(f"  Export rev  : £{scf['rev_export']:.2f}")
print(f"  Net cost    : £{scf['net_cost']:.2f}")
print(f"  Final SOC   : {scf['soc'][-1]:.2f} kWh  (init = {SOC_INIT_KWH:.2f} kWh)")
print()

# ──────────────────────────────────────────────
# 4. POLICY 2 – TARIFF-AWARE LP OPTIMISATION
# ──────────────────────────────────────────────
# Decision variables x = [p_ch(0..T-1), p_dis(0..T-1), p_imp(0..T-1), p_exp(0..T-1)]
# length = 4T
#
# Objective: minimise  Σ (p_imp[t]*tariff[t] - p_exp[t]*export[t]) * DT
#
# Constraints:
#   Energy balance:  p_imp[t] + pv[t] + p_dis[t] = load[t] + p_ch[t] + p_exp[t]
#   SOC dynamics:    soc[t+1] = soc[t] + (p_ch[t]*eta_ch - p_dis[t]/eta_dis)*DT
#   SOC bounds:      SOC_MIN*CAP <= soc[t] <= SOC_MAX*CAP
#   Power bounds:    0 <= p_ch  <= BAT_MAX_CH
#                    0 <= p_dis <= BAT_MAX_DIS
#                    0 <= p_imp
#                    0 <= p_exp
#   End SOC:         soc[T] >= SOC_INIT_KWH   (terminal constraint)

def run_lp(pv, load, tariff, export):
    n  = T
    # Variable layout: [p_ch(n), p_dis(n), p_imp(n), p_exp(n)]
    I_CH  = slice(0,   n)
    I_DIS = slice(n,   2*n)
    I_IMP = slice(2*n, 3*n)
    I_EXP = slice(3*n, 4*n)
    nv = 4*n

    # Cost vector
    c = np.zeros(nv)
    c[I_IMP] =  tariff * DT
    c[I_EXP] = -export * DT

    # Bounds
    bounds = (
        [(0, BAT_MAX_CH)]  * n +   # p_ch
        [(0, BAT_MAX_DIS)] * n +   # p_dis
        [(0, None)]        * n +   # p_imp
        [(0, None)]        * n     # p_exp
    )

    # ── Equality constraints ──
    # 1. Energy balance at each timestep (n rows)
    #    p_imp[t] - p_ch[t] + p_dis[t] - p_exp[t] = load[t] - pv[t]
    A_eq = np.zeros((n, nv))
    for t in range(n):
        A_eq[t, n*0 + t] = -1   # -p_ch
        A_eq[t, n*1 + t] =  1   # +p_dis
        A_eq[t, n*2 + t] =  1   # +p_imp
        A_eq[t, n*3 + t] = -1   # -p_exp
    b_eq = load - pv

    # ── Inequality constraints (SOC bounds) ──
    # SOC[t] = SOC_INIT + Σ_{k<t} (p_ch[k]*eta_ch - p_dis[k]/eta_dis)*DT
    # SOC_MIN*CAP <= SOC[t] <= SOC_MAX*CAP  for t=1..T
    # Terminal: SOC[T] >= SOC_INIT_KWH
    #
    # Upper: Σ_{k<t} p_ch[k]*eta_ch*DT - Σ_{k<t} p_dis[k]/eta_dis*DT <= SOC_MAX*BAT_CAP - SOC_INIT_KWH
    # Lower: -Σ_{k<t} p_ch[k]*eta_ch*DT + Σ_{k<t} p_dis[k]/eta_dis*DT <= SOC_INIT_KWH - SOC_MIN*BAT_CAP
    # Terminal lower: -Σ_{k<T} p_ch[k]*eta_ch*DT + Σ_{k<T} p_dis[k]/eta_dis*DT <= SOC_INIT_KWH - SOC_INIT_KWH = 0

    rows_ub  = []
    b_ub_vec = []

    for t in range(1, n+1):
        # Upper SOC bound at time t
        row = np.zeros(nv)
        row[I_CH][:t]  =  ETA_CH * DT
        row[I_DIS][:t] = -DT / ETA_DIS
        rows_ub.append(row)
        b_ub_vec.append(SOC_MAX * BAT_CAP - SOC_INIT_KWH)

        # Lower SOC bound at time t
        row2 = np.zeros(nv)
        row2[I_CH][:t]  = -ETA_CH * DT
        row2[I_DIS][:t] =  DT / ETA_DIS
        rows_ub.append(row2)
        b_ub_vec.append(SOC_INIT_KWH - SOC_MIN * BAT_CAP)

    # Terminal SOC >= SOC_INIT (expressed as <=)
    row_term = np.zeros(nv)
    row_term[I_CH]  = -ETA_CH * DT
    row_term[I_DIS] =  DT / ETA_DIS
    rows_ub.append(row_term)
    b_ub_vec.append(0.0)

    A_ub = np.array(rows_ub)
    b_ub = np.array(b_ub_vec)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")

    x     = res.x
    p_ch  = x[I_CH]
    p_dis = x[I_DIS]
    p_imp = x[I_IMP]
    p_exp = x[I_EXP]

    # Reconstruct SOC
    soc = np.zeros(T+1)
    soc[0] = SOC_INIT_KWH
    for t in range(T):
        soc[t+1] = soc[t] + (p_ch[t]*ETA_CH - p_dis[t]/ETA_DIS)*DT

    cost_import = np.sum(p_imp * tariff * DT)
    rev_export  = np.sum(p_exp * export  * DT)
    net_cost    = cost_import - rev_export

    return dict(soc=soc, p_ch=p_ch, p_dis=p_dis, p_imp=p_imp, p_exp=p_exp,
                cost_import=cost_import, rev_export=rev_export, net_cost=net_cost)

print("Running LP optimisation (Policy 2)… ", end='', flush=True)
lp = run_lp(pv, load, tariff, export)
print("done.")
print("Policy 2 – Tariff-Aware LP Optimisation")
print(f"  Import cost : £{lp['cost_import']:.2f}")
print(f"  Export rev  : £{lp['rev_export']:.2f}")
print(f"  Net cost    : £{lp['net_cost']:.2f}")
print(f"  Final SOC   : {lp['soc'][-1]:.2f} kWh  (init = {SOC_INIT_KWH:.2f} kWh)")
print()

# ──────────────────────────────────────────────
# 5. EXTENSION – EV INTEGRATION (LP + EV)
# ──────────────────────────────────────────────
# EV added as a controllable load on top of the base LP.
# Additional variables: p_ev[t]  (kW charged to EV)
# New constraints:
#   a) p_ev[t] <= max_charge_kw[t]  (only when EV is plugged in)
#   b) p_ev[t] = 0 when EV not present
#   c) Σ_{t in window} p_ev[t] * DT >= required_energy  (energy requirement met)
#   d) Energy balance updated: load_eff[t] = load[t] + p_ev[t]

def map_ev_to_grid(ev_df, time_index):
    """Returns arrays: ev_present (bool), ev_max_power (kW), ev_required (kWh per event)."""
    ev_max_power = np.zeros(len(time_index))
    ev_window    = [[] for _ in range(len(time_index))]  # list of event IDs per slot

    t_arr = pd.Series(time_index)

    events = []
    for _, row in ev_df.iterrows():
        arr = row['arrival_time']
        dep = row['departure_time']
        req = row['required_energy_kwh']
        mcp = row['max_charge_power_kw']

        # Find timesteps within [arrival, departure)
        mask = (t_arr >= arr) & (t_arr < dep)
        slots = np.where(mask)[0]
        if len(slots) == 0:
            continue
        events.append({'slots': slots, 'req': req, 'mcp': mcp})
        for s in slots:
            ev_max_power[s] = mcp   # power limit when plugged in

    return ev_max_power, events

ev_max_power, ev_events = map_ev_to_grid(ev_df, time.values)

def run_lp_ev(pv, load, tariff, export, ev_max_power, ev_events):
    n  = T
    # Variables: [p_ch(n), p_dis(n), p_imp(n), p_exp(n), p_ev(n)]
    I_CH  = slice(0,   n)
    I_DIS = slice(n,   2*n)
    I_IMP = slice(2*n, 3*n)
    I_EXP = slice(3*n, 4*n)
    I_EV  = slice(4*n, 5*n)
    nv = 5*n

    # Cost: only import/export matter; p_ev is an inflexible electricity demand
    c = np.zeros(nv)
    c[I_IMP] =  tariff * DT
    c[I_EXP] = -export * DT
    # EV charging cost is paid via import tariff (already captured through energy balance)

    # Bounds
    bounds = (
        [(0, BAT_MAX_CH)]  * n +
        [(0, BAT_MAX_DIS)] * n +
        [(0, None)]        * n +
        [(0, None)]        * n +
        [(0, None)]        * n    # p_ev >= 0; upper bound set via inequality
    )

    # Energy balance: p_imp + pv + p_dis = load + p_ev + p_ch + p_exp
    A_eq = np.zeros((n, nv))
    for t in range(n):
        A_eq[t, 0*n+t] = -1  # -p_ch
        A_eq[t, 1*n+t] =  1  # +p_dis
        A_eq[t, 2*n+t] =  1  # +p_imp
        A_eq[t, 3*n+t] = -1  # -p_exp
        A_eq[t, 4*n+t] = -1  # -p_ev (demand side)
    b_eq = load - pv

    rows_ub  = []
    b_ub_vec = []

    # SOC bounds (same as before)
    for t in range(1, n+1):
        row = np.zeros(nv)
        row[I_CH][:t]  =  ETA_CH * DT
        row[I_DIS][:t] = -DT / ETA_DIS
        rows_ub.append(row); b_ub_vec.append(SOC_MAX * BAT_CAP - SOC_INIT_KWH)

        row2 = np.zeros(nv)
        row2[I_CH][:t]  = -ETA_CH * DT
        row2[I_DIS][:t] =  DT / ETA_DIS
        rows_ub.append(row2); b_ub_vec.append(SOC_INIT_KWH - SOC_MIN * BAT_CAP)

    # Terminal SOC
    row_term = np.zeros(nv)
    row_term[I_CH]  = -ETA_CH * DT
    row_term[I_DIS] =  DT / ETA_DIS
    rows_ub.append(row_term); b_ub_vec.append(0.0)

    # EV power limits: p_ev[t] <= ev_max_power[t]
    for t in range(n):
        row = np.zeros(nv)
        row[4*n+t] = 1.0
        rows_ub.append(row)
        b_ub_vec.append(ev_max_power[t])

    # EV energy requirements (per event): Σ p_ev[t]*DT >= req  → -Σ p_ev[t]*DT <= -req
    for ev in ev_events:
        row = np.zeros(nv)
        for s in ev['slots']:
            row[4*n+s] = -DT
        rows_ub.append(row)
        b_ub_vec.append(-ev['req'])

    A_ub = np.array(rows_ub)
    b_ub = np.array(b_ub_vec)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')

    if res.status != 0:
        raise RuntimeError(f"LP+EV failed: {res.message}")

    x     = res.x
    p_ch  = x[I_CH]
    p_dis = x[I_DIS]
    p_imp = x[I_IMP]
    p_exp = x[I_EXP]
    p_ev  = x[I_EV]

    soc = np.zeros(T+1)
    soc[0] = SOC_INIT_KWH
    for t in range(T):
        soc[t+1] = soc[t] + (p_ch[t]*ETA_CH - p_dis[t]/ETA_DIS)*DT

    cost_import = np.sum(p_imp * tariff * DT)
    rev_export  = np.sum(p_exp * export  * DT)
    net_cost    = cost_import - rev_export

    return dict(soc=soc, p_ch=p_ch, p_dis=p_dis, p_imp=p_imp, p_exp=p_exp, p_ev=p_ev,
                cost_import=cost_import, rev_export=rev_export, net_cost=net_cost)

print("Running LP+EV optimisation (Extension)… ", end='', flush=True)
lp_ev = run_lp_ev(pv, load, tariff, export, ev_max_power, ev_events)
print("done.")
print("Extension – LP + EV Integration")
print(f"  Import cost : £{lp_ev['cost_import']:.2f}")
print(f"  Export rev  : £{lp_ev['rev_export']:.2f}")
print(f"  Net cost    : £{lp_ev['net_cost']:.2f}")
print(f"  Total EV energy charged: {np.sum(lp_ev['p_ev']*DT):.1f} kWh")
print(f"  Final SOC   : {lp_ev['soc'][-1]:.2f} kWh  (init = {SOC_INIT_KWH:.2f} kWh)")
print()

# ──────────────────────────────────────────────
# 6. VERIFICATION
# ──────────────────────────────────────────────
TOL = 1e-3   # kWh tolerance for energy balance

def verify(result, label, pv, load, include_ev=False):
    print(f"── Verification: {label} ──")
    ok = True

    # 6a. Energy balance per timestep
    p_ev = result.get('p_ev', np.zeros(T))
    balance_error = np.abs(
        result['p_imp'] + pv + result['p_dis']
        - load - p_ev - result['p_ch'] - result['p_exp']
    )
    max_bal_err = balance_error.max()
    flag = "✓" if max_bal_err < TOL else "✗"
    print(f"  {flag} Max energy balance error : {max_bal_err:.2e} kW  (tol {TOL})")
    if max_bal_err >= TOL: ok = False

    # 6b. SOC bounds
    soc_viol = np.sum((result['soc'] < SOC_MIN*BAT_CAP - TOL) |
                      (result['soc'] > SOC_MAX*BAT_CAP + TOL))
    flag = "✓" if soc_viol == 0 else "✗"
    print(f"  {flag} SOC bound violations      : {soc_viol} timesteps")
    if soc_viol > 0: ok = False

    # 6c. Power bounds
    ch_viol  = np.sum(result['p_ch']  > BAT_MAX_CH  + TOL)
    dis_viol = np.sum(result['p_dis'] > BAT_MAX_DIS + TOL)
    neg_viol = np.sum(result['p_imp'] < -TOL) + np.sum(result['p_exp'] < -TOL)
    flag = "✓" if (ch_viol+dis_viol+neg_viol)==0 else "✗"
    print(f"  {flag} Power bound violations    : ch={ch_viol}, dis={dis_viol}, neg={neg_viol}")
    if (ch_viol+dis_viol+neg_viol) > 0: ok = False

    # 6d. SOC dynamics consistency
    soc_recon = np.zeros(T+1)
    soc_recon[0] = SOC_INIT_KWH
    for t in range(T):
        soc_recon[t+1] = soc_recon[t] + (result['p_ch'][t]*ETA_CH - result['p_dis'][t]/ETA_DIS)*DT
    soc_err = np.abs(result['soc'] - soc_recon).max()
    flag = "✓" if soc_err < TOL else "✗"
    print(f"  {flag} SOC dynamics error        : {soc_err:.2e} kWh")
    if soc_err >= TOL: ok = False

    # 6e. Terminal SOC
    terminal_ok = result['soc'][-1] >= SOC_INIT_KWH - TOL
    flag = "✓" if terminal_ok else "✗"
    print(f"  {flag} Terminal SOC >= SOC_init   : {result['soc'][-1]:.3f} >= {SOC_INIT_KWH:.3f} kWh")
    if not terminal_ok: ok = False

    # 6f. Total energy accounting (includes battery round-trip losses)
    # Conservation: PV + Import = Load + EV + Export + ΔSoC + BatteryLosses
    total_pv_gen   = np.sum(pv * DT)
    total_load_dem = np.sum(load * DT)
    total_ev_dem   = np.sum(p_ev * DT)
    total_import   = np.sum(result['p_imp'] * DT)
    total_export   = np.sum(result['p_exp'] * DT)
    bat_losses     = np.sum(result['p_ch']*(1-ETA_CH)*DT) + np.sum(result['p_dis']*(1/ETA_DIS-1)*DT)
    delta_soc      = result['soc'][-1] - result['soc'][0]
    system_balance = (total_pv_gen + total_import) - (total_load_dem + total_ev_dem + total_export + delta_soc + bat_losses)
    flag = "✓" if abs(system_balance) < TOL*T else "✗"
    print(f"  {flag} Global energy balance error: {system_balance:.4f} kWh  (bat losses={bat_losses:.2f} kWh)")
    print(f"     PV={total_pv_gen:.1f}, Imp={total_import:.1f} | Load={total_load_dem:.1f}, EV={total_ev_dem:.1f}, Exp={total_export:.1f}, ΔSoC={delta_soc:.2f} kWh")

    # 6g. EV energy requirements met
    if include_ev:
        ev_ok = True
        for i, ev in enumerate(ev_events):
            delivered = np.sum(result['p_ev'][ev['slots']] * DT)
            if delivered < ev['req'] - TOL:
                print(f"  ✗ EV event {i+1}: delivered {delivered:.2f} < required {ev['req']:.2f} kWh")
                ev_ok = False
        flag = "✓" if ev_ok else "✗"
        print(f"  {flag} All EV energy requirements met")

    print(f"  Overall: {'ALL CHECKS PASSED ✓' if ok else 'SOME CHECKS FAILED ✗'}")
    print()
    return ok

verify(scf,   "Policy 1 – SCF",          pv, load)
verify(lp,    "Policy 2 – LP",            pv, load)
verify(lp_ev, "Extension – LP + EV",      pv, load, include_ev=True)

# ──────────────────────────────────────────────
# 7. ENERGY & COST SUMMARY TABLE
# ──────────────────────────────────────────────
def summary_table(res, label, pv, load):
    p_ev = res.get('p_ev', np.zeros(T))
    return {
        'Policy'              : label,
        'PV Generated (kWh)'  : round(np.sum(pv*DT), 1),
        'Load Served (kWh)'   : round(np.sum(load*DT), 1),
        'EV Charged (kWh)'    : round(np.sum(p_ev*DT), 1),
        'Grid Import (kWh)'   : round(np.sum(res['p_imp']*DT), 1),
        'Grid Export (kWh)'   : round(np.sum(res['p_exp']*DT), 1),
        'Bat Charge (kWh)'    : round(np.sum(res['p_ch']*DT), 1),
        'Bat Discharge (kWh)' : round(np.sum(res['p_dis']*DT), 1),
        'Import Cost (£)'     : round(res['cost_import'], 2),
        'Export Revenue (£)'  : round(res['rev_export'], 2),
        'Net Cost (£)'        : round(res['net_cost'], 2),
        'Final SOC (kWh)'     : round(res['soc'][-1], 2),
    }

rows = [
    summary_table(scf,   "SCF",      pv, load),
    summary_table(lp,    "LP",       pv, load),
    summary_table(lp_ev, "LP+EV",    pv, load),
]
sumdf = pd.DataFrame(rows).set_index('Policy')
print("=" * 60)
print("ENERGY & COST SUMMARY")
print("=" * 60)
print(sumdf.T.to_string())
print()

# ──────────────────────────────────────────────
# 8. PLOTS
# ──────────────────────────────────────────────
COLORS = {
    'pv'    : '#F59E0B',
    'load'  : '#EF4444',
    'imp'   : '#3B82F6',
    'exp'   : '#10B981',
    'ch'    : '#8B5CF6',
    'dis'   : '#EC4899',
    'soc'   : '#0EA5E9',
    'tariff': '#6B7280',
    'ev'    : '#14B8A6',
}

# ── Plot 1: Overview – 3 days of PV, load, tariff ──
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
fig.suptitle('Figure 1 – Dataset Overview (First 3 Days)', fontsize=13, fontweight='bold')

idx3 = slice(0, 6*48)   # first 3 days (6 days = 288 slots for clear view; use 3 days = 144)
idx3 = slice(0, 144)
t3   = time.iloc[idx3]

axes[0].fill_between(t3, pv[idx3], alpha=0.7, color=COLORS['pv'], label='PV output')
axes[0].plot(t3, load[idx3], color=COLORS['load'], lw=1.5, label='Base load')
axes[0].set_ylabel('Power (kW)'); axes[0].legend(loc='upper right'); axes[0].grid(alpha=0.3)

axes[1].plot(t3, tariff[idx3]*100, color=COLORS['tariff'], lw=1.5, label='Import tariff')
axes[1].set_ylabel('Tariff (p/kWh)'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].fill_between(t3, ev_max_power[idx3], alpha=0.5, color=COLORS['ev'], label='EV plugged in (max power)')
axes[2].set_ylabel('Power (kW)'); axes[2].legend(); axes[2].grid(alpha=0.3)
axes[2].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig1_overview.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Plot 2: SOC comparison all 30 days ──
fig, ax = plt.subplots(figsize=(14, 4))
ax.set_title('Figure 2 – Battery SOC: All Policies (30 Days)', fontsize=13, fontweight='bold')
t_soc = list(time) + [time.iloc[-1] + pd.Timedelta('30min')]
ax.plot(t_soc, scf['soc'],   color=COLORS['imp'], lw=1.2, alpha=0.85, label='SCF')
ax.plot(t_soc, lp['soc'],    color=COLORS['ch'],  lw=1.2, alpha=0.85, label='LP')
ax.plot(t_soc, lp_ev['soc'], color=COLORS['ev'],  lw=1.2, alpha=0.85, label='LP+EV')
ax.axhline(SOC_INIT_KWH, color='gray', ls='--', lw=0.8, label=f'SOC_init = {SOC_INIT_KWH} kWh')
ax.axhline(BAT_CAP, color='red', ls=':', lw=0.8, label=f'SOC_max = {BAT_CAP} kWh')
ax.set_ylabel('SOC (kWh)'); ax.set_xlabel('Date'); ax.legend(); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig2_soc_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Plot 3: Dispatch detail – Policy 1 SCF (first 4 days) ──
def plot_dispatch(res, label, figname, fignum, include_ev=False):
    idx = slice(0, 192)   # 4 days
    t4  = time.iloc[idx]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.suptitle(f'Figure {fignum} – Dispatch Detail: {label} (Days 1–4)', fontsize=13, fontweight='bold')

    # Power flows
    ax = axes[0]
    ax.fill_between(t4,  res['p_imp'][idx], alpha=0.6, color=COLORS['imp'],  label='Grid import')
    ax.fill_between(t4, -res['p_exp'][idx], alpha=0.6, color=COLORS['exp'],  label='Grid export (−)')
    ax.fill_between(t4,  pv[idx],           alpha=0.5, color=COLORS['pv'],   label='PV')
    ax.plot(t4, load[idx], color=COLORS['load'], lw=1.5, label='Base load')
    if include_ev:
        ax.fill_between(t4, res['p_ev'][idx], alpha=0.5, color=COLORS['ev'], label='EV charging')
    ax.set_ylabel('Power (kW)'); ax.legend(loc='upper right', fontsize=8); ax.grid(alpha=0.3)

    # Battery
    ax = axes[1]
    ax.fill_between(t4,  res['p_ch'][idx],  alpha=0.6, color=COLORS['ch'],  label='Bat charge')
    ax.fill_between(t4, -res['p_dis'][idx], alpha=0.6, color=COLORS['dis'], label='Bat discharge (−)')
    ax.set_ylabel('Power (kW)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # SOC
    ax = axes[2]
    t_soc4 = list(t4) + [t4.iloc[-1] + pd.Timedelta('30min')]
    ax.plot(t_soc4, res['soc'][:193], color=COLORS['soc'], lw=2, label='SOC')
    ax.axhline(SOC_INIT_KWH, color='gray', ls='--', lw=0.8)
    ax.set_ylabel('SOC (kWh)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/{figname}', dpi=150, bbox_inches='tight')
    plt.close()

plot_dispatch(scf,   "SCF",    "fig3_dispatch_scf.png",   3)
plot_dispatch(lp,    "LP",     "fig4_dispatch_lp.png",    4)
plot_dispatch(lp_ev, "LP+EV",  "fig5_dispatch_lp_ev.png", 5, include_ev=True)

# ── Plot 4: Cost comparison bar chart ──
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle('Figure 6 – Cost & Energy Comparison', fontsize=13, fontweight='bold')

labels  = ['SCF', 'LP', 'LP+EV']
imports = [scf['cost_import'], lp['cost_import'], lp_ev['cost_import']]
exports = [scf['rev_export'],  lp['rev_export'],  lp_ev['rev_export']]
nets    = [scf['net_cost'],    lp['net_cost'],     lp_ev['net_cost']]

x = np.arange(3)
w = 0.25
axes[0].bar(x-w, imports, w, color=COLORS['imp'], label='Import cost')
axes[0].bar(x,   exports, w, color=COLORS['exp'], label='Export revenue')
axes[0].bar(x+w, nets,    w, color=COLORS['load'],label='Net cost')
axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
axes[0].set_ylabel('£'); axes[0].legend(); axes[0].grid(axis='y', alpha=0.3)
axes[0].set_title('Cost Breakdown')
for i,(im,ex,ne) in enumerate(zip(imports,exports,nets)):
    axes[0].text(i-w, im+0.5, f'£{im:.0f}', ha='center', fontsize=8)
    axes[0].text(i,   ex+0.5, f'£{ex:.0f}', ha='center', fontsize=8)
    axes[0].text(i+w, ne+0.5, f'£{ne:.0f}', ha='center', fontsize=8)

grid_imp = [np.sum(r['p_imp']*DT) for r in [scf, lp, lp_ev]]
grid_exp = [np.sum(r['p_exp']*DT) for r in [scf, lp, lp_ev]]
axes[1].bar(x-w/2, grid_imp, w, color=COLORS['imp'], label='Grid import (kWh)')
axes[1].bar(x+w/2, grid_exp, w, color=COLORS['exp'], label='Grid export (kWh)')
axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
axes[1].set_ylabel('kWh'); axes[1].legend(); axes[1].grid(axis='y', alpha=0.3)
axes[1].set_title('Energy Flows')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_cost_energy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Plot 5: Tariff vs LP dispatch heatmap (shows strategic behaviour) ──
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
fig.suptitle('Figure 7 – Tariff Pattern vs LP Charging Strategy (30 Days)', fontsize=13, fontweight='bold')

tariff_grid = tariff.reshape(30, 48) * 100   # p/kWh
ch_grid     = lp['p_ch'].reshape(30, 48)
dis_grid    = lp['p_dis'].reshape(30, 48)

im0 = axes[0].imshow(tariff_grid, aspect='auto', cmap='RdYlGn_r', interpolation='nearest')
axes[0].set_ylabel('Day'); axes[0].set_title('Import Tariff (p/kWh)')
plt.colorbar(im0, ax=axes[0])

net_bat = ch_grid - dis_grid
im1 = axes[1].imshow(net_bat, aspect='auto', cmap='coolwarm', interpolation='nearest',
                     vmin=-BAT_MAX_CH, vmax=BAT_MAX_CH)
axes[1].set_ylabel('Day'); axes[1].set_title('Net Battery Power (kW): Blue=charge, Red=discharge')
axes[1].set_xlabel('30-min slot of day (0 = midnight)')
plt.colorbar(im1, ax=axes[1])

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig7_tariff_vs_dispatch_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Plot 6: EV charging profile (first week) ──
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
fig.suptitle('Figure 8 – EV Charging Profile vs Tariff (Days 1–7)', fontsize=13, fontweight='bold')
idx7 = slice(0, 336)
t7   = time.iloc[idx7]

axes[0].plot(t7, tariff[idx7]*100, color=COLORS['tariff'], lw=1.5, label='Import tariff (p/kWh)')
axes[0].set_ylabel('p/kWh'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].fill_between(t7, ev_max_power[idx7], alpha=0.3, color=COLORS['ev'], label='EV availability window')
axes[1].fill_between(t7, lp_ev['p_ev'][idx7], alpha=0.7, color=COLORS['ev'], label='EV actual charging')
axes[1].set_ylabel('Power (kW)'); axes[1].legend(); axes[1].grid(alpha=0.3)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig8_ev_charging.png', dpi=150, bbox_inches='tight')
plt.close()

print("=" * 60)
print("ALL FIGURES SAVED TO:", OUT_DIR)
print("=" * 60)
figs = ['fig1_overview', 'fig2_soc_comparison', 'fig3_dispatch_scf',
        'fig4_dispatch_lp', 'fig5_dispatch_lp_ev', 'fig6_cost_energy_comparison',
        'fig7_tariff_vs_dispatch_heatmap', 'fig8_ev_charging']
for f in figs:
    print(f"  {f}.png")

# Save summary CSV
sumdf.to_csv(f'{OUT_DIR}/results_summary.csv')
print("\nSummary table saved: results_summary.csv")
