# -*- coding: utf-8 -*-

"""Simulate combustion of one oxide-coated aluminium particle.

Physical model
--------------
The particle consists of a liquid aluminium core and an alumina cap/shell in
an O2/N2 environment. At every time step the solver reconstructs particle
geometry from the two condensed-phase masses, evaluates surface mass
transport, and determines aluminium evaporation and alumina deposition fluxes.
The masses advance with the explicit midpoint Runge-Kutta method (RK2);
particle temperature is set by the Clausius-Clapeyron equilibrium iteration.

The fixed formulation uses:

* O2 as oxidizer and N2 as the inert balance gas;
* binary Al-N2 diffusivity evaluated at the particle temperature;
* surface gas density and far-field mixture heat capacity;
* a Clausius-Clapeyron equilibrium iteration for particle temperature; and
* oxide-cap geometry to reduce the uncovered area available for diffusion.

Surrogate correction
--------------------
Three fitted Gaussian-process-regression (GPR) pipelines correct the
analytical surface mass fluxes. One model applies to aluminium evaporation.
Two models apply to alumina deposition, with the deposition model selected by
the current aluminium-core radius. Each GPR receives the feature vector
``[Tg, P_atm, YO2, r_Al_um, Nu]`` in exactly that order.

Conventions and output
----------------------
Unless a comment explicitly states otherwise, calculations use SI units.
Positive evaporation/deposition flux magnitudes are converted to signed mass
rates when the condensed phases are updated: aluminium loss is negative and
alumina gain is positive. The run stops at complete aluminium burnout or a
numerical/physical termination condition and writes the terminal time to
``t_burning.csv``.

Edit the configuration values near the top of this file to define a case.
The three ``.joblib`` files and ``compact_gpr.py`` must remain beside this script.
"""

import csv
import math
from pathlib import Path

import numpy as np
from numba import njit

from compact_gpr import load_gpr_payload


SCRIPT_DIR = Path(__file__).resolve().parent
ATM = 101_325.0


pi = math.pi

# ==================================================
# Initialization for single particle model
# ==================================================  
# User-facing case definition. Temperatures, pressure, composition, time-step
# size, and initial core/shell diameters are specified here. Derived mixture
# properties and initial masses are calculated later rather than entered.
# ------------------------------------------------------------
# Particle & environment
# ------------------------------------------------------------
atm      = ATM         # Atmospheric pressure [Pa]
Tp       = 2450        # Initial particle temperature [K]
Tg       = 300.0       # Constant far-field gas temperature [K]
Tbp_Al   = 2743.0      # Normal boiling point of aluminium [K]
Pambient = 1 * atm     # Constant ambient pressure [Pa]
R        = 8.314       # Universal gas constant [J/(mol·K)]
# ------------------------------------------------------------
# Far-field composition
# ------------------------------------------------------------
YO2    = 0.233  # Mass fraction of O2 in the far-field
YN2    = 1 - YO2  # Mass fraction of N2 in the far-field
mw = {
    'O2':   32.0,      # Molecular mass of O2 [g/mol]
    'N2':   28.0,      # Molecular mass of N2 [g/mol]
}
Y = {
    'O2':  YO2,   # Mass fraction of O2 in the far-field
    'N2':  YN2,   # Mass fraction of N2 in the far-field
} 
# ------------------------------------------------------------
# Time integration parameters
# ------------------------------------------------------------
dt = 1.0e-5             # Fixed RK2 time-step size [s]
max_steps = 10000000    # Safety limit on the number of RK2 steps
print_interval = 10  # Print one diagnostic line every N completed steps
EPS = 1e-16             # Denominator/comparison guard; it is not a model parameter


# ------------------------------------------------------------
# Molecular/physical constants
# ------------------------------------------------------------
MwAl        = 26.98        # Molar mass of Al [g/mol]
MwAl2O3     = 101.96       # Molar mass of Al2O3 [g/mol]
MwO2        = 32.0         # Molar mass of O2 [g/mol]
MwN2        = 28.0         # Molar mass of N2 [g/mol]

rho_Alumina_l = 3056.0 - 0.97 * (Tp - 2327.0)  # Initial liquid-alumina density [kg/m³]
rho_Al_l = 3226.0 - 0.604 * Tp                 # Initial liquid-Al density [kg/m³]
Lv          = 10870000     # Latent heat of vaporization for Al [J/kg]

YAlg        = 0.0          # Far-field mass fraction of Al(g)
YAl2O3g     = 0.0          # Far-field mass fraction of Al2O3(g)

# ------------------------------------------------------------
# Geometry: Al core + oxide shell
# ------------------------------------------------------------
d_core  = 50.000e-6       # Al core diameter [m]
d_total = 50.008e-6       # total particle diameter [m]

if not 0.0 <= YO2 <= 1.0:
    raise ValueError(f"YO2 must lie in [0, 1]; received {YO2}.")
if d_core <= 0.0 or d_total <= d_core:
    raise ValueError("The particle needs a positive core and oxide-shell thickness.")
if max_steps <= 0 or print_interval <= 0:
    raise ValueError("max_steps and print_interval must both be positive integers.")

Y = {
    'O2':  YO2,   # Mass fraction of O2 in the far-field
    'N2':  YN2,   # Mass fraction of N2 in the far-field
} 
sY = sum(Y.values())   # Compute the total mass fraction by summing all species in the far-field
if abs(sY - 1.0) > 1e-12:
    raise ValueError(f"Mass fractions do not sum to 1.0 (got {sY:.12f})")  # Raise an error if mass conservation is violated beyond numerical tolerance


Mmix_inf_gmol = 1.0 / sum((Yk / mw[k]) for k, Yk in Y.items() if Yk > 0.0) # Compute the average molar mass of the far-field gas mixture [g/mol]
                                                                           # Formula: 1 / sum(Y_k / M_k), where Y_k is mass fraction and M_k is molar mass
Rhomix = Pambient / (R * Tg) * (Mmix_inf_gmol * 1e-3) # Compute the far-field gas density [kg/m^3] using the ideal gas law:
                                                      # ρ = P / (R * T) * M_mix (converted to kg/mol by multiplying with 1e-3)


# ------------------------------------------------------------
# Oxide-cap geometry
# ------------------------------------------------------------
# Two cap descriptions are present in this solver:
#
# 1. Spherical volume-closure model -- ``calc_oxidecapcoverage``
#    This compact geometric model represents the aluminium core and oxide as
#    intersecting spherical surfaces. Given oxide volume V_ox, core radius R_Al,
#    and an oxide-radius estimate, a scalar Newton iteration solves the volume
#    constraint for the oxide radius R_ox. It returns only the covered fraction
#
#        zeta = 0.5 * (1 - R_Al / sqrt(R_Al**2 + R_ox**2)).
#
#    Temperature, surface tensions, and interfacial free energy do not enter
#    this model. In the time loop it supplies the initial/fallback zeta value.
#
# 2. Gallier interfacial-energy model -- ``calc_oxidecapcoverage_new``
#    This model uses the current Al and Al2O3 masses, temperature-dependent
#    liquid densities, and the Al, Al2O3, and Al/Al2O3 surface tensions. The
#    tension triangle determines equilibrium interface angles. A restarted
#    Newton solve then enforces the Al/oxide volume ratio and returns the
#    contact angle, updated core diameter, exposed/interface areas, and zeta.
#    It also evaluates two diagnostic energy states:
#
#        Free_energy        = sigma_Al*S_Al + sigma_ox*S_ox
#                             + sigma_AlOx*S_AlOx
#        Covered_cap_energy = sigma_AlOx*S_AlOx_covered
#                             + sigma_ox*S_ox_covered
#
#    Their difference is stored for analysis; it does not switch the solution
#    between the two energy states. With this flag enabled, Gallier outputs
#    replace the spherical-model zeta and provide S_Al, which is subsequently
#    used to convert GPR surface fluxes [kg/(m²*s)] into mass rates [kg/s].
#
# Keep this True for the present solver: the downstream GPR correction uses
# the exposed aluminium area S_Al returned by the Gallier calculation.
useoxidecapgalliermodel = True

Sh=Nu                     = 2             # Sherwood and Nusselt numbers (use constant Nusselt numbers)
# ===========================================================================

# The analytical mass flux is corrected by pretrained GPR models. Paths are
# resolved relative to this source file, so execution does not depend on the
# caller's working directory. Each joblib payload is a dictionary containing
# its fitted scikit-learn pipeline under the key ``"pipeline"``.
# Compact payloads rebuild their Cholesky factor when loaded.
GPR_MODEL_PATH_EVAP = SCRIPT_DIR / "gpr_mdot_prime_prime_evap_model_single.joblib"
GPR_MODEL_PATH_DEP_SMALL = SCRIPT_DIR / "gpr_mdot_prime_prime_dep_model_s.joblib"
GPR_MODEL_PATH_DEP_BIG = SCRIPT_DIR / "gpr_mdot_prime_prime_dep_model_b.joblib"

R_SWITCH_UM = 3.0  # Use the small-radius deposition GPR below this Al radius [µm]

gpr_payload_evap = load_gpr_payload(GPR_MODEL_PATH_EVAP)
gpr_payload_dep_s = load_gpr_payload(GPR_MODEL_PATH_DEP_SMALL)
gpr_payload_dep_b = load_gpr_payload(GPR_MODEL_PATH_DEP_BIG)

def _features_from_state(
    gas_temperature: float,
    ambient_pressure: float,
    oxygen_mass_fraction: float,
    core_diameter: float,
    nusselt_number: float,
) -> np.ndarray:
    """Build the one-row feature matrix expected by a fitted GPR pipeline.

    Parameters are supplied internally in solver units. This helper converts
    pressure from pascals to atmospheres and core diameter to radius in
    micrometres. The resulting shape is ``(1, 5)`` and the immutable training
    order is ``[Tg_K, P_atm, YO2, r_Al_um, Nu]``.

    Returns
    -------
    numpy.ndarray
        Floating-point feature matrix suitable for ``pipeline.predict``.
    """
    return np.array(
        [[
            gas_temperature,
            ambient_pressure / ATM,
            oxygen_mass_fraction,
            0.5 * core_diameter * 1.0e6,
            nusselt_number,
        ]],
        dtype=float,
    )


# ===========================================================================
# Helpers for transport (diffusivity),
# thermochemistry (Cp/dH, conductivity mixing),
# and geometry (oxide-cap coverage β) used throughout the particle model.
# ===========================================================================
def diff_coeff(T, species1, species2, P):
    """Return the Chapman-Enskog binary diffusion coefficient [m²/s].

    Parameters
    ----------
    T : float
        Temperature at which diffusion is evaluated [K].
    species1, species2 : str
        Keys in the local Lennard-Jones property table.
    P : float
        Absolute pressure [Pa].

    Notes
    -----
    The correlation evaluates the reduced temperature, collision integral,
    mixed collision diameter, and effective pair molar mass. Lennard-Jones
    well depths are expressed as ``epsilon/k_B`` [K], diameters in angstrom,
    and molar masses in g/mol. The numerical prefactor is consistent with
    those units and returns ``D_12`` in m²/s.
    # Neufeld, P. D., Janzen, A. R., and Aziz, R. A. (1972). Empirical Equations to Calculate 16 of the Transport Collision Integrals Ω(l, s)* 
    # for the Lennard–Jones (12–6) Potential. The Journal of Chemical Physics, 57(3), 1100–1102. DOI 10.1063/1.1678363
    # Svehla, R. A. (1962). Estimated Viscosities and Thermal Conductivities of Gases at High Temperatures. NASA Technical Report R-132, 
    # Lewis Research Center, Cleveland, Ohio. NASA Technical Reports Server
    """
    # Species transport properties for diffusivity:
    #   eps (ε)  → LJ well depth (ε/kB) in [K]
    #   sigma (σ) → collision diameter in [Å]
    #   Mw   → molar mass in [g/mol]
    # Used by diff_coeff to form T* (= T/√(ε1ε2)), Ω(T*), σ12, and √Mw12 for D_12(T,P).
    props = {
        'Al':  dict(eps=2750.0, sigma=2.655, Mw=26.98),
        'O2':  dict(eps=106.7, sigma=3.467,  Mw=32.0),
        'N2':  dict(eps=71.4,  sigma=3.798,  Mw=28.0),
    }
    s1, s2 = props[species1], props[species2] 
    # Look up transport properties (ε, σ, Mw) for the two selected species

    Tstar   = T / math.sqrt(s1['eps'] * s2['eps'])
    # T* (= T/√(ε1ε2))
    # T   : temperature [K]
    # ε1, ε2 : Lennard–Jones potential well depths [K]
    # √(ε1ε2): geometric mean of the two ε values
    # T*  : reduced temperature (dimensionless), used in collision integral Ω

    omegad  = (1.06036 / (Tstar ** 0.15610)
               + 0.19300 / math.exp(0.47635 * Tstar)
               + 1.03587 / math.exp(1.52996 * Tstar)
               + 1.76474 / math.exp(3.89411 * Tstar))
    # Ω(T*) = 1.06036 / (T*^0.15610)
    #          + 0.19300 * exp(-0.47635 T*)
    #          + 1.03587 * exp(-1.52996 T*)
    #          + 1.76474 * exp(-3.89411 T*)
    # Ω(T*) — dimensionless collision integral for Lennard–Jones

    sigma12 = 0.5 * (s1['sigma'] + s2['sigma'])
    # σ12 = (σ1 + σ2)/2
    # the cross-collision diameter between unlike molecules is taken
    # as the arithmetic mean of their Lennard–Jones diameters.

    Mw12    = 2.0 / (1.0/s1['Mw'] + 1.0/s2['Mw'])
    # Mw12: effective molar mass for binary pair [g/mol]
    # Mw12 = 2*M1*M2 / (M1+M2), equivalent to 2 / (1/M1 + 1/M2)

    diff    = (0.0266 * (T ** 1.5)) / (P * math.sqrt(Mw12) * (sigma12 ** 2) * omegad)
    # D12 = (0.0266 * T^(3/2)) / ( P * sqrt(Mw12) * σ12^2 * Ω(T*) )

    return diff

def calc_oxidecapcoverage(V_mox: float, R1: float, R0: float,
                          tol: float = 1.0e-12, max_iter: int = 100):
    """Solve the spherical-cap geometry for oxide coverage ``zeta``.

    Newton iteration determines the oxide radius from oxide volume ``V_mox``
    [m³], aluminium radius ``R1`` [m], and initial radius estimate ``R0`` [m].
    Iteration stops when the normalized volume residual is below ``tol`` or
    ``max_iter`` is reached. The returned dimensionless area fraction is
    ``0.5 * (1 - R1 / sqrt(R1² + R2²))``.
    """

    pi = math.pi
    R2 = float(R0)

    def eval_state(R2_val: float):
        d  = math.sqrt(R1**2 + R2_val**2)
        d1 = (R1**2) / d
        d2 = (R2_val**2) / d
        f  = (4.0 * R2_val**3
              - ((R1 - d1)**2) * (2.0*R1 + d1)
              - ((R2_val - d2)**2) * (2.0*R2_val + d2)
              - 3.0 * V_mox / pi)
        return d, d1, d2, f
    
    d, d1, d2, f = eval_state(R2)
    denom = (3.0 * V_mox / pi)
    if abs(denom) < 1e-300:
        denom = 1e-300
    frac = abs(f) / abs(denom)

    iters = 0
    while (frac > tol) and (iters < max_iter):
        iters += 1

        R2_prev = R2
        dd1_dR2 = (R1**2) * ((-0.5) / (d**3)) * (2.0 * R2)
        dd2_dR2 = (2.0 * R2) / d + (R2**2) * ((-0.5) / (d**3)) * (2.0 * R2)

        term1 = 12.0 * (R2**2)
        term2 = (2.0 * (R1 - d1) * (0.0 - dd1_dR2) * (2.0*R1 + d1)
                 + ((R1 - d1)**2) * (0.0 + dd1_dR2))
        term3 = (2.0 * (R2 - d2) * (1.0 - dd2_dR2) * (2.0*R2 + d2)
                 + ((R2 - d2)**2) * (2.0 + dd2_dR2))
        df_dR2 = term1 - term2 - term3

        if abs(df_dR2) < 1e-30:
            break

        R2 = R2_prev - f / df_dR2

        d, d1, d2, f = eval_state(R2)
        frac = abs(f) / abs(denom)

    zeta = 0.5 * (1.0 - R1 / d)

    return zeta


@njit(fastmath=True, cache=True)
def calc_oxidecapcoverage_new(T, mox, mal, theta0, d_Al,tol=None,
                              max_newton=int(1e6), max_restarts=350):
    """Solve Gallier's three-interface oxide-cap equilibrium geometry.

    ``T`` sets the phase densities, while ``mox`` and ``mal`` define the oxide
    and aluminium volumes. ``theta0`` and ``d_Al`` initialize the nonlinear
    geometry solve. The Newton iterations enforce volume compatibility for
    the three spherical interfaces; restart logic protects against invalid
    trial geometry or a singular Jacobian.

    The returned tuple contains the free and covered-cap energies, exposed Al
    and oxide areas, Al/oxide interface areas for both candidates, updated Al
    diameter, contact angle, and oxide coverage ``zeta``. The caller records
    the energy difference as a diagnostic; the current implementation does
    not use it to select a different geometry. Numba JIT compilation is used
    because this solve is repeated at both RK2 stages.
    """


    # Temperature-dependent liquid densities [kg/m³] and fixed interface
    # tensions [N/m]. The three tensions define the equilibrium tension
    # triangle and therefore theta1, theta2, and delta below.
    rhoal = 3226.0 - 0.604 * T
    rhoox = 3056.0 - 0.97 * (T - 2327.0)

    sigmaal   = 0.580
    sigmaox   = 0.618
    sigmaalox = 0.496

    Vox  = mox / rhoox
    Val  = mal / rhoal
    frac = Vox / Val

    # -------- angles theta1, theta2, delta (with robust denom) --------
    def inv(x, eps=1e-20):
        ax = abs(x)
        if ax < eps:
            return math.copysign(1.0/eps, x if x != 0.0 else 1.0)
        return 1.0/x

    denom1 = 2.0 * sigmaalox * sigmaal
    denom2 = 2.0 * sigmaalox * sigmaox
    arg1 = (sigmaox**2 - sigmaalox**2 - sigmaal**2) * inv(denom1)
    arg2 = (sigmaal**2 - sigmaalox**2 - sigmaox**2) * inv(denom2)

    # clamp to [-1,1] then convert to degrees
    if arg1 < -1.0: arg1 = -1.0
    elif arg1 > 1.0: arg1 = 1.0
    if arg2 < -1.0: arg2 = -1.0
    elif arg2 > 1.0: arg2 = 1.0

    theta1 = math.degrees(math.acos(arg1))
    theta2 = math.degrees(math.acos(arg2))
    delta  = theta1 + theta2 - 180.0

    # -------- tolerance (compute once) --------
    if tol is None:
        s = mox + mal
        fmox = mox / s if s != 0.0 else 1.0
        if   fmox < 0.9:      tol_used = 1e-3
        elif fmox < 0.99:     tol_used = 1e-2
        elif fmox < 0.999:    tol_used = 1e-1
        elif fmox < 0.9999:   tol_used = 1.0
        elif fmox < 0.99999:  tol_used = 10.0
        elif fmox < 0.999999: tol_used = 100.0
        else:                 tol_used = 1000.0
    else:
        tol_used = float(tol)

    deg2rad = math.pi/180.0

    # -------- restart loop --------
    counter0 = 0
    setflag = 0
    delta_theta0 = 1.0
    theta = 0.0

    # locals to be returned
    alpha = 0.0
    falpha = 0.0

    while setflag == 0:
        if counter0 > 0:
            theta = theta + counter0 * delta_theta0
            if (theta < 0.0) or (theta > 1e4) or math.isnan(theta):
                theta = theta0 + (counter0 + 1) * delta_theta0
            theta = abs(theta)
            theta -= int(theta / 360.0) * 360.0
            if theta > 180.0:
                theta = 360.0 - theta
        else:
            theta = float(theta0)

        # --- pack as radians once ---
        alpha = 90.0 - theta
        a  = alpha * deg2rad
        t1 = (theta1 - alpha) * deg2rad
        ad = (alpha - delta) * deg2rad

        ca,  sa  = math.cos(a),  math.sin(a)
        ct1, st1 = math.cos(t1), math.sin(t1)
        cad, sad = math.cos(ad), math.sin(ad)

        ca2  = ca*ca;   ca3  = ca2*ca
        ct12 = ct1*ct1; ct13 = ct12*ct1
        cad2 = cad*cad; cad3 = cad2*cad

        f0 = ca3
        f1 = (1.0 + sa)*(1.0 + sa)
        f2 = 2.0 - sa
        f3 = ct13
        f4 = cad3
        f5 = 2.0 + st1
        f6 = (1.0 - st1)*(1.0 - st1)
        f7 = (1.0 - sad)*(1.0 - sad)
        f8 = 2.0 + sad

        inv_f3 = inv(f3)
        inv_f4 = inv(f4)

        num   = (f0*inv_f4)*f7*f8 + (f0*inv_f3)*f5*f6
        denom = f1*f2 - (f0*inv_f3)*f5*f6
        inv_den = inv(denom)
        falpha = num*inv_den - frac
        if math.isnan(falpha):
            falpha = float('inf')

        # ---- Newton iterations ----
        counter = 0
        while (abs(falpha) > tol_used) and (counter < max_newton):
            counter += 1

            # derivatives (degree algebra, but using the cached sin/cos)
            df0 = 3.0*ca2*(-sa)
            df1 = 2.0*(1.0 + sa)*ca
            df2 = -ca
            df3 = 3.0*ct12*(-st1)*(-1.0)
            df4 = 3.0*cad2*(-sad)*( 1.0)
            df5 =  ct1*(-1.0)
            df6 = 2.0*(1.0 - st1)*(-ct1)*(-1.0)
            df7 = -2.0*(1.0 - sad)*( cad)*( 1.0)
            df8 =  cad

            inv_f3_2 = inv_f3*inv_f3
            inv_f4_2 = inv_f4*inv_f4

            dnum = (df0*inv_f4)*f7*f8 + (f0*inv_f4)*df7*f8 + (f0*inv_f4)*f7*df8 \
                   - f0*f7*f8*(df4*inv_f4_2) \
                   + (df0*inv_f3)*f5*f6 + (f0*inv_f3)*df5*f6 + (f0*inv_f3)*f5*df6 \
                   - f0*f5*f6*(df3*inv_f3_2)

            dden = df1*f2 + f1*df2 - (
                    (df0*inv_f3)*f5*f6 + (f0*inv_f3)*df5*f6 + (f0*inv_f3)*f5*df6
                    - f0*f5*f6*(df3*inv_f3_2)
                  )

            # df/dalpha = dnum/den - num/den^2 * dden
            df_da = dnum*inv_den - num*(inv_den*inv_den)*dden
            df_dt = -df_da * deg2rad  # d(alpha)/d(theta) = -1

            theta -= falpha / (df_dt if abs(df_dt) > 1e-30 else math.copysign(1e-30, df_dt))
            if math.isnan(theta):
                theta = theta0 + (counter0 + 1) * delta_theta0

            # renormalize theta
            theta = abs(theta)
            theta -= int(theta / 360.0) * 360.0

            # refresh cached trig at new theta (avoid sind/cosd)
            alpha = 90.0 - theta
            a  = alpha * deg2rad
            t1 = (theta1 - alpha) * deg2rad
            ad = (alpha - delta) * deg2rad

            ca,  sa  = math.cos(a),  math.sin(a)
            ct1, st1 = math.cos(t1), math.sin(t1)
            cad, sad = math.cos(ad), math.sin(ad)

            ca2  = ca*ca;   ca3  = ca2*ca
            ct12 = ct1*ct1; ct13 = ct12*ct1
            cad2 = cad*cad; cad3 = cad2*cad

            f0 = ca3
            f1 = (1.0 + sa)*(1.0 + sa)
            f2 = 2.0 - sa
            f3 = ct13
            f4 = cad3
            f5 = 2.0 + st1
            f6 = (1.0 - st1)*(1.0 - st1)
            f7 = (1.0 - sad)*(1.0 - sad)
            f8 = 2.0 + sad

            inv_f3 = inv(f3)
            inv_f4 = inv(f4)
            num    = (f0*inv_f4)*f7*f8 + (f0*inv_f3)*f5*f6
            denom  = f1*f2 - (f0*inv_f3)*f5*f6
            inv_den = inv(denom)
            falpha = num*inv_den - frac
            if math.isnan(falpha):
                falpha = float('inf') 

        # restart decision
        if counter < max_newton:
            setflag = 1
        elif counter0 >= max_restarts:
            setflag = 3
        else:
            setflag = 0

        counter0 += 1
    R_Al = ((Val*3/pi)/(denom))**(1/3)
    d_Al = 2*R_Al

    R_Ox = (R_Al*ca)/cad
    R_Al_Ox = (R_Al*ca)/ct1
    S_Al = (2*pi*R_Al**2*(1+sa))
    S_Ox = (2*pi*R_Ox**2*(1-sad))
    S_Al_Ox = (2*pi*R_Al_Ox**2*(1-st1))
    Free_energy = sigmaal*S_Al+ sigmaox*S_Ox+sigmaalox*S_Al_Ox
    R_Al_covered = ((3*mal)/(4*pi*rhoal))**(1/3)
    R_Ox_covered = ((3*(mal/rhoal+mox/rhoox))/(4*pi))**(1/3)
    S_Al_Ox_covered = 4*pi*R_Al_covered**2
    S_Ox_covered = 4*pi*R_Ox_covered**2
    Covered_cap_energy = sigmaalox*S_Al_Ox_covered+sigmaox*S_Ox_covered
    
    # coverage
    zeta = 0.5 * (1.0 - math.sin(alpha * deg2rad))
    
    return Free_energy, Covered_cap_energy, S_Al, S_Ox, S_Al_Ox, S_Al_Ox_covered, S_Ox_covered, d_Al, theta, zeta

def comp_Cp_dH(temp: float, species: str):
    """Evaluate mass-specific heat capacity and enthalpy for one species.

    Parameters
    ----------
    temp : float
        Evaluation temperature [K].
    species : {"Al", "Al2O3", "O2", "N2"}
        Species whose polynomial correlation is evaluated.

    Returns
    -------
    Cp : float
        Constant-pressure specific heat [J/(kg·K)].
    dH : float
        Specific enthalpy relative to the correlation reference [J/kg].

    Notes
    -----
    Each temperature interval uses a separate polynomial. The independent
    variable is ``T = temp / 1000``. Molar polynomial results are converted to
    mass-specific quantities using the selected species molar mass.
    """

    T = temp / 1000.0  

    sp = species.strip()
    
    if sp == 'Al':
        Mw = 26.98
        if temp <= 933.0:
            Cp = 28.092 + (-5.414849)*T + 8.560423*T**2 + 3.42737*T**3 + (-0.277375)/T**2
            dH = (28.092*T + (-5.414849/2.0)*T**2 + (8.560423/3.0)*T**3
                  + (3.42737/4.0)*T**4 - (-0.277375)/T + (-9.147187))
        elif temp < 2790.0:
            Cp = 31.75104 + (3.935826e-8)*T + (-1.786515e-8)*T**2 + 2.694171e-9*T**3 + (5.480037e-9)/T**2
            dH = (31.75104*T + (3.935826e-8/2.0)*T**2 + (-1.786515e-8/3.0)*T**3
                  + (2.694171e-9/4.0)*T**4 - (5.480037e-9)/T + (-0.945684) - (10.56201))
        else:
            Cp = 20.37692 + (0.660817)*T + (-0.313631)*T**2 + 0.045106*T**3 + (0.078173)/T**2
            dH = (20.37692*T + (0.660817/2.0)*T**2 + (-0.313631/3.0)*T**3
                  + (0.045106/4.0)*T**4 - (0.078173)/T + (323.8575) - (329.6992))
        Cp *= 1000.0 / Mw
        dH *= 1.0e6 / Mw
        return Cp, dH

    elif sp == 'Al2O3':
        Mw = 101.96
        if temp < 2327.0:
            Cp = 102.429 + (38.7498)*T + (-15.9109)*T**2 + 2.628181*T**3 + (-3.007551)/T**2
            dH = (102.429*T + (38.7498/2.0)*T**2 + (-15.9109/3.0)*T**3
                  + (2.628181/4.0)*T**4 - (-3.007551)/T + (-1717.93) - (-1675.69))
        else:
            Cp = 192.4640 + (9.519856e-8)*T + (-2.858928e-8)*T**2 + 2.929147e-9*T**3 + (5.599405e-8)/T**2
            dH = (192.4640*T + (9.519856e-8/2.0)*T**2 + (-2.858928e-8/3.0)*T**3
                  + (2.929147e-9/4.0)*T**4 - (5.599405e-8)/T + (-1757.711) - (-1620.568))
        Cp *= 1000.0 / Mw
        dH *= 1.0e6 / Mw
        return Cp, dH

    elif sp == 'O2':
        Mw = 32.0
        if temp < 700.0:
            Cp = 31.32234 + (-20.23531)*T + (57.86644)*T**2 + (-36.50624)*T**3 + (-0.007374)/T**2
            dH = (31.32234*T + (-20.23531/2.0)*T**2 + (57.86644/3.0)*T**3
                  + (-36.50624/4.0)*T**4 - (-0.007374)/T + (-8.903471))
        elif temp < 2000.0:
            Cp = 30.03235 + (8.772972)*T + (-3.988133)*T**2 + 0.788313*T**3 + (-0.741599)/T**2
            dH = (30.03235*T + (8.772972/2.0)*T**2 + (-3.988133/3.0)*T**3
                  + (0.788313/4.0)*T**4 - (-0.741599)/T + (-11.32468))
        else:
            Cp = 20.91111 + (10.72071)*T + (-2.020498)*T**2 + 0.146449*T**3 + (9.245722)/T**2
            dH = (20.91111*T + (10.72071/2.0)*T**2 + (-2.020498/3.0)*T**3
                  + (0.146449/4.0)*T**4 - (9.245722)/T + (5.337651))
        Cp *= 1000.0 / Mw
        dH *= 1.0e6 / Mw
        return Cp, dH

    elif sp == 'N2':
        Mw = 28.0
        if temp < 500.0:
            Cp = 28.98641 + (-1.853978)*T + (-9.647459)*T**2 + (16.63537)*T**3 + (0.000117)/T**2
            dH = (28.98641*T + (-1.853978/2.0)*T**2 + (-9.647459/3.0)*T**3
                  + (16.63537/4.0)*T**4 - (0.000117)/T + (-8.671914))
        elif temp < 2000.0:
            Cp = 19.50583 + (19.88705)*T + (-8.598535)*T**2 + 1.369784*T**3 + (0.527601)/T**2
            dH = (19.50583*T + (19.88705/2.0)*T**2 + (-8.598535/3.0)*T**3
                  + (1.369784/4.0)*T**4 - (0.527601)/T + (-4.935202))
        else:
            Cp = 35.51872 + (1.128728)*T + (-0.196103)*T**2 + 0.014662*T**3 + (-4.553760)/T**2
            dH = (35.51872*T + (1.128728/2.0)*T**2 + (-0.196103/3.0)*T**3
                  + (0.014662/4.0)*T**4 - (-4.553760)/T + (-18.97091))
        Cp *= 1000.0 / Mw
        dH *= 1.0e6 / Mw
        return Cp, dH

    else:
        raise ValueError(f"Unknown species '{species}'.")


def comp_lambda_gasmix(
    T: float,
    X_O2: float,
    X_N2: float,
    X_Al: float,
) -> float:
    """Return O2/N2/Al gas-mixture thermal conductivity [W/(m·K)].

    ``T`` is temperature [K], and ``X_O2``, ``X_N2``, and ``X_Al`` are mole
    fractions. Individual conductivities are obtained from temperature
    correlations with separate coefficients below and above 1000 K. They are
    combined with

    ``lambda_mix = 0.5 * (sum(X_i*K_i) + 1/sum(X_i/K_i))``.

    The caller is responsible for supplying a physically consistent set of
    mole fractions.
    """

    logT = math.log(T)

    if T < 1000.0:
        K_O2  = math.exp((0.81595343)*logT + (-0.34366856e02/T) + (0.22785080e04/T**2) + (0.10050999e01)) * 1.0e-4
        K_N2  = math.exp((0.94306384)*logT + (0.12279898e03/T) + (-0.11839435e05/T**2) + (-0.106668773)) * 1.0e-4
        K_Al  = math.exp((0.10752525e01)*logT + (0.19888814e03/T) + (-0.12116940e05/T**2) + (-0.20074452e01)) * 1.0e-4
    else:
        K_O2  = math.exp((0.80805788)*logT + (0.11982181e03/T)  + (-0.47335931e05/T**2) + (0.95189193)) * 1.0e-4
        K_N2  = math.exp((0.65147781)*logT + (-0.15059801e03/T) + (-0.13746760e05/T**2) + (0.21801632e01)) * 1.0e-4
        K_Al  = math.exp((0.71350537)*logT + (-0.11856885e04/T) + (0.54275195e06/T**2) + (0.13274647e01)) * 1.0e-4

    partial_sum1 = X_O2*K_O2 + X_N2*K_N2 + X_Al*K_Al
    partial_sum2 = X_O2/K_O2 + X_N2/K_N2 + X_Al/K_Al

    lamda = 0.5 * (partial_sum1 + 1.0 / partial_sum2)


    return lamda


def thermpropavg(
    Cp_Al, Cp_O2, Cp_In,
    avgYAl_s_, avgYox_s_, avgYI_s_,
    Mmix_s, rhomix_s, CPG, KG, Rhomix,
    Tp, comp_lambda_gasmix
):
    """Return gas properties at the particle surface.

    The three ``Cp`` inputs are mass-specific heat capacities [J/(kg·K)]; the
    three ``avgY*_s_`` inputs are the corresponding surface mass fractions.
    ``Mmix_s`` [g/mol] converts those mass fractions to mole fractions for the
    conductivity mixing rule. ``rhomix_s`` is the surface density [kg/m³].

    Before a valid surface composition exists, the far-field values ``CPG``,
    ``KG``, and ``Rhomix`` are used. They also serve as safeguards if a
    calculated surface property is non-positive. The returned tuple is
    ``(lambda_surf, Rhogas_surf, CP_surf)`` in SI units.
    """

    have_surface = (avgYox_s_ > 0.0) or (avgYAl_s_ > 0.0)

    if have_surface:
        CP_surf = Cp_Al*avgYAl_s_ + Cp_O2*avgYox_s_ + Cp_In*avgYI_s_
        if comp_lambda_gasmix:
            lambda_surf = comp_lambda_gasmix(
                Tp,
                avgYox_s_*Mmix_s/MwO2,  # X_O2
                avgYI_s_*Mmix_s/MwN2,   # X_N2
                avgYAl_s_*Mmix_s/MwAl,  # X_Al
            )
        else:
            lambda_surf = KG
        Rhogas_surf = rhomix_s  
    else:
        CP_surf = CPG
        lambda_surf = KG
        Rhogas_surf = Rhomix

    if CP_surf <= 0.0:      CP_surf = CPG
    if lambda_surf <= 0.0:  lambda_surf = KG
    if Rhogas_surf <= 0.0:  Rhogas_surf = Rhomix

    return lambda_surf, Rhogas_surf, CP_surf


def compute_Dij(Tp: float, Pambient: float) -> float:
    """Return binary Al-N2 diffusivity at surface conditions [m²/s].

    ``Tp`` is the particle/surface temperature [K] and ``Pambient`` is the
    absolute ambient pressure [Pa]. Keeping the species pair here guarantees
    consistent Al-N2 transport at every full-step and midpoint evaluation.
    """
    return diff_coeff(Tp, "Al", "N2", Pambient)


# ====================================================================================================
# Initialization for calculation
# ====================================================================================================
# ------------------------------------------------------------
# Particle geometry and mass initialization
# ------------------------------------------------------------
d_p  = d_total   # Particle total diameter d_p = d_total [m]
d_Al = d_core    # Aluminum core diameter d_Al = d_core [m]

V_core  = pi/6.0 * d_core**3   # Core volume: V_core = (π/6) · d_core³
V_total = pi/6.0 * d_total**3  # Total particle volume: V_total = (π/6) · d_total³

m_Al  = rho_Al_l  * V_core     # Aluminum mass: m_Al = ρ_Al(l) · V_core
m_Al2O3    = rho_Alumina_l * (V_total - V_core)  # Alumina mass: m_Al2O3 = ρ_Al2O3 · (V_total − V_core)
initial_m_Al = m_Al
initial_m_Al2O3 = m_Al2O3
# ------------------------------------------------------------
# Full-burnout criterion
# ------------------------------------------------------------
# The former evaporation-efficiency factor was always 1, so its equivalent
# residual-aluminum threshold is fixed at zero.
m_Al_threshold = 0.0
# ------------------------------------------------------------
# Far-field mixture heat capacity (CPG)
# ------------------------------------------------------------
#   Cp_i [J/(kg·K)]  = specific heat capacity at constant pressure
#   dH_i [J/kg]      = specific enthalpy relative to reference state
Cp_O2,   dH_O2   = comp_Cp_dH(Tg, 'O2')    
Cp_N2,   dH_N2   = comp_Cp_dH(Tg, 'N2')
Cp_Al,   dH_Al   = comp_Cp_dH(Tg, 'Al')
Cp_Al2O3,dH_Al2O3= comp_Cp_dH(Tg, 'Al2O3')
# --- Compute far-field mixture heat capacity (CPG) ---
# CPG = Σ Yi · Cp_i
# where Yi = mass fraction of species i in the gas mixture
CPG = YO2*Cp_O2 + YN2*Cp_N2

# ------------------------------------------------------------
# Far-field mixture thermal conductivity (KG)
# ------------------------------------------------------------
# --- Convert mass fractions (Yi) to mole fractions (Xi) ---
# Formula:
#   Xi = (Yi / Mwi) * Mmix
# where:
#   Yi   = mass fraction of species i
#   Mwi  = molar mass of species i [g/mol]
#   Mmix = mixture molar mass [g/mol]
# This ensures Σ Xi = 1 (mole-fraction normalization).
X_O2  = (Y['O2']  / mw['O2'])  * Mmix_inf_gmol
X_N2  = (Y['N2']  / mw['N2'])  * Mmix_inf_gmol
X_Al  = 0.0   # no aluminum vapor in the far-field mixture
# --- Compute mixture thermal conductivity (KG) ---
# KG = λ_mix(Tg, {Xi})
# Using comp_lambda_gasmix(Tg, X_O2, X_N2, X_Al)
KG = comp_lambda_gasmix(Tg, X_O2, X_N2, X_Al)
# ------------------------------------------------------------
# Time march to burnout 
# ------------------------------------------------------------
t = 0.0              # Simulation time [s], initialized at zero  
burnout_time = None  # Time when aluminum core is fully consumed
conv_time    = None  # Time when numerical convergence is reached  
conv_reason  = None  # Reason indicating why the simulation converged 

# ------------------------------------------------------------
# Initialization of ṁ, histories, and surface mixing state variables
# ------------------------------------------------------------
mdot_Al      = 0.0   # Mass flux of aluminum core [kg/s]

# Diagnostic histories. They do not feed back into the solution; they retain
# accepted states and oxide-cap geometry for later analysis.
time_hist = []                # Accepted-state time [s]
mAl_hist = []                 # Aluminium-core mass [kg]
mAl2O3_hist = []              # Condensed alumina mass [kg]
dAl_hist = []                 # Aluminium-core diameter [m]
mdot_Al_hist = []             # Corrected aluminium mass rate [kg/s]
mdot_Al2O3_hist = []          # Corrected alumina mass rate [kg/s]
Vox_hist = []                 # Oxide-cap volume [m³]
zeta_hist = []                # Oxide surface coverage fraction [-]
FreeE_hist = []               # Three-interface free energy [J]
CoveredE_hist = []            # Covered-cap candidate energy [J]
Sal_hist = []                 # Exposed aluminium area [m²]
Sox_hist = []                 # Exposed oxide area [m²]
Sal_ox_hist = []              # Al/oxide interface area [m²]
Sal_ox_covered_hist = []      # Covered Al/oxide interface area [m²]
Sox_covered_hist = []         # Covered oxide area [m²]
energy_difference_hist = []   # Difference between cap-energy candidates [J]

zeta = 0.0        # Oxide cap coverage fraction (0 = none, 1 = full coverage)
rhomix_s = Rhomix # Surface gas mixture density [kg/m³]
Mmix_s   = Mmix_inf_gmol # Surface mixture molar mass [g/mol]

avgYAl_s_ = 0.0   # Average surface mass fraction of Al
avgYox_s_ = 0.0   # Average surface mass fraction of oxidizer 
avgYI_s_  = max(0.0, 1.0 - avgYox_s_)  # Average surface mass fraction of inert gas

# ========================================================================
# Main time-stepping loop: single-particle combustion mass/energy update 
# ========================================================================
# One iteration performs the following operations:
#   1. Reconstruct full-step particle geometry and surface composition.
#   2. Evaluate surface properties, thermochemistry, and Al-N2 diffusion.
#   3. Solve oxide-cap geometry and analytical evaporation/deposition fluxes.
#   4. Subtract the relevant GPR correction from each analytical flux.
#   5. Form an RK2 half-step state using the resulting full-step slopes.
#   6. Re-evaluate the complete physical/GPR model at that midpoint.
#   7. Advance the state with midpoint slopes and test termination criteria.
#
for istep in range(max_steps):
    # ------------------------------------------------------------
    # N2 is the only inert gas.
    # ------------------------------------------------------------
    Mwis = MwN2
    Cp_In, dH_In = comp_Cp_dH(Tp, 'N2')

    # ========================================================================
    # Oxygen as the oxidizer
    # ========================================================================
    Mwoxs         = 32.0     # molar mass of O2 [g/mol]

    # Surface thermophysical properties.
    Cp_O2,   dH_O2   = comp_Cp_dH(Tp, 'O2')
    Cp_N2,   dH_N2   = comp_Cp_dH(Tp, 'N2')
    Cp_Al,   dH_Al   = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3,dH_Al2O3= comp_Cp_dH(Tp, 'Al2O3')

    lambda_avg, Rhogas_avg, CP_avg = thermpropavg(
        Cp_Al, Cp_O2, Cp_In,
        avgYAl_s_, avgYox_s_, avgYI_s_,
        Mmix_s, rhomix_s, CPG, KG, Rhomix,
        Tp, comp_lambda_gasmix
    )

    # ------------------------------------------------------------------------
    #  Local mixture molecular mass and density near the particle surface 
    # ------------------------------------------------------------------------
    if (avgYox_s_ > 0.0) or (avgYAl_s_ > 0.0):
        Yinert_prev = max(0.0, 1.0 - avgYAl_s_ - avgYox_s_)
        Mmix_s = 1.0 / (
            (avgYAl_s_ / MwAl) +
            (avgYox_s_ / Mwoxs) +
            (Yinert_prev / Mwis)
        )  # g/mol
        rhomix_s = Pambient / (Tp * R) * (Mmix_s * 0.001)  # kg/m^3


    # ------------------------------------------------------------------------
    # Thermophysical property evaluation 
    # ------------------------------------------------------------------------
    # Cp_i, dH_i = comp_Cp_dH(Tp, species)   → specific heat capacity [J/(kg·K)] and enthalpy increment [J/kg] for each species
    Cp_O2,   dH_O2   = comp_Cp_dH(Tp, 'O2')
    Cp_N2,   dH_N2   = comp_Cp_dH(Tp, 'N2')
    Cp_Al,   dH_Al   = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3,dH_Al2O3= comp_Cp_dH(Tp, 'Al2O3')

    lambda_avg, Rhogas_avg, CP_avg = thermpropavg(
    Cp_Al, Cp_O2, Cp_In,
    avgYAl_s_, avgYox_s_, avgYI_s_,
    Mmix_s, rhomix_s, CPG, KG, Rhomix,
    Tp, comp_lambda_gasmix  
    )
    # lambda_avg, Rhogas_avg, CP_avg         → effective thermal conductivity [W/(m·K)], gas density [kg/m³], and heat capacity [J/(kg·K)]

    # ------------------------------------------------------------------------
    # Reaction enthalpy calculation
    # ------------------------------------------------------------------------
    #   Hf_i  → standard enthalpy of formation [J/kg] for Al, O2, and Al2O3
    #   h_O2  = (1.89·Hf_Al2O3 − 1.0·Hf_Al − 0.89·Hf_O2) 
    #         + (1.89·dH_Al2O3 − 1.0·dH_Al − 0.89·dH_O2)
    #         → effective enthalpy change [J/kg] for the O2 branch reaction
    Hf_Al   = 0.0
    Hf_O2   = 0.0
    Hf_Al2O3=  -1.5894e7
    h_O2  = (1.89*Hf_Al2O3 - 1.0*Hf_Al - 0.89*Hf_O2)  

    # ====================================================================================
    # OXIDE CAP FORMATION AND VAPOR-PHASE COMBUSTION
    # ====================================================================================

    # First obtain the spherical volume-closure estimate. When the Gallier
    # model is active, the call below replaces this estimate with its
    # interfacial-equilibrium coverage and consistently updates d_Al and S_Al.
    zeta = calc_oxidecapcoverage(
        m_Al2O3 / rho_Alumina_l,  # Current condensed oxide volume [m³]
        d_Al / 2.0,               # Current aluminium-core radius [m]
        d_p / 2.0,                # Initial oxide-radius estimate [m]
    )
    if useoxidecapgalliermodel:
        atemp = Tp
        btemp = m_Al2O3
        ctemp = m_Al
        guessTheta = 90.0 
        tol        = 1e-4
        Free_energy, Covered_cap_energy, S_Al, S_Ox, S_Al_Ox, S_Al_Ox_covered, S_Ox_covered, d_Al, theta, zeta = \
            calc_oxidecapcoverage_new(atemp, btemp, ctemp, guessTheta, d_Al, tol)
        energy_difference = Covered_cap_energy - Free_energy
        Vox = m_Al2O3 / rho_Alumina_l   # oxide cap volume [m^3]
        Val = m_Al / rho_Al_l
        Oxide_cap_volume = Vox/(Val+Vox) 
        Vox_hist.append(Oxide_cap_volume)
        zeta_hist.append(zeta)
        FreeE_hist.append(Free_energy)
        CoveredE_hist.append(Covered_cap_energy)
        Sal_hist.append(S_Al)
        Sox_hist.append(S_Ox)
        Sal_ox_hist.append(S_Al_Ox)
        Sal_ox_covered_hist.append(S_Al_Ox_covered)
        Sox_covered_hist.append(S_Ox_covered)
        energy_difference_hist.append(energy_difference)

    Cp_gs = CPG                             #   bulk gas specific heat [J/(kg·K)]

    # ------------------------------------------------------------------------
    # Enthalpy adjustments for phase change of Al 
    # ------------------------------------------------------------------------
    Hf_Al_vap = 1.222e7  # J/kg
    h_O2 -= Hf_Al_vap

    # *** METHOD ***
    Ts = Tp

    # ------------------------------------
    # Diffusion flame model parameters
    # ------------------------------------
    # Using auxiliary variables:
    #   atemp = ξ = Cp_gs · (Tg − Ts) − (YO2/νO2)·h_O2
    #   btemp = δ term: far-field vapor contribution (depends on YAl2O3g, YAlg)
    #   ctemp = c term: O2/Al balance (YO2/νO2 − YAl,g)
    #   dtemp = γ modifier: oxide surface effect
    #
    # From theory:
    #   f = ((c − δ)·Lv) / [ ξ(1 − γ) − (c − δ)·Lv ]   
    #   YAl,surf = [ ξ(1 + fγ) − Lv·δ(1 + f) ] / [ ξ + Lv(1 + f) ]   
    #
    # In code:
    #   denom_f = atemp·(1 − dtemp) − (ctemp − btemp)·Lv
    #   f       = ((ctemp − btemp)·Lv) / denom_f
    #   denom_YAl = atemp + Lv·(1 + f)
    #   YAl     = (atemp·(1 + f·dtemp) − Lv·btemp·(1 + f)) / denom_YAl
    btemp = YAl2O3g / (-1.89) - YAlg
    dtemp = 1.0 - 1.0 / 1.89
    atemp = Cp_gs * (Tg - Ts) - (YO2 / 0.89) * h_O2
    ctemp = (YO2 / 0.89) - YAlg
    denom_f = atemp * (1.0 - dtemp) - (ctemp - btemp) * Lv
    f = ((ctemp - btemp) * Lv) / denom_f if abs(denom_f) > 1e-30 else 0.0
    denom_YAl = atemp + Lv * (1.0 + f)
    YAl = (atemp * (1.0 + f * dtemp) - Lv * btemp * (1.0 + f)) / denom_YAl if abs(denom_YAl) > 1e-30 else 0.0
    if YN2 == 0.0:
        YAl = 1.0
    YIs = max(1.0 - YAl, 0.0)


    # ------------------------------------
    # Dimensionless parameter B:
    # ------------------------------------
    #   B = ξ / [ Lv · (1 + f) ]
    #
    # where:
    #   ξ  ≡ atemp = Cp_gs·(Tg − Ts) − (YO2/νO2)·h_O2
    #   Lv = latent heat of vaporization [J/kg]
    #   f  = correction factor (couples oxidizer balance and phase change)
    B = atemp / (Lv * (1.0 + f)) 

    Yoxs = 0.0

    # ------------------------------------------------------
    # Clausius–Clapeyron relation for Al vapor pressure 
    # ------------------------------------------------------
    #   Xfs        = surface mole fraction of Al
    #   PAl_vap    = Xfs · P_amb / 101325     
    #
    #   From Clausius–Clapeyron:
    #       1/Tp = 1/Tbp_Al − (R/ΔHvap) · ln(PAl_vap)
    #   Tp = [ 1/Tbp_Al − (R/ΔHvap)·ln(PAl_vap) ]⁻¹
    #
    #   where:
    #       Tbp_Al   = boiling temperature of Al [K]
    #       ΔHvap    = latent heat of vaporization (≈ 293.4 kJ/mol here)
    #       R        = universal gas constant [8.314 J/(mol·K)]
    Xfs = min(YAl * Mmix_s / MwAl, 1.0)
    PAl_vap = Xfs * Pambient / 101325.0  # atm
    Tp_Claussius = (1.0 / Tbp_Al - math.log(PAl_vap) * (8.314 / 293.4e3)) ** (-1.0)

    Dij = compute_Dij(Tp, Pambient)

    # *** METHOD ***


    # ------------------------------------------------------
    # Diffusion mass transfer rates 
    # ------------------------------------------------------
    #   mdot_Al_evap = (1 + f) · π · (1 − β) · d_Al · ρ_gas,avg · D_ij · Sh · ln(1 + B)
    #             total Al mass flux due to diffusion [kg/s]
    #
    #   m_dep  = f · π · (1 − β) · d_Al · ρ_gas,avg · D_ij · Sh · ln(1 + B)
    #             deposited Al2O3 mass flux (condensation/deposition term) [kg/s]
    #
    # where:
    #   f      = correction factor from energy balance (Eq. 3)
    #   β      = oxide cap coverage fraction (0–1)
    #   d_Al   = Al core diameter [m]
    #   ρ_gas  = average gas density [kg/m³]
    #   D_ij   = binary diffusion coefficient [m²/s]
    #   Sh     = Sherwood number (dimensionless)
    #   B      = dimensionless energy balance parameter
    mdot_Al_evap = (1.0 + f) * math.pi * (1.0 - zeta) * d_Al * Rhogas_avg * Dij * Sh * math.log(1.0 + B)
    if (mdot_Al_evap <= 0.0 + EPS) or ((1.0 + B) <= 0.0 + EPS):
        conv_time = t
        conv_reason = "non-positive evaporation or Spalding logarithm"
        break  

    # ------------------------------------------------------
    # Species heat capacities
    # ------------------------------------------------------
    #   Cp_Al, dH_Al         = comp_Cp_dH(Tp, 'Al')       # Cp [J/(kg·K)], sensible enthalpy increment h(Tp)−h(Tref) [J/kg]
    #   Cp_Al2O3, dH_Al2O3   = comp_Cp_dH(Tp, 'Al2O3')    # same for Al2O3
    Cp_Al, dH_Al = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3, dH_Al2O3 = comp_Cp_dH(Tp, 'Al2O3')


    # *** METHOD ***
    Tpdot = (Tp_Claussius-Tp)/dt    # ------------------------------------------------------
                                    # Time derivative of particle temperature 
                                    # ------------------------------------------------------
                                    #   Ṫ_p = (T_p,Clausius − T_p) / Δt
                                    #
                                    #   where:
                                    #     T_p,Clausius = equilibrium temperature from Clausius–Clapeyron relation [K]
                                    #     T_p          = current particle temperature [K]
                                    #     Δt           = time step [s]
                                    #
                                    #   Interpretation: drives Tp toward its Clausius–Clapeyron equilibrium value over one Δt.
    if dt <= 0:
        Tpdot = 0.0


    avgYAl_s_= YAl                                 # surface mass fraction of Al
    avgYox_s_= Yoxs                                # surface mass fraction of oxidizer
    avgYI_s_= YIs                                  # surface mass fraction of inert gas
    mdot_prime_prime_Al_evap =  (1.0 + f) * Rhogas_avg * Dij * Sh * math.log(1.0 + B)/ d_Al
    mdot_prime_prime_Al2O3_dep = f * Rhogas_avg * Dij * Sh * math.log(1.0 + B)/d_Al
    time_hist.append(t)
    mAl_hist.append(m_Al)
    mAl2O3_hist.append(m_Al2O3)
    dAl_hist.append(d_Al)
    # ------------------------------------------------------------------
    # GPR correction of the full-step analytical surface mass fluxes
    # ------------------------------------------------------------------
    # The pipelines include their own input and target scalers. The code passes
    # physical features; no manual normalization must be added here.
    #
    # The stored prediction is subtracted from the analytical flux:
    #   corrected_flux = analytical_flux - GPR_prediction.
    # Aluminium evaporation is a loss, hence the leading minus sign when its
    # corrected positive flux is converted to mdot_Al. Alumina deposition is a
    # gain and therefore retains a positive sign. Multiplication by exposed
    # aluminium area S_Al converts kg/(m²·s) to kg/s.
    X_gpr_evap = _features_from_state(Tg, Pambient, YO2, d_Al, Nu)
    _r_um = 0.5 * d_Al * 1e6  # Current Al-core radius [µm]
    reg = (gpr_payload_evap)["pipeline"]
    mdot_prime_prime_pred_model_evap = float(reg.predict(X_gpr_evap)[0]) 
    truth_mdot_prime_prime_Al_evap = mdot_prime_prime_Al_evap - mdot_prime_prime_pred_model_evap
    mdot_Al = - truth_mdot_prime_prime_Al_evap * S_Al
    mdot_Al_hist.append(mdot_Al)

    X_gpr_dep = _features_from_state(Tg, Pambient, YO2, d_Al, Nu)
    # Small- and large-radius deposition regimes were fitted independently.
    # The strict comparison means r == R_SWITCH_UM uses the large-radius model.
    reg = (gpr_payload_dep_s if (_r_um < R_SWITCH_UM) else gpr_payload_dep_b)["pipeline"]   
    mdot_prime_prime_pred_model_dep = float(reg.predict(X_gpr_dep)[0]) 
    truth_mdot_prime_prime_Al2O3_dep = mdot_prime_prime_Al2O3_dep - mdot_prime_prime_pred_model_dep
    mdot_Al2O3 = truth_mdot_prime_prime_Al2O3_dep * S_Al
    mdot_Al2O3_hist.append(mdot_Al2O3)

    remaining = m_Al - m_Al_threshold
    # Case 1: already at/below threshold now
    if remaining <= 0.0:
        burnout_time = t
        m_Al = m_Al_threshold
        time_hist.append(burnout_time)
        mAl_hist.append(m_Al_threshold)
        mAl2O3_hist.append(m_Al2O3)
        conv_time = burnout_time
        conv_reason = "efficiency threshold"
        break

    # Case 2: this step would cross the threshold — do a linear-in-time estimate
    if mdot_Al < 0.0:
        delta_this_step = (-mdot_Al) * dt  # potential Al mass loss this step
        if delta_this_step >= remaining:   # crossing happens within this dt
            burnout_time = t + remaining / (-mdot_Al)
            m_Al = m_Al_threshold
            time_hist.append(burnout_time)
            mAl_hist.append(m_Al_threshold)
            mAl2O3_hist.append(m_Al2O3)
            conv_time = burnout_time
            conv_reason = "efficiency threshold (within step)"
            break
    if zeta > 0.99:
        conv_time = t
        conv_reason = "99% oxide-cap coverage"
        print("99% oxide cap coverage reached - stopping loop.")
        break  

    if istep % print_interval == 0:
            print(f"Step {istep:7d} | Time = {t:.6e} s | m_Al = {m_Al:.6e} kg | d_Al = {d_Al:.6e} | evap_mass_flux = {truth_mdot_prime_prime_Al_evap:.6e} | dep_mass_flux = {truth_mdot_prime_prime_Al2O3_dep:.6e} | Temperature = {Tp}")
    # ==========================================================================
    # RK2 midpoint predictor (Runge–Kutta 2nd order) 
    # ==========================================================================
    # Principle:
    #   We want to integrate ODEs of the form dy/dt = f(t, y).
    #
    # Step 1 (k1): compute slope at the current state:
    #       k1 = f(t, y_n)
    #
    # Step 2 (midpoint predictor): estimate state at half-step:
    #       y_mid = y_n + (Δt/2) · k1
    #
    # Step 3 (k2): evaluate slope at the midpoint:
    #       k2 = f(t + Δt/2, y_mid)
    #
    # Step 4 (update): advance to next state using k2:
    #       y_{n+1} = y_n + Δt · k2
    #
    # In this code:
    #   m_Al_mid    = m_Al    + ½·Δt·ṁ_Al
    #   m_Al2O3_mid = m_Al2O3 + ½·Δt·ṁ_Al2O3
    #   T_p,mid     = T_p     + ½·Δt·Ṫ_p
    # These mid values are then used to recompute rates at the midpoint (k2).
    # --------------------------------------------------------------------------------------------
    # Relax the temperature toward its Clausius-Clapeyron equilibrium before
    # evaluating the midpoint mass-transfer rates.
    max_iter_step = 3
    tol_Tdot = 1.0e-10   
    n_iter0 = 0
    avgYox_s_ = 0
    avgYAl_s_ = 0
    rhomix_s = Rhomix # Surface gas mixture density [kg/m³]
    Mmix_s   = Mmix_inf_gmol # Surface mixture molar mass [g/mol]
    while True:
        Ts = Tp
        if (avgYox_s_ > 0.0) or (avgYAl_s_ > 0.0):
            Yinert_prev = max(0.0, 1.0 - avgYAl_s_ - avgYox_s_)
            Mmix_s = 1.0 / (
                (avgYAl_s_ / MwAl) +
                (avgYox_s_ / Mwoxs) +
                (Yinert_prev / Mwis)
            )  # g/mol
            rhomix_s = Pambient / (Tp * R) * (Mmix_s * 0.001)  # kg/m^3
        Cp_O2,   dH_O2   = comp_Cp_dH(Ts, 'O2')
        Cp_N2,   dH_N2   = comp_Cp_dH(Ts, 'N2')
        Cp_Al,   dH_Al   = comp_Cp_dH(Ts, 'Al')
        Cp_Al2O3,dH_Al2O3= comp_Cp_dH(Ts, 'Al2O3')
        Hf_Al   = 0.0
        Hf_O2   = 0.0
        Hf_Al2O3= -1.5894e7
        h_O2  = (1.89*Hf_Al2O3 - 1.0*Hf_Al - 0.89*Hf_O2) 
        Hf_Al_vap = 1.222e7  # J/kg
        h_O2 -= Hf_Al_vap

        btemp = YAl2O3g / (-1.89) - YAlg
        dtemp = 1.0 - 1.0 / 1.89
        atemp = Cp_gs * (Tg - Ts) - (YO2 / 0.89) * h_O2
        ctemp = (YO2 / 0.89) - YAlg
        denom_f = atemp * (1.0 - dtemp) - (ctemp - btemp) * Lv
        f = ((ctemp - btemp) * Lv) / denom_f if abs(denom_f) > 1e-30 else 0.0
        denom_YAl = atemp + Lv * (1.0 + f)
        YAl = (atemp * (1.0 + f * dtemp) - Lv * btemp * (1.0 + f)) / denom_YAl if abs(denom_YAl) > 1e-30 else 0.0
        if YN2 == 0.0:
            YAl = 1.0
        Xfs = min(max(YAl * Mmix_s / MwAl, 1.0e-12), 1.0)
        PAl_vap_atm = Xfs * Pambient / 101325.0
        Tp_cl_now = (1.0 / Tbp_Al - math.log(PAl_vap_atm) * (8.314 / 293.4e3)) ** (-1.0)
        k1 = (Tp_cl_now - Tp) / max(dt, 1e-30)
        avgYAl_s_= YAl
        Tp_mid0 = Tp + 0.5 * dt * k1
        Ts = Tp_mid0
        if (avgYox_s_ > 0.0) or (avgYAl_s_ > 0.0):
            Yinert_prev = max(0.0, 1.0 - avgYAl_s_ - avgYox_s_)
            Mmix_s = 1.0 / (
                (avgYAl_s_ / MwAl) +
                (avgYox_s_ / Mwoxs) +
                (Yinert_prev / Mwis)
            )  # g/mol
            rhomix_s = Pambient / (Tp * R) * (Mmix_s * 0.001)  # kg/m^3
        Cp_O2,   dH_O2   = comp_Cp_dH(Ts, 'O2')
        Cp_N2,   dH_N2   = comp_Cp_dH(Ts, 'N2')
        Cp_Al,   dH_Al   = comp_Cp_dH(Ts, 'Al')
        Cp_Al2O3,dH_Al2O3= comp_Cp_dH(Ts, 'Al2O3')
        Hf_Al   = 0.0
        Hf_O2   = 0.0
        Hf_Al2O3= -1.5894e7
        h_O2  = (1.89*Hf_Al2O3 - 1.0*Hf_Al - 0.89*Hf_O2)  
        Hf_Al_vap = 1.222e7  # J/kg
        h_O2 -= Hf_Al_vap
        btemp_mid0 = YAl2O3g / (-1.89) - YAlg
        dtemp_mid0 = 1.0 - 1.0 / 1.89
        atemp_mid0 = Cp_gs * (Tg - Ts) - (YO2 / 0.89) * h_O2
        ctemp_mid0 = (YO2 / 0.89) - YAlg
        denom_f_mid0 = atemp_mid0 * (1.0 - dtemp_mid0) - (ctemp_mid0 - btemp_mid0) * Lv
        f_mid0 = ((ctemp_mid0 - btemp_mid0) * Lv) / denom_f_mid0 if abs(denom_f_mid0) > 1e-30 else 0.0
        denom_YAl_mid0 = atemp_mid0 + Lv * (1.0 + f_mid0)
        YAl_mid0 = (atemp_mid0 * (1.0 + f_mid0 * dtemp_mid0) - Lv * btemp_mid0 * (1.0 + f_mid0)) / denom_YAl_mid0 \
                if abs(denom_YAl_mid0) > 1e-30 else 0.0
        if YN2 == 0.0:
            YAl_mid0 = 1.0
        Xfs_mid0 = min(max(YAl_mid0 * Mmix_s / MwAl, 1.0e-12), 1.0)
        PAl_vap_atm_mid0 = Xfs_mid0 * Pambient / 101325.0
        Tp_cl_mid0 = (1.0 / Tbp_Al - math.log(PAl_vap_atm_mid0) * (8.314 / 293.4e3)) ** (-1.0)

        Tpdot_mid0 = (Tp_cl_mid0 - Tp_mid0) / max(dt, 1e-30)
        

        if abs(Tpdot_mid0) <= tol_Tdot:
            Tp = Tp_cl_mid0
            Tpdot = 0.0
            break

        Tp = Tp + dt * Tpdot_mid0
        
        n_iter0 += 1
        if n_iter0 >= max_iter_step:

            Tp = Tp_cl_mid0
            Tpdot = 0.0
            break
    # --- end of step0 equilibration ---
    rho_Alumina_l = 3056.0 - 0.97 * (Tp - 2327.0)
    m_Al_mid    = m_Al    + 0.5*dt*mdot_Al
    m_Al2O3_mid = m_Al2O3 + 0.5*dt*mdot_Al2O3

    V_core_mid = max(m_Al_mid, 0.0) / rho_Al_l
    d_Al_mid   = (6.0 * V_core_mid / pi) ** (1.0/3.0)

    V_ox_mid   = max(m_Al2O3, 0.0) / rho_Alumina_l
    V_tot_mid  = V_core_mid + V_ox_mid
    d_p_mid    = (6.0 * V_tot_mid / pi) ** (1.0/3.0)

    Cp_In_mid, dH_In_mid = comp_Cp_dH(Tp, "N2")

    Cp_O2_mid,   dH_O2_mid   = comp_Cp_dH(Tp, 'O2')
    Cp_N2_mid,   dH_N2_mid   = comp_Cp_dH(Tp, 'N2')
    Cp_Al_mid,   dH_Al_mid   = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3_mid,dH_Al2O3_mid= comp_Cp_dH(Tp, 'Al2O3')

    lambda_avg_mid, Rhogas_avg_mid, CP_avg_mid = thermpropavg(
        Cp_Al_mid, Cp_O2_mid, Cp_In_mid,
        avgYAl_s_, avgYox_s_, avgYI_s_,
        Mmix_s, rhomix_s, CPG, KG, Rhomix,
        Tp, comp_lambda_gasmix
    )

    if (avgYox_s_ > 0.0) or (avgYAl_s_ > 0.0):
        Yinert_prev = max(0.0, 1.0 - avgYAl_s_ - avgYox_s_)
        Mmix_s = 1.0 / (
            (avgYAl_s_ / MwAl) +
            (avgYox_s_ / Mwoxs) +
            (Yinert_prev / Mwis)
        )  # g/mol
        rhomix_s = Pambient / (Tp * R) * (Mmix_s * 0.001)  # kg/m^3

    Cp_In_mid, dH_In_mid = comp_Cp_dH(Tp, "N2")

    Cp_O2_mid,   dH_O2_mid   = comp_Cp_dH(Tp, 'O2')
    Cp_N2_mid,   dH_N2_mid   = comp_Cp_dH(Tp, 'N2')
    Cp_Al_mid,   dH_Al_mid   = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3_mid,dH_Al2O3_mid= comp_Cp_dH(Tp, 'Al2O3')

    lambda_avg_mid, Rhogas_avg_mid, CP_avg_mid = thermpropavg(
    Cp_Al_mid, Cp_O2_mid, Cp_In_mid,
    avgYAl_s_, avgYox_s_, avgYI_s_,
    Mmix_s, rhomix_s, CPG, KG, Rhomix,
    Tp, comp_lambda_gasmix  
    )


    Hf_Al   = 0.0
    Hf_O2   = 0.0
    Hf_Al2O3= -1.5894e7
    h_O2_mid  = (1.89*Hf_Al2O3 - 1.0*Hf_Al - 0.89*Hf_O2)  

    # Repeat the same cap calculation at the predicted RK2 midpoint.
    # The converged full-step contact angle is reused as the Gallier initial
    # guess, improving continuity and reducing nonlinear iterations.
    zeta_mid = calc_oxidecapcoverage(
        m_Al2O3_mid / rho_Alumina_l,
        d_Al_mid / 2.0,
        d_p_mid / 2.0,
    )
    if useoxidecapgalliermodel:
        atemp = Tp
        btemp = m_Al2O3_mid
        ctemp = m_Al_mid
        guessTheta = theta 
        tol        = 1e-4
        Free_energy_mid, Covered_cap_energy_mid, S_Al_mid, S_Ox_mid, S_Al_Ox_mid, S_Al_Ox_covered_mid, S_Ox_covered_mid, d_Al_mid, theta_mid, zeta_mid = \
            calc_oxidecapcoverage_new(atemp, btemp, ctemp, guessTheta, d_Al_mid, tol)
    Cp_gs = CPG
    Hf_Al_vap = 1.222e7  # J/kg
    h_O2_mid -= Hf_Al_vap

    # *** METHOD ***
    Ts = Tp
    btemp_mid = YAl2O3g / (-1.89) - YAlg
    dtemp_mid = 1.0 - 1.0 / 1.89
    atemp_mid = Cp_gs * (Tg - Ts) - (YO2 / 0.89) * h_O2_mid
    ctemp_mid = (YO2 / 0.89) - YAlg
    denom_f_mid = atemp_mid * (1.0 - dtemp_mid) - (ctemp_mid - btemp_mid) * Lv
    f_mid = ((ctemp_mid - btemp_mid) * Lv) / denom_f_mid if abs(denom_f_mid) > 1e-30 else f
    denom_YAl_mid = atemp_mid + Lv * (1.0 + f_mid)
    YAl_mid = (atemp_mid * (1.0 + f_mid * dtemp_mid) - Lv * btemp_mid * (1.0 + f_mid)) / denom_YAl_mid if abs(denom_YAl_mid) > 1e-30 else YAl_mid
    YIs_mid = max(1.0 - YAl_mid, 0.0)
    B_mid   = atemp_mid / (Lv * (1.0 + f_mid))
    Xfs_mid = min(max(YAl_mid * Mmix_s / MwAl, 1e-12), 1.0)
    PAl_vap_atm_mid = Xfs_mid * Pambient / atm
    Tp_Claussius_mid = (1.0 / Tbp_Al - math.log(PAl_vap_atm_mid) * (8.314 / 293.4e3)) ** (-1.0)


    # Re-evaluate vapor-phase Al diffusivity at the midpoint.
    Dij_mid = compute_Dij(Tp, Pambient)

    mdot_Al_evap_mid = (1.0 + f_mid) * math.pi * (1.0 - zeta_mid) * d_Al_mid * Rhogas_avg_mid * Dij_mid * Sh * math.log(1.0 + B_mid)
    if (mdot_Al_evap_mid <= 0.0 + EPS) or ((1.0 + B_mid) <= 0.0 + EPS):
        conv_time = t
        conv_reason = "non-positive midpoint evaporation or Spalding logarithm"
        break  
    Cp_Al_mid, dH_Al_mid = comp_Cp_dH(Tp, 'Al')
    Cp_Al2O3_mid, dH_Al2O3_mid = comp_Cp_dH(Tp, 'Al2O3')

    Tpdot_mid= (Tp_Claussius_mid - Ts) / max(dt, 1e-30)
    if dt <= 0:
        Tpdot_mid = 0.0

    Tpdot_mid= (Tp_Claussius_mid - Ts) / max(dt, 1e-30)

    mdot_prime_prime_Al_evap_mid = (1.0 + f_mid) * Rhogas_avg_mid * Dij_mid * Sh * math.log(1.0 + B_mid) / d_Al_mid
    mdot_prime_prime_Al2O3_dep_mid = f_mid * Rhogas_avg_mid * Dij_mid * Sh * math.log(1.0 + B_mid) / d_Al_mid

    # ------------------------------------------------------------------
    # GPR correction at the RK2 midpoint
    # ------------------------------------------------------------------
    # Repeat the identical feature construction, subtraction convention, model
    # switch, and area conversion using midpoint geometry. These corrected
    # rates are k2, the slopes used by the final RK2 update.
    X_gpr_evap_mid = _features_from_state(Tg, Pambient, YO2, d_Al_mid, Nu)
    _r_mid_um = 0.5 * d_Al_mid * 1e6
    reg = (gpr_payload_evap)["pipeline"]
    mdot_prime_prime_pred_model_evap_mid = float(reg.predict(X_gpr_evap_mid)[0]) 
    truth_mdot_prime_prime_Al_evap_mid = mdot_prime_prime_Al_evap_mid - mdot_prime_prime_pred_model_evap_mid
    mdot_Al_mid = - truth_mdot_prime_prime_Al_evap_mid * S_Al_mid

    X_gpr_dep_mid = _features_from_state(Tg, Pambient, YO2, d_Al_mid, Nu)
    reg = (gpr_payload_dep_s if (_r_mid_um < R_SWITCH_UM) else gpr_payload_dep_b)["pipeline"]
    mdot_prime_prime_pred_model_dep_mid = float(reg.predict(X_gpr_dep_mid)[0]) 
    truth_mdot_prime_prime_Al2O3_dep_mid = mdot_prime_prime_Al2O3_dep_mid - mdot_prime_prime_pred_model_dep_mid
    mdot_Al2O3_mid = truth_mdot_prime_prime_Al2O3_dep_mid * S_Al_mid



    # ------------------------------------------------------------------------------------
    # RK2 final update with midpoint slopes + non-negativity clamp
    # ------------------------------------------------------------------------------------
    # Formulas (using k2 ≡ midpoint slopes):
    #   m_Al^{n+1}    = max( m_Al^n    + Δt · ṁ_Al^(mid),    0 )
    #   m_Al2O3^{n+1} = max( m_Al2O3^n + Δt · ṁ_Al2O3^(mid), 0 )
    #   T_p^{n+1}     =       T_p^n    + Δt · Ṫ_p^(mid)
    # Rationale:
    #   • Use RK2 (midpoint) slope for second-order time integration.
    #   • Clamp masses to ≥ 0 to avoid unphysical negative values.
    #   • Append current time/state to histories 
    if m_Al + dt*mdot_Al_mid <= 0.0:
        burnout_time = t + (m_Al / -mdot_Al_mid) if mdot_Al_mid < 0 else t
        m_Al = 0.0
        time_hist.append(burnout_time)
        mAl_hist.append(0.0)
        m_Al2O3 = max(m_Al2O3 + dt*mdot_Al2O3_mid, 0.0)
        mAl2O3_hist.append(m_Al2O3) 
        dAl_hist.append(0.0) 
        conv_time = burnout_time
        conv_reason = "burnout (m_loss > m_Al set m=0_mid)"
        break
    m_Al    = max(m_Al    + dt*mdot_Al_mid,    0.0)
    m_Al2O3 = max(m_Al2O3 + dt*mdot_Al2O3_mid, 0.0)
    time_hist.append(t)
    mAl_hist.append(m_Al)
    dAl_hist.append(d_Al)
    mAl2O3_hist.append(m_Al2O3)
    


    t += dt
    if m_Al <= 0.0:
        burnout_time = t
        conv_time = t
        conv_reason = "aluminium burnout"
        print(f"burnout at t = {t:.6e} s")
        break

# Report and persist only numerical results; plotting belongs in a separate
# post-processing script and is intentionally not part of this solver.
if conv_time is None:
    conv_time = burnout_time if burnout_time is not None else t
    conv_reason = conv_reason or "maximum steps reached"

burning_path = Path("t_burning.csv")

with burning_path.open("w", newline="", encoding="utf-8") as output_file:
    writer = csv.writer(output_file)
    writer.writerow(["t_burning [s]"])
    writer.writerow([f"{conv_time:.9e}"])

print("==== Initial state ====")
print(f"m_Al              = {initial_m_Al:.6e} kg")
print(f"m_Al2O3           = {initial_m_Al2O3:.6e} kg")
print(f"d_core            = {d_core:.6e} m")
print(f"d_particle        = {d_total:.6e} m")
print("\n==== Result ====")
print(f"Last time         = {t:.6e} s")
print(f"Remaining m_Al    = {m_Al:.6e} kg")
print(f"Termination       = {conv_time:.6e} s ({conv_reason})")
print(f"Burning time      = {burning_path}")
