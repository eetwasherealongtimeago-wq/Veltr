"""Built-in engineering material library.

Values are *typical* room-temperature handbook properties (ASM / MatWeb /
supplier-typical class values; composites from Tsai & Hahn and Daniel & Ishai
textbook datasets). They are adequate for concept engineering but are not
design-allowables: always confirm with the supplier's certified datasheet
before relying on a margin. Units are SI: Pa, kg/m^3, W/(m K), J/(kg K), 1/K.

Fields
  kind: isotropic | orthotropic | hyperelastic_linearised
  E, nu (isotropic); E1,E2,E3,nu12,nu13,nu23,G12,G13,G23 (orthotropic)
  yield, uts: strengths. For brittle materials yield is None.
  Xt,Xc,Yt,Yc,S: lamina strengths (orthotropic)
  fatigue: optional {Sf: fatigue strength at N cycles, N} or Basquin {sf, b}
  k, cp, alpha, emissivity, t_max (max continuous service temperature, K)
"""
from __future__ import annotations

MPa = 1e6
GPa = 1e9
C = 273.15

_T = "typical handbook value"


def _iso(id, name, cat, rho, E, nu, sy, su, k, cp, alpha, t_max_c, emissivity=0.3, fatigue=None, notes="", brittle=False):
    return {"id": id, "name": name, "category": cat, "kind": "isotropic", "density": rho, "E": E, "nu": nu,
            "yield": None if brittle else sy, "uts": su, "k": k, "cp": cp, "alpha": alpha,
            "t_max": t_max_c + C, "emissivity": emissivity, "fatigue": fatigue, "brittle": brittle,
            "source": _T, "notes": notes}


def _ortho(id, name, cat, rho, E1, E2, nu12, G12, Xt, Xc, Yt, Yc, S, k1, k2, cp, a1, a2, t_max_c,
           nu23=0.45, E3=None, G23=None, source="Tsai & Hahn / Daniel & Ishai textbook lamina data", notes=""):
    E3 = E3 or E2
    G23 = G23 or E2 / (2 * (1 + nu23))
    return {"id": id, "name": name, "category": cat, "kind": "orthotropic", "density": rho,
            "E1": E1, "E2": E2, "E3": E3, "nu12": nu12, "nu13": nu12, "nu23": nu23, "G12": G12, "G13": G12, "G23": G23,
            "Xt": Xt, "Xc": Xc, "Yt": Yt, "Yc": Yc, "S": S, "k": k1, "k_transverse": k2, "cp": cp,
            "alpha": a1, "alpha_transverse": a2, "t_max": t_max_c + C, "emissivity": 0.85,
            "source": source, "notes": notes,
            # isotropic-equivalent values used where a solver needs a scalar
            "E": E1, "nu": nu12, "yield": None, "uts": Xt, "brittle": True}


MATERIALS: list[dict] = [
    # ---------------------------------------------------------------- steels
    _iso("steel_1020", "Steel AISI 1020 (hot rolled)", "Steel", 7870, 200 * GPa, 0.29, 210 * MPa, 380 * MPa, 51.9, 486, 11.7e-6, 400),
    _iso("steel_1045_cd", "Steel AISI 1045 (cold drawn)", "Steel", 7850, 205 * GPa, 0.29, 530 * MPa, 625 * MPa, 49.8, 486, 11.2e-6, 400),
    _iso("steel_4130_n", "Steel AISI 4130 chromoly (normalised)", "Steel", 7850, 205 * GPa, 0.29, 460 * MPa, 670 * MPa, 42.7, 477, 12.2e-6, 425,
         notes="Common chassis / roll-cage tube material. Welded joints have reduced strength in the HAZ."),
    _iso("steel_4340_n", "Steel AISI 4340 (normalised)", "Steel", 7850, 205 * GPa, 0.29, 862 * MPa, 1282 * MPa, 44.5, 475, 12.3e-6, 425),
    _iso("steel_s355", "Structural steel S355", "Steel", 7850, 210 * GPa, 0.30, 355 * MPa, 510 * MPa, 50.0, 460, 12.0e-6, 400),
    _iso("steel_dp600", "Dual-phase steel DP600 (sheet)", "Steel", 7850, 210 * GPa, 0.30, 380 * MPa, 600 * MPa, 45.0, 470, 12.0e-6, 300,
         notes="Automotive body-in-white sheet."),
    _iso("steel_boron_22mnb5", "Press-hardened boron steel 22MnB5", "Steel", 7830, 210 * GPa, 0.30, 1100 * MPa, 1500 * MPa, 30.0, 460, 12.0e-6, 300,
         notes="Hot-stamped safety-cage parts (B-pillar, sills)."),
    _iso("ss_304", "Stainless steel 304 (annealed)", "Stainless steel", 8000, 193 * GPa, 0.29, 215 * MPa, 505 * MPa, 16.2, 500, 17.3e-6, 870, 0.35),
    _iso("ss_316", "Stainless steel 316 (annealed)", "Stainless steel", 8000, 193 * GPa, 0.30, 205 * MPa, 515 * MPa, 16.3, 500, 16.0e-6, 870, 0.35),
    _iso("ss_17_4ph", "Stainless steel 17-4PH H1025", "Stainless steel", 7800, 196 * GPa, 0.27, 1000 * MPa, 1070 * MPa, 18.3, 460, 10.8e-6, 315),
    _iso("iron_grey_c30", "Grey cast iron (class 30)", "Cast iron", 7150, 100 * GPa, 0.26, None, 214 * MPa, 50.0, 490, 10.8e-6, 600, 0.7,
         notes="Typical brake disc material. Brittle: use a Coulomb-Mohr / max principal stress check, not von Mises.", brittle=True),
    _iso("iron_ductile_65", "Ductile iron 65-45-12", "Cast iron", 7100, 169 * GPa, 0.29, 310 * MPa, 448 * MPa, 36.0, 506, 11.2e-6, 500, 0.6),
    # ------------------------------------------------------------ aluminium
    _iso("al_6061_t6", "Aluminium 6061-T6", "Aluminium", 2700, 68.9 * GPa, 0.33, 276 * MPa, 310 * MPa, 167, 896, 23.6e-6, 150, 0.09,
         fatigue={"Sf": 96.5 * MPa, "N": 5e8}),
    _iso("al_6082_t6", "Aluminium 6082-T6", "Aluminium", 2700, 70 * GPa, 0.33, 260 * MPa, 310 * MPa, 170, 896, 23.4e-6, 150, 0.09),
    _iso("al_7075_t6", "Aluminium 7075-T6", "Aluminium", 2810, 71.7 * GPa, 0.33, 503 * MPa, 572 * MPa, 130, 960, 23.4e-6, 120, 0.09,
         fatigue={"Sf": 159 * MPa, "N": 5e8}),
    _iso("al_2024_t3", "Aluminium 2024-T3", "Aluminium", 2780, 73.1 * GPa, 0.33, 345 * MPa, 483 * MPa, 121, 875, 23.2e-6, 120, 0.09,
         fatigue={"Sf": 138 * MPa, "N": 5e8}),
    _iso("al_5083_h116", "Aluminium 5083-H116", "Aluminium", 2660, 70.3 * GPa, 0.33, 228 * MPa, 317 * MPa, 117, 900, 23.8e-6, 65, 0.09),
    _iso("al_a356_t6", "Cast aluminium A356-T6", "Aluminium", 2670, 72.4 * GPa, 0.33, 186 * MPa, 262 * MPa, 151, 963, 21.4e-6, 150, 0.1,
         notes="Cast uprights, wheels. Porosity reduces fatigue strength."),
    # -------------------------------------------------------------- titanium
    _iso("ti_6al4v", "Titanium Ti-6Al-4V (grade 5)", "Titanium", 4430, 113.8 * GPa, 0.342, 880 * MPa, 950 * MPa, 6.7, 526, 8.6e-6, 400, 0.3,
         fatigue={"Sf": 510 * MPa, "N": 1e7}),
    _iso("ti_gr2", "Titanium CP grade 2", "Titanium", 4510, 105 * GPa, 0.37, 275 * MPa, 345 * MPa, 16.4, 523, 8.6e-6, 300, 0.3),
    # ------------------------------------------------------------- magnesium
    _iso("mg_az31b", "Magnesium AZ31B", "Magnesium", 1770, 45 * GPa, 0.35, 200 * MPa, 260 * MPa, 96, 1000, 26e-6, 120, 0.1),
    _iso("mg_az91d", "Magnesium AZ91D (die cast)", "Magnesium", 1810, 45 * GPa, 0.35, 160 * MPa, 230 * MPa, 72, 1050, 26e-6, 120, 0.1),
    # ----------------------------------------------------- copper / nickel
    _iso("cu_c11000", "Copper C11000 (annealed)", "Copper alloy", 8890, 115 * GPa, 0.31, 69 * MPa, 220 * MPa, 388, 385, 17e-6, 200, 0.05),
    _iso("brass_c36000", "Brass C36000 (half hard)", "Copper alloy", 8500, 97 * GPa, 0.31, 310 * MPa, 385 * MPa, 115, 380, 20.5e-6, 200, 0.1),
    _iso("inconel_718", "Inconel 718 (aged)", "Nickel alloy", 8190, 200 * GPa, 0.29, 1034 * MPa, 1241 * MPa, 11.4, 435, 13e-6, 700, 0.4,
         notes="Turbo / exhaust components."),
    _iso("inconel_625", "Inconel 625 (annealed)", "Nickel alloy", 8440, 205 * GPa, 0.31, 460 * MPa, 880 * MPa, 9.8, 410, 12.8e-6, 980, 0.4),
    # -------------------------------------------------------------- polymers
    _iso("abs", "ABS", "Polymer", 1050, 2.3 * GPa, 0.35, 40 * MPa, 43 * MPa, 0.17, 1400, 90e-6, 80, 0.9),
    _iso("pa66", "Nylon PA66 (dry)", "Polymer", 1140, 3.0 * GPa, 0.39, 80 * MPa, 82 * MPa, 0.25, 1670, 80e-6, 120, 0.9),
    _iso("pa66_gf30", "Nylon PA66-GF30 (isotropic approx.)", "Polymer", 1370, 9.5 * GPa, 0.35, None, 180 * MPa, 0.30, 1500, 25e-6, 150, 0.9,
         notes="Fibre orientation makes real parts anisotropic; isotropic values are a flow-averaged approximation.", brittle=True),
    _iso("pc", "Polycarbonate", "Polymer", 1200, 2.35 * GPa, 0.37, 62 * MPa, 65 * MPa, 0.20, 1200, 68e-6, 115, 0.9),
    _iso("pmma", "Acrylic PMMA", "Polymer", 1180, 3.0 * GPa, 0.37, None, 70 * MPa, 0.19, 1470, 70e-6, 80, 0.9, brittle=True),
    _iso("peek", "PEEK", "Polymer", 1300, 3.6 * GPa, 0.40, 97 * MPa, 100 * MPa, 0.25, 1340, 47e-6, 250, 0.9),
    _iso("pom", "Acetal POM", "Polymer", 1410, 2.8 * GPa, 0.35, 65 * MPa, 67 * MPa, 0.31, 1470, 110e-6, 100, 0.9),
    _iso("pp", "Polypropylene", "Polymer", 905, 1.5 * GPa, 0.42, 33 * MPa, 35 * MPa, 0.22, 1920, 100e-6, 100, 0.9),
    _iso("hdpe", "HDPE", "Polymer", 955, 1.0 * GPa, 0.42, 25 * MPa, 30 * MPa, 0.48, 1900, 120e-6, 80, 0.9),
    _iso("pla", "PLA (3D printed, solid infill)", "Polymer", 1240, 3.5 * GPa, 0.36, 50 * MPa, 55 * MPa, 0.13, 1800, 68e-6, 50, 0.9,
         notes="Printed parts are anisotropic and weaker between layers (often 50-80% of these values in Z)."),
    _iso("petg", "PETG (3D printed, solid infill)", "Polymer", 1270, 2.1 * GPa, 0.38, 50 * MPa, 53 * MPa, 0.20, 1200, 68e-6, 70, 0.9),
    _iso("epoxy", "Epoxy (cast)", "Polymer", 1200, 3.0 * GPa, 0.35, None, 70 * MPa, 0.20, 1100, 60e-6, 120, 0.9, brittle=True),
    # ------------------------------------------- elastomers (linearised)
    _iso("rubber_nr60", "Natural rubber 60A (linearised)", "Elastomer", 1100, 4.0 * MPa, 0.49, None, 20 * MPa, 0.15, 1900, 200e-6, 80, 0.9,
         notes="Linear elastic approximation valid for small strains (<10%). Large-strain response needs a hyperelastic model."),
    _iso("epdm_70", "EPDM 70A (linearised)", "Elastomer", 1150, 6.0 * MPa, 0.49, None, 15 * MPa, 0.25, 2000, 160e-6, 130, 0.9,
         notes="Small-strain linearisation."),
    _iso("silicone_50", "Silicone rubber 50A (linearised)", "Elastomer", 1150, 2.0 * MPa, 0.49, None, 8 * MPa, 0.20, 1300, 250e-6, 200, 0.9,
         notes="Small-strain linearisation."),
    _iso("pu_90a", "Polyurethane 90A bushing (linearised)", "Elastomer", 1200, 25 * MPa, 0.48, None, 40 * MPa, 0.25, 1800, 150e-6, 90, 0.9,
         notes="Small-strain linearisation."),
    # ------------------------------------------------------------ composites
    _ortho("cfrp_t300_5208", "CFRP UD T300/5208 (lamina)", "Composite", 1600, 181 * GPa, 10.3 * GPa, 0.28, 7.17 * GPa,
           1500 * MPa, 1500 * MPa, 40 * MPa, 246 * MPa, 68 * MPa, 7.0, 0.7, 900, -0.02e-6, 22.5e-6, 120),
    _ortho("cfrp_t700_ud", "CFRP UD T700S/epoxy (lamina)", "Composite", 1560, 125 * GPa, 8.4 * GPa, 0.31, 4.2 * GPa,
           2200 * MPa, 1200 * MPa, 50 * MPa, 200 * MPa, 80 * MPa, 6.0, 0.6, 900, 0.0, 30e-6, 120,
           source="typical prepreg datasheet class values"),
    _ortho("cfrp_twill_t300", "CFRP 2x2 twill T300/epoxy (fabric ply)", "Composite", 1500, 60 * GPa, 60 * GPa, 0.05, 4.5 * GPa,
           600 * MPa, 570 * MPa, 600 * MPa, 570 * MPa, 90 * MPa, 3.5, 3.5, 900, 2.0e-6, 2.0e-6, 120, nu23=0.3, E3=8.5 * GPa,
           G23=3.0 * GPa, source="typical prepreg datasheet class values"),
    _ortho("gfrp_eglass_ud", "GFRP UD E-glass/epoxy (lamina)", "Composite", 1800, 38.6 * GPa, 8.27 * GPa, 0.26, 4.14 * GPa,
           1062 * MPa, 610 * MPa, 31 * MPa, 118 * MPa, 72 * MPa, 1.1, 0.4, 1000, 8.6e-6, 22.1e-6, 120),
    _ortho("kevlar49_ud", "Aramid UD Kevlar 49/epoxy (lamina)", "Composite", 1380, 76 * GPa, 5.5 * GPa, 0.34, 2.3 * GPa,
           1400 * MPa, 235 * MPa, 12 * MPa, 53 * MPa, 34 * MPa, 1.7, 0.3, 1100, -4.0e-6, 79e-6, 120),
    _iso("cfrp_qi", "CFRP quasi-isotropic laminate (homogenised)", "Composite", 1550, 47 * GPa, 0.31, None, 550 * MPa, 3.0, 900, 2.5e-6, 120, 0.85,
         notes="In-plane homogenised [0/45/-45/90]s T700 laminate. Through-thickness and interlaminar behaviour not represented.", brittle=True),
    _iso("cc_sic", "Carbon-ceramic C/SiC brake composite", "Composite", 2450, 60 * GPa, 0.2, None, 120 * MPa, 40.0, 800, 2.6e-6, 1350, 0.85,
         notes="Approximate class values; real discs are anisotropic and supplier-specific.", brittle=True),
    # ------------------------------------------------------- other / core
    _iso("rohacell_51", "PMI foam core (51 kg/m3)", "Foam / core", 52, 75 * MPa, 0.3, None, 1.9 * MPa, 0.03, 1300, 37e-6, 130, 0.9, brittle=True),
    _iso("glass_soda_lime", "Soda-lime glass", "Glass / ceramic", 2500, 70 * GPa, 0.22, None, 40 * MPa, 1.0, 840, 9e-6, 400, 0.92, brittle=True,
         notes="Tensile strength is flaw-controlled; 40 MPa is a design-level estimate for annealed glass."),
    _iso("alumina_995", "Alumina 99.5%", "Glass / ceramic", 3890, 370 * GPa, 0.22, None, 379 * MPa, 35.0, 880, 8.4e-6, 1700, 0.7, brittle=True,
         notes="UTS given as flexural strength."),
]

FLUIDS: list[dict] = [
    {"id": "air", "name": "Air (20 C, 1 atm)", "density": 1.204, "mu": 1.825e-5, "cp": 1006.0, "k": 0.0257, "Pr": 0.713},
    {"id": "water", "name": "Water (20 C)", "density": 998.2, "mu": 1.002e-3, "cp": 4182.0, "k": 0.598, "Pr": 7.01},
    {"id": "coolant_50", "name": "Ethylene glycol / water 50% (80 C)", "density": 1040.0, "mu": 1.2e-3, "cp": 3500.0, "k": 0.42, "Pr": 10.0},
    {"id": "oil_5w30", "name": "Engine oil 5W-30 (100 C)", "density": 830.0, "mu": 8.5e-3, "cp": 2200.0, "k": 0.14, "Pr": 134.0},
]
