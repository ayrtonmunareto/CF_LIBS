"""Testes da Fase B: dados atômicos e física do plasma (casos sintéticos em LTE)."""
import numpy as np
import pandas as pd
import pytest

from cflibs import atomic, matching, plasma


def test_vacuo_ar():
    # H-alfa: 656,461 nm (vácuo) -> 656,280 nm (ar), NIST
    assert atomic.vacuo_para_ar(656.461) == pytest.approx(656.280, abs=2e-3)
    assert atomic.vacuo_para_ar(150.0) == 150.0          # abaixo de 200 nm não converte
    assert atomic.ar_para_vacuo(atomic.vacuo_para_ar(400.0)) == pytest.approx(400.0, abs=1e-6)


def test_limpar_numeros_nist():
    s = pd.Series(['="324.754"', "1.395e+08", "[3.817]", "2.0e6?", "x"])
    out = atomic._limpar_num(s).tolist()
    assert out[:4] == [324.754, 1.395e8, 3.817, 2.0e6] and np.isnan(out[4])


def test_funcao_particao():
    niv = pd.DataFrame({"g": [2, 6], "E_eV": [0.0, 1.0]})
    assert plasma.funcao_particao(niv, 1.0) == pytest.approx(2 + 6 * np.exp(-1))
    assert plasma.funcao_particao(niv, 1.0, E_corte_eV=0.5) == pytest.approx(2.0)


def _linhas_lte(T, elemento="Cu", ion=1, F_C_sobre_U=1e6, n=8, seed=0):
    rng = np.random.default_rng(seed)
    Ek = np.linspace(3.5, 7.5, n)
    gA = rng.uniform(1e6, 1e8, n)
    lam = np.linspace(300, 600, n)
    I = F_C_sobre_U * gA * np.exp(-Ek / T) / lam  # eq. 1 invertida
    return pd.DataFrame({"wavelength_nm": lam, "Aki": gA, "gk": 1.0, "Ek_eV": Ek,
                         "especie": f"{elemento} {'I' * ion}", "Area_Lorentziana": I})


def test_boltzmann_recupera_T():
    r = plasma.ajuste_boltzmann(_linhas_lte(0.9))
    assert r.T_eV == pytest.approx(0.9, rel=1e-6)
    assert r.r2 == pytest.approx(1.0)
    assert r.interceptos["Cu I"] == pytest.approx(np.log(1e6))


def test_boltzmann_paralelo_duas_especies():
    d = pd.concat([_linhas_lte(1.1, "Cu", F_C_sobre_U=1e6),
                   _linhas_lte(1.1, "Fe", F_C_sobre_U=2e5, seed=1)])
    r = plasma.ajuste_boltzmann(d)
    assert r.T_eV == pytest.approx(1.1, rel=1e-6)
    assert r.interceptos["Cu I"] - r.interceptos["Fe I"] == pytest.approx(np.log(5))


def test_saha_boltzmann_recupera_T():
    T, ne, E_ion = 1.0, 1e17, atomic.IONIZACAO_EV["Cu"][0]
    neutras = _linhas_lte(T, F_C_sobre_U=1e6)
    # íons do mesmo elemento: intensidade dividida pelo fator de Saha (U_I = U_II = 1)
    fator = 2 * plasma.SAHA_CONST * plasma.eV_para_K(T) ** 1.5 * np.exp(-E_ion / T) / ne
    ions = _linhas_lte(T, ion=2, F_C_sobre_U=1e6 * fator, seed=2)
    r = plasma.ajuste_saha_boltzmann(pd.concat([neutras, ions]), ne, T0_eV=0.7)
    assert r.T_eV == pytest.approx(T, rel=1e-3)


def test_stark_e_voigt():
    assert plasma.densidade_stark(0.06, w_nm=0.01, fwhm_instrumental_nm=0.02) == pytest.approx(2e16)
    assert np.isnan(plasma.densidade_stark(0.01, 0.01, 0.02))
    # Voigt sem Gauss é a própria Lorentziana
    assert plasma.fwhm_lorentz_de_voigt(0.1, 0.0) == pytest.approx(0.1, rel=1e-3)


def test_mcwhirter():
    r = plasma.criterio_mcwhirter(1e17, 1.0, 3.0)
    assert r["ne_minimo"] == pytest.approx(1.6e12 * plasma.eV_para_K(1.0) ** 0.5 * 27)
    assert r["passa"]


def test_composicao_dois_elementos():
    T, ne = 1.0, 1e17
    niv = {("Cu", 1): pd.DataFrame({"g": [2], "E_eV": [0.0]}),
           ("Cu", 2): pd.DataFrame({"g": [1], "E_eV": [0.0]}),
           ("Fe", 1): pd.DataFrame({"g": [9], "E_eV": [0.0]}),
           ("Fe", 2): pd.DataFrame({"g": [10], "E_eV": [0.0]})}
    # mesmas concentrações de neutros: interceptos ln(F C / U) com U diferente
    d = pd.concat([_linhas_lte(T, "Cu", F_C_sobre_U=1e6 / 2),
                   _linhas_lte(T, "Fe", F_C_sobre_U=1e6 / 9, seed=1)])
    r = plasma.ajuste_boltzmann(d)
    comp = plasma.composicao_cflibs(r, ne, niv).set_index("Elemento")
    assert comp["frac_atomica"].sum() == pytest.approx(1.0)
    assert comp.loc["Cu", "C_I"] == pytest.approx(comp.loc["Fe", "C_I"], rel=1e-6)
    # a diferença vem só da fração iônica de Saha
    tot = comp["C_I"] * (1 + comp["razao_saha"])
    assert comp.loc["Cu", "frac_atomica"] == pytest.approx(tot["Cu"] / tot.sum())


def test_casar_linhas_com_deslocamento():
    linhas = pd.DataFrame({"wavelength_nm": [324.754, 510.554, 515.324], "Aki": [1e8, 2e6, 6e7],
                           "gk": [4, 4, 4], "Ek_eV": [3.8, 3.8, 6.2], "especie": "Cu I"})
    picos = pd.DataFrame({"Wavelength": [324.794, 510.594, 515.364, 600.0],
                          "Intensidade": [10.0, 5.0, 8.0, 1.0]})
    c, desl = matching.casar_linhas_banco(linhas, picos, tolerancia=0.01)
    assert desl == pytest.approx(0.04)
    assert len(c) == 3 and (c["Delta_nm"].abs() < 1e-9).all()
