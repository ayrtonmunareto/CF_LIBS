"""Testes das novidades da v0.4: meio ar/vácuo, simLIBS, pontuação de
ambiguidade, atribuição um-para-um, perfil do aparelho e idioma."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cflibs import atomic, i18n, kdet, matching, pipeline, simulation
from cflibs.calibracao import Calibracao
from cflibs.instrumento import PerfilInstrumento
from cflibs.pipeline import Configuracao, analisar

from conftest import LINHAS, escrever_esf, espectro_sintetico


# ---------------------------------------------------------------- meio ----
def test_meio_da_referencia_e_descricao():
    assert list(atomic.meio_da_referencia([150.0, 250.0, 2500.0])) == ["vacuo", "ar", "vacuo"]
    d = atomic.descrever_meios(180.0, 800.0)
    assert d["trecho_vacuo"] == [(180.0, 200.0)]
    assert d["trecho_ar"] == (200.0, 800.0)
    # diferença vácuo − ar cresce com λ: ~0,065 nm em 200 nm e ~0,22 nm em 800 nm
    assert d["correcao_nm"]["inicio"][1] == pytest.approx(0.0648, abs=2e-3)
    assert d["correcao_nm"]["fim"][1] == pytest.approx(0.220, abs=3e-3)
    assert atomic.descrever_meios(300, 500)["trecho_vacuo"] == []


def test_vacuo_para_meio():
    vac = atomic.ar_para_vacuo(324.754)
    assert vac == pytest.approx(324.848, abs=2e-3)          # Cu I em vácuo
    assert atomic.vacuo_para_meio(vac, "ar") == pytest.approx(324.754, abs=1e-5)
    assert atomic.vacuo_para_meio(vac, "misto") == pytest.approx(324.754, abs=1e-5)
    assert atomic.vacuo_para_meio(vac, "vacuo") == pytest.approx(vac)
    assert atomic.vacuo_para_meio(150.0, "ar") == 150.0      # abaixo de 200 nm não converte


def _sim_vacuo(elemento, low_w, upper_w, **kw):
    """Imita o simLIBS: as linhas do conftest em VÁCUO, grade fina."""
    x = np.arange(low_w, upper_w, 0.002)
    y = np.zeros_like(x)
    for c, a in LINHAS:
        cv = atomic.ar_para_vacuo(c)
        y += a * 0.01 ** 2 / ((x - cv) ** 2 + 0.01 ** 2)
    df = pd.DataFrame({"wavelength": x, "intensity": y})
    df.attrs["meio"] = "vacuo"
    return df


def test_simlibs_em_vacuo_e_convertido_para_ar(monkeypatch):
    monkeypatch.setattr(simulation, "simular_simlibs", _sim_vacuo)
    pipeline._CACHE_SIM.clear()
    m = espectro_sintetico()                                   # espectro em ar
    r = analisar(m, ["Cu"], cfg=Configuracao(simulador="simlibs", autocalibrar=False, tolerancia=0.05))
    corr = r["por_elemento"]["Cu"]["correlacao"]
    assert len(corr) >= 4
    assert (corr["Simulado_nm"] - corr["Experimental_nm"]).abs().max() < 0.02
    # sem a conversão (meio vácuo) as linhas ficam ~0,1 nm acima e não casam a ±0,05 nm
    pipeline._CACHE_SIM.clear()
    r2 = analisar(m, ["Cu"], cfg=Configuracao(simulador="simlibs", autocalibrar=False, tolerancia=0.05,
                                              meio_espectro="vacuo"))
    assert len(r2["por_elemento"]["Cu"]["correlacao"]) < len(corr)
    pipeline._CACHE_SIM.clear()


def test_picos_simulados_distancia_em_nm():
    # duas linhas a 0,6 nm numa grade de 0,1 nm: com 11 pontos (1,1 nm) uma some
    x = np.round(np.arange(300, 310, 0.1), 3)
    y = 1.0 * 0.15 ** 2 / ((x - 304.0) ** 2 + 0.15 ** 2) + 0.6 * 0.15 ** 2 / ((x - 304.6) ** 2 + 0.15 ** 2)
    sim = pd.DataFrame({"wavelength": x, "intensity": y})
    novo = simulation.picos_simulados(sim, ajustar=False)
    velho = simulation.picos_simulados(sim, ajustar=False, distancia_nm=None)
    assert len(novo) == 2 and len(velho) == 1


# ------------------------------------------------- ambiguidade / um-para-um ----
def _pares_teste():
    """Linhas teóricas com deslocamento +0,04 nm e escala 1000 nas linhas únicas.

    A linha de 400 nm tem dois candidatos: 399,995 (mais perto, mas 20× fraco
    demais e 3× largo demais) e 400,04 (posição, intensidade e largura certas).
    """
    sim = [(350.0, 1.0), (380.0, 0.5), (420.0, 0.8), (400.0, 0.6)]
    exp = pd.DataFrame({
        "Wavelength": [350.04, 380.04, 420.04, 399.995, 400.04],
        "Intensidade": [1000, 500, 800, 30, 600],
        "FWHM_nm": [0.05, 0.05, 0.05, 0.15, 0.05],
        "SNR": [300, 150, 240, 9, 180],
    })
    psim = pd.DataFrame({"wavelength": [s[0] for s in sim], "intensity": [s[1] for s in sim]})
    return psim, exp


def test_pontuacao_escolhe_o_pico_coerente():
    psim, exp = _pares_teste()
    pares = matching.correlacionar_picos(psim, exp, 0.06)
    prox, _ = matching.resolver_ambiguidades(pares, "mais_proximo")
    pont, amb = matching.resolver_ambiguidades(pares, "pontuacao", picos_exp=exp, sigma_nm=0.01)
    lin = lambda df: float(df.loc[np.isclose(df["Simulado_nm"], 400.0), "Experimental_nm"].iloc[0])
    assert lin(prox) == pytest.approx(399.995)
    assert lin(pont) == pytest.approx(400.04)
    assert {"S_pos", "S_int", "S_larg", "S_snr", "Pontuacao"} <= set(amb.columns)
    assert pont.loc[np.isclose(pont["Simulado_nm"], 400.0), "Margem"].iloc[0] > 3


def test_um_pico_nao_explica_duas_linhas():
    psim = pd.DataFrame({"wavelength": [500.00, 500.08], "intensity": [1.0, 0.9]})
    exp = pd.DataFrame({"Wavelength": [500.04], "Intensidade": [1000.0]})
    pares = matching.correlacionar_picos(psim, exp, 0.1)
    assert len(pares) == 2
    for crit in matching.CRITERIOS_AMBIGUIDADE:
        final, _ = matching.resolver_ambiguidades(pares, crit, picos_exp=exp)
        assert len(final) == 1 and not final["Experimental_nm"].duplicated().any()
    velho, _ = matching.resolver_ambiguidades(pares, "mais_proximo", um_para_um=False)
    assert len(velho) == 2                                    # comportamento antigo, para comparação


def test_um_para_um_realoca_a_linha_que_perdeu():
    # a linha 500,08 perde 500,04 para 500,00 mas ainda tem 500,13 livre
    psim = pd.DataFrame({"wavelength": [500.00, 500.08], "intensity": [1.0, 0.9]})
    exp = pd.DataFrame({"Wavelength": [500.04, 500.13], "Intensidade": [1000.0, 900.0]})
    final, _ = matching.resolver_ambiguidades(matching.correlacionar_picos(psim, exp, 0.06), "mais_proximo")
    assert sorted(final["Experimental_nm"]) == [500.04, 500.13]


def test_kshift_alias_nao_fica_negativo():
    corr = pd.DataFrame({"Simulado_nm": [324.75], "Intensidade_Sim": [1.0], "Experimental_nm": [325.35],
                         "Intensidade_Exp": [100.0], "Erro_Absoluto": [0.6]})
    psim = pd.DataFrame({"wavelength": [324.75], "intensity": [1.0]})
    ka = kdet.kdet_alias(corr, psim, (300, 400), 0.2)
    assert ka["k_shift"] == 0.0 and ka["k_det_alias"] >= 0


def test_pontuacao_no_pipeline():
    m = espectro_sintetico()
    r = analisar(m, ["Cu"], cfg=Configuracao(simulador="offline", criterio_ambiguidade="pontuacao"))
    corr = r["por_elemento"]["Cu"]["correlacao"]
    assert "Pontuacao" in corr and corr["Pontuacao"].between(0, 1).all()
    assert r["resumo"].iloc[0]["presente"]



def test_intensidade_liquida_sem_continuo():
    m = espectro_sintetico()
    m = m.assign(Intensidade=m["Intensidade"] + 20000.0)   # contínuo constante forte
    r = analisar(m, ["Cu"], cfg=Configuracao(simulador="offline"))
    p = r["picos"]
    assert (p["Intensidade_Liquida"] >= 0).all()
    assert (p["Intensidade_Liquida"] < p["Intensidade"]).all()
    corr = r["por_elemento"]["Cu"]["correlacao"]
    # a correlação usa a intensidade líquida; a bruta fica para o gráfico
    assert (corr["Intensidade_Exp"] < corr["Intensidade_Exp_Bruta"]).all()
    r0 = analisar(m, ["Cu"], cfg=Configuracao(simulador="offline", intensidade_liquida=False))
    c0 = r0["por_elemento"]["Cu"]["correlacao"]
    assert np.allclose(c0["Intensidade_Exp"], c0["Intensidade_Exp_Bruta"])

# ------------------------------------------------------------- perfil ----
def _cal(a, sigma=0.005, n=10):
    return Calibracao(a_nm=a, b=1e-4, lambda_c_nm=450.0, sigma_nm=sigma, n_linhas=n,
                      fwhm_instrumental_nm=0.04, poder_resolucao=11000, valida=True)


def test_perfil_combina_calibracoes(tmp_path):
    pf = PerfilInstrumento(nome="ARYELLE")
    pf.adicionar(_cal(0.035), "Cu dia 1")
    assert pf.valido and np.isnan(pf.sigma_entre_nm)
    pf.adicionar(_cal(0.045), "Cu dia 2")
    assert pf.a_nm == pytest.approx(0.04)
    assert pf.sigma_entre_nm == pytest.approx(np.std([0.035, 0.045], ddof=1))
    tol = pf.tolerancia(450.0)
    esperado = max(3 * np.hypot(0.005, pf.sigma_entre_nm), 450 / (2 * 11000))
    assert tol == pytest.approx(esperado)
    pf.salvar(tmp_path / "p.json")
    pf2 = PerfilInstrumento.carregar(tmp_path / "p.json")
    assert pf2.a_nm == pytest.approx(pf.a_nm) and pf2.n_calibracoes == 2
    with pytest.raises(ValueError):
        pf.adicionar(Calibracao(valida=False))


def test_perfil_corrige_a_primeira_passada():
    # espectro deslocado +0,04 nm: sem perfil, a ±0,03 nm a 1ª passada perde as linhas
    m = espectro_sintetico()
    m = m.assign(Wavelength=m["Wavelength"] + 0.04)
    base = dict(simulador="offline", autocalibrar=False, tolerancia=0.03)
    sem = analisar(m, ["Cu"], cfg=Configuracao(**base))
    pf = PerfilInstrumento(nome="teste", tol_min_nm=0.02)
    pf.adicionar(Calibracao(a_nm=0.04, b=0.0, lambda_c_nm=420.0, sigma_nm=0.004, n_linhas=8,
                            fwhm_instrumental_nm=0.06, poder_resolucao=8000, valida=True))
    com = analisar(m, ["Cu"], cfg=Configuracao(**base, perfil_instrumento=pf.para_dict()))
    assert len(com["por_elemento"]["Cu"]["correlacao"]) > len(sem["por_elemento"]["Cu"]["correlacao"])
    assert com["resumo"].iloc[0]["presente"]
    assert com["perfil"] is not None
    assert Configuracao.de_dict(Configuracao(perfil_instrumento=pf.para_dict()).para_dict()).perfil_instrumento


# -------------------------------------------------------------- idioma ----
def test_traducao():
    assert i18n.traduzir("Amostra", "en") == "Sample"
    assert i18n.traduzir("Amostra", "pt") == "Amostra"
    assert i18n.traduzir("frase sem tradução", "en") == "frase sem tradução"
    assert i18n.traduzir("**{ok} de {n}** ajustes convergiram.", "en", ok=3, n=4) == "**3 of 4** fits converged."
    df = i18n.traduzir_colunas(pd.DataFrame(columns=["Elemento", "x"]), "en")
    assert list(df.columns) == ["Element", "x"]


def test_interface_em_ingles_com_pontuacao_e_perfil(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    pasta = tmp_path / "amostra"
    pasta.mkdir()
    escrever_esf(pasta / "0_00.esf", espectro_sintetico())
    app = Path(__file__).resolve().parents[1] / "cflibs" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.run()
    at.radio(key="idioma_radio").set_value("en")
    at.run()
    assert not at.exception
    assert any("Run" in b.label for b in at.button)
    at.text_input(key="entrada_txt").set_value(str(pasta))
    at.selectbox(key="cfg.simulador").set_value("offline")
    at.selectbox(key="cfg.criterio_ambiguidade").set_value("pontuacao")
    at.run()
    [b for b in at.button if "Run" in b.label][0].click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["cfg"].criterio_ambiguidade == "pontuacao"
    assert at.session_state["resultado"]["resumo"].iloc[0]["Elemento"] == "Cu"
    # cria o perfil do aparelho a partir desta amostra
    [b for b in at.button if b.label == "Create profile from this sample"][0].click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["cfg"].perfil_instrumento["calibracoes"]
