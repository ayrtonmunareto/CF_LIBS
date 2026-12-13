"""Autocalibração, k_det completo, dúvidas, configuração e interface."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cflibs import atomic, calibracao, kdet
from cflibs.pipeline import Configuracao, analisar, resumo_amostra
from conftest import LINHAS, escrever_esf, espectro_sintetico


def _linhas_ref(n=12, seed=1):
    rng = np.random.default_rng(seed)
    lam = np.sort(rng.uniform(300, 700, n))
    return pd.DataFrame({"wavelength_nm": lam, "Aki": 1e8, "gk": 2.0, "Ek_eV": rng.uniform(3, 6, n),
                         "Ei_eV": 1.0, "especie": "Xx I"})


def _picos_de(ref, a=0.04, b=1e-4, ruido=0.002, seed=2, extras=0):
    rng = np.random.default_rng(seed)
    lam = ref["wavelength_nm"].to_numpy()
    w = lam + a + b * (lam - 500) + rng.normal(0, ruido, len(lam))
    if extras:
        w = np.r_[w, rng.uniform(300, 700, extras)]
    return pd.DataFrame({"Wavelength": w, "Intensidade": 1000.0, "FWHM_Fit": 0.05,
                         "Area_Lorentziana": 100.0})


def test_calibracao_recupera_deslocamento_linear():
    ref = _linhas_ref()
    cal = calibracao.estimar_calibracao(_picos_de(ref), ref, boltzmann=False)
    assert cal.valida and cal.n_linhas >= 10
    assert float(cal.deslocamento(500)) == pytest.approx(0.04, abs=0.003)
    assert cal.b == pytest.approx(1e-4, abs=3e-5)
    assert cal.sigma_nm < 0.005
    assert cal.fwhm_instrumental_nm == pytest.approx(0.05)
    p = calibracao.aplicar_calibracao(_picos_de(ref, ruido=0), cal)
    assert np.abs(p["Wavelength"].to_numpy() - ref["wavelength_nm"].to_numpy()).max() < 0.005
    assert "Wavelength_bruto" in p


def test_calibracao_sem_linhas_e_tolerancia():
    cal = calibracao.estimar_calibracao(_picos_de(_linhas_ref()), pd.DataFrame())
    assert not cal.valida
    assert calibracao.tolerancia_adaptada(cal, 0.2) == 0.2
    cal = calibracao.Calibracao(sigma_nm=0.005, fwhm_instrumental_nm=0.05, valida=True)
    assert calibracao.tolerancia_adaptada(cal, 0.2) == pytest.approx(0.03)   # 0,5·FWHM > 4σ
    cal.sigma_nm = 0.2
    assert calibracao.tolerancia_adaptada(cal, 0.2) == 0.2                   # nunca acima do padrão
    assert set(cal.como_tabela()["Parametro"]) >= {"Deslocamento em λ_c", "Incerteza de posição σ_λ"}


def test_referencia_para_meio():
    assert atomic.referencia_para_meio(324.754, "ar") == pytest.approx(324.754)
    assert atomic.referencia_para_meio(324.754, "misto") == pytest.approx(324.754)
    v = atomic.referencia_para_meio(324.754, "vacuo")
    assert v - 324.754 == pytest.approx(0.0934, abs=0.002)        # diferença ar-vácuo ≈ 0,09 nm
    assert atomic.referencia_para_meio(150.0, "vacuo") == 150.0    # abaixo de 200 nm não converte
    with pytest.raises(ValueError):
        atomic.referencia_para_meio(300.0, "agua")


def _corr(sim, exp, i_sim, i_exp):
    sim, exp = np.asarray(sim, float), np.asarray(exp, float)
    return pd.DataFrame({"Simulado_nm": sim, "Experimental_nm": exp, "Intensidade_Sim": i_sim,
                         "Intensidade_Exp": i_exp, "Erro_Absoluto": np.abs(exp - sim)})


def test_kdet_completo_penaliza_acaso_e_interferencia():
    psim = pd.DataFrame({"wavelength": [400.0, 450.0, 500.0, 550.0], "intensity": [1, 0.6, 0.3, 0.001]})
    pexp = pd.DataFrame({"Wavelength": np.linspace(300, 700, 50)})
    c = _corr([400, 450, 500], [400.01, 450.0, 499.99], [1, 0.6, 0.3], [1000, 610, 290])
    k = kdet.kdet_completo(c, psim, pexp, (300, 700), 0.2, sigma_lambda=0.01, ruido=10)
    assert k["presente_completo"] and k["confianca"] == "alta"
    assert k["N_detectaveis"] == 3                       # 550 nm fica abaixo de 3σ: não é cobrada
    assert k["k_rank"] == pytest.approx(1.0)
    # casamento parcial: com mais picos experimentais, mais chance de casar ao acaso -> k menor
    parcial = c.iloc[[0, 2]]
    ka = kdet.kdet_completo(parcial, psim, pexp, (300, 700), 0.2, sigma_lambda=0.01, ruido=10)
    denso = pd.DataFrame({"Wavelength": np.linspace(300, 700, 600)})
    k2 = kdet.kdet_completo(parcial, psim, denso, (300, 700), 0.2, sigma_lambda=0.01, ruido=10)
    assert k2["p_acaso"] > ka["p_acaso"] and k2["k_completo"] < ka["k_completo"] < k["k_completo"]
    # pico disputado com outro elemento
    k3 = kdet.kdet_completo(c, psim, pexp, (300, 700), 0.2, sigma_lambda=0.01, ruido=10,
                            compartilhados=[400.01])
    assert k3["k_int"] < 1 and k3["k_completo"] < k["k_completo"]
    # deslocamento grande em relação a σ derruba k_shift
    c_desl = _corr([400, 450, 500], [400.1, 450.1, 500.1], [1, 0.6, 0.3], [1000, 610, 290])
    k4 = kdet.kdet_completo(c_desl, psim, pexp, (300, 700), 0.2, sigma_lambda=0.01, ruido=10)
    assert k4["k_shift_g"] < 0.2
    vazio = kdet.kdet_completo(c.iloc[0:0], psim, pexp, (300, 700))
    assert vazio["k_completo"] == 0 and vazio["confianca"] == "ausente"


def test_configuracao_json(tmp_path):
    cfg = Configuracao(meio_espectro="vacuo", escolhas={"Cu": {324.754: None, 327.4: 1, 510.5: 510.6}},
                       revisao={"Cu": {521.82: "rejeitado"}}, elementos_forcados={"Fe": False})
    cfg.deteccao["altura_rel"] = 0.02
    cfg.salvar(tmp_path / "c.json")
    json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    c2 = Configuracao.carregar(tmp_path / "c.json")
    assert c2 == cfg
    # chaves faltando nos dicionários aninhados voltam ao padrão
    c3 = Configuracao.de_dict({"deteccao": {"altura_rel": 0.1}, "chave_velha": 1})
    assert c3.deteccao["altura_rel"] == 0.1 and c3.deteccao["janela_derivada"] == 13


def test_pipeline_duas_passadas_e_revisao(tmp_path):
    m = espectro_sintetico()
    # desloca o espectro inteiro em +0,04 nm, como no ARYELLE
    m = m.assign(Wavelength=m["Wavelength"] + 0.04)
    cfg = Configuracao(simulador="offline")
    r = analisar(m, ["Cu"], saida=tmp_path, cfg=cfg)
    cal = r["calibracao"]
    assert cal.valida and float(cal.deslocamento(420)) == pytest.approx(0.04, abs=0.01)
    assert r["tolerancia_usada"] < 0.2
    corr = r["por_elemento"]["Cu"]["correlacao"]
    assert corr["Delta_nm"].abs().max() < 0.02           # posições corrigidas
    assert r["resumo"].iloc[0]["presente"]
    for nome in ["calibracao.csv", "picos_duvidosos.csv", "configuracao.json", "resumo_kdet_passada1.csv"]:
        assert (tmp_path / nome).exists(), nome
    tab = resumo_amostra(r)
    assert {"λ mínimo", "λ máximo", "Picos após o filtro de largura"} <= set(tab["Parametro"])

    # operador rejeita uma linha e descarta o elemento
    alvo = float(corr["Simulado_nm"].iloc[0])
    cfg.revisao = {"Cu": {alvo: "rejeitado"}}
    r2 = analisar(m, ["Cu"], cfg=cfg)
    assert (r2["por_elemento"]["Cu"]["correlacao"]["Simulado_nm"] - alvo).abs().min() > 1e-6
    assert "rejeitado" in set(r2["duvidas"]["Decisao"])
    cfg.elementos_forcados = {"Cu": False}
    r3 = analisar(m, ["Cu"], cfg=cfg)
    assert not r3["resumo"].iloc[0]["presente"]
    assert r3["resumo"].iloc[0]["decisao_operador"] == "descartado"
    assert set(r3["banco"]["Elemento"]) == {"Desconhecido"}


def test_meio_vacuo_desloca_referencia():
    m = espectro_sintetico()
    r = analisar(m, ["Cu"], cfg=Configuracao(simulador="offline", meio_espectro="vacuo",
                                             autocalibrar=False))
    corr = r["por_elemento"]["Cu"]["correlacao"]
    # referência levada para o vácuo fica 0,09 (325 nm) a 0,14 nm (520 nm) acima do espectro em ar
    d = (corr["Simulado_nm"] - corr["Experimental_nm"])
    assert d.min() > 0.06 and d.max() < 0.17


def test_parametros_de_deteccao_alteram_resultado():
    m = espectro_sintetico()
    r1 = analisar(m, ["Cu"], cfg=Configuracao(simulador="offline", autocalibrar=False))
    cfg = Configuracao(simulador="offline", autocalibrar=False)
    cfg.deteccao["altura_rel"] = 0.2           # corte alto: só as linhas fortes
    r2 = analisar(m, ["Cu"], cfg=cfg)
    assert len(r2["picos"]) < len(r1["picos"])
    cfg.lorentz["hwhm_max_abs"] = 0.02
    r3 = analisar(m, ["Cu"], cfg=cfg)
    assert r3["picos"]["FWHM_Fit"].max() <= 0.04 + 1e-9


def test_interface_streamlit(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    pasta = tmp_path / "amostra"
    pasta.mkdir()
    escrever_esf(pasta / "0_00.esf", espectro_sintetico())
    app = Path(__file__).resolve().parents[1] / "cflibs" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.run()
    assert not at.exception
    at.text_input(key="entrada_txt").set_value(str(pasta))
    at.selectbox(key="cfg.simulador").set_value("offline")
    at.run()
    [b for b in at.button if "Rodar" in b.label][0].click()
    at.run()
    assert not at.exception, at.exception
    r = at.session_state["resultado"]
    assert r is not None and r["resumo"].iloc[0]["Elemento"] == "Cu"
    metricas = {m.label: m.value for m in at.metric}
    assert metricas["λ mínimo (nm)"].startswith("300")
    # mudar o WTH na interface muda a configuração
    at.number_input(key="cfg.tamanho_tophat").set_value(150)
    at.run()
    assert at.session_state["cfg"].tamanho_tophat == 150
    at.radio(key="cfg.meio_espectro").set_value("vacuo")
    at.run()
    assert at.session_state["cfg"].meio_espectro == "vacuo"
