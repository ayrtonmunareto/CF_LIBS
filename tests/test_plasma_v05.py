"""Testes da v0.5: Stark, resposta espectral, LTE, ALIAS (outliers e CL), validação."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cflibs import kdet, plasma, resposta, stark, validacao
from cflibs.instrumento import PerfilInstrumento
from cflibs.pipeline import Configuracao, analisar, analisar_plasma

from conftest import escrever_esf, espectro_sintetico


# ------------------------------------------------------------- Stark ----
def test_tabela_stark_padrao_e_do_operador(tmp_path):
    t = stark.carregar_tabela_stark()
    assert {"Cu I", "Fe I", "Si I", "H I"} <= set(t["especie"])
    # valores da revisão de Konjević et al. (2002), todos com a fonte
    com_w = t[t["w_nm"].notna()]
    assert len(com_w) >= 90 and com_w["fonte"].str.contains("Konjević").all()
    # Cu I 324,754 nm: FWHM 0,095 Å a 6,6e16 cm⁻³ -> w = 0,0095/2/6,6 nm a 1e16
    assert stark.parametro_w(t, "Cu I", 324.754)[0] == pytest.approx(0.0095 / 2 / 6.6)
    assert t.loc[(t["especie"] == "Cu I") & (t["lambda_nm"].round(2) == 515.32), "w_nm"].isna().all()
    f = tmp_path / "meu.csv"
    pd.DataFrame({"especie": ["Cu I", "Cu I"], "lambda_nm": [515.324, 515.324],
                  "w_A": [0.10, 0.14], "T_K": [5000, 10000], "fonte": ["teste", "teste"]}).to_csv(f, index=False)
    t2 = stark.carregar_tabela_stark(f)
    w, fonte = stark.parametro_w(t2, "Cu I", 515.32, T_K=10000)
    assert w == pytest.approx(0.014) and fonte == "teste"
    w_meio, _ = stark.parametro_w(t2, "Cu I", 515.32, T_K=np.sqrt(5000 * 10000))
    assert w_meio == pytest.approx(np.sqrt(0.010 * 0.014))           # interpolação log-log
    assert stark.parametro_w(t2, "Cu I", 515.32, T_K=50000)[0] == pytest.approx(0.014)  # sem extrapolar
    assert np.isnan(stark.parametro_w(t2, "Mg I", 518.36)[0])


def test_lei_de_potencia_com_tres_temperaturas():
    T = np.array([8000.0, 10000.0, 12000.0])
    t = stark.normalizar_tabela_stark(pd.DataFrame(
        {"especie": "Fe I", "lambda_nm": 538.337, "w_nm": 0.01 * (T / 10000) ** 0.5, "T_K": T}))
    assert stark.parametro_w(t, "Fe I", 538.337, 9000)[0] == pytest.approx(0.01 * 0.9 ** 0.5)


def test_fwhm_convertida_para_hwhm_e_ne_ref():
    t = stark.normalizar_tabela_stark(pd.DataFrame(
        {"especie": ["Ca II"], "lambda_nm": [393.366], "fwhm_nm": [0.02], "ne_ref_cm3": [1e17]}))
    w, _ = stark.parametro_w(t, "Ca II", 393.366)
    assert w == pytest.approx(0.001)            # 0,02/2 = 0,01 a 1e17 -> 0,001 a 1e16


def test_halpha_gigosos():
    ne = stark.densidade_halpha(1.098)
    assert ne == pytest.approx(1e17, rel=1e-9)
    assert np.isnan(stark.densidade_halpha(0.01, 0.02))


# --------------------------------------------------- resposta espectral ----
def _lampada():
    lam = np.linspace(250, 800, 551)
    cert = pd.DataFrame({"lambda_nm": lam[::10], "valor": 1e-3 * (lam[::10] / 500) ** 4})
    eff = np.exp(-0.5 * ((lam - 550) / 120) ** 2)
    med = pd.DataFrame({"Wavelength": lam, "Intensidade": 2.0 * eff * 1e-3 * (lam / 500) ** 4})
    return lam, cert, med, eff


def test_resposta_por_lampada_recupera_eficiencia():
    lam, cert, med, eff = _lampada()
    r = resposta.resposta_por_lampada(med, cert, tempo_integracao_s=2.0, suavizar_nm=0)
    assert r.avaliar(550.0) == pytest.approx(1.0, abs=1e-3)
    assert r.avaliar(400.0) == pytest.approx(np.exp(-0.5 * (150 / 120) ** 2), rel=2e-3)
    assert np.isnan(r.avaliar(900.0))                                 # fora da faixa
    assert r.corrigir(10.0, 550.0) == pytest.approx(10.0, rel=1e-3)
    p = PerfilInstrumento(nome="x")
    p.definir_resposta(r)
    p2 = PerfilInstrumento.de_dict(p.para_dict())
    assert p2.obter_resposta().avaliar(400.0) == pytest.approx(r.avaliar(400.0))


def test_ler_tabela_com_virgula_decimal():
    t = resposta.ler_tabela_dois_campos(b"lambda;valor\n300,5;1,25\n301,5;2,5\n")
    assert t.iloc[0].tolist() == [300.5, 1.25]
    t = resposta.ler_tabela_dois_campos(b"# cab\n300.5,1.25\n301.5 2.5\n")
    assert t.iloc[1].tolist() == [301.5, 2.5]


# ---------------------------------------------------------------- LTE ----
def test_criterios_lte_ordem_de_grandeza():
    # Ca II 393,37 nm, ΔE 3,15 eV, f 0,68, T 9000 K, ne 1e17 (exemplo de Cristoforetti 2010)
    T = plasma.K_para_eV(9000)
    tau = plasma.tempo_relaxacao(1e17, T, 3.15, 0.68)
    esperado = 6.3e4 / (1e17 * 0.68 * 0.2) * 3.15 * np.sqrt(T) * np.exp(3.15 / T)
    assert tau == pytest.approx(esperado)
    assert 1e-10 < tau < 1e-8                                         # ~ns
    c = plasma.criterios_lte(1e17, T, 3.15, 0.68, 40.078, escala_tempo_s=1e-6, escala_comprimento_mm=1)
    assert c["passa_temporal"] and c["passa_espacial"] and c["passa_mcwhirter"]
    c = plasma.criterios_lte(1e15, T, 3.15, 0.68, 40.078, escala_tempo_s=1e-7)
    assert not c["passa_temporal"]                                    # plasma ralo e rápido


def test_criterio_temporal_com_serie():
    t = np.array([1, 2, 3]) * 1e-6
    c = plasma.criterios_lte(1e17, 0.8, 3.0, 0.5, 63.5, serie_t_s=t, serie_T_eV=[1.0, 0.9, 0.8],
                             serie_ne_cm3=[2e17, 1e17, 6e16])
    assert c["variacao_temporal"] is not None and c["passa_temporal"]


def test_forca_oscilador_cu_324():
    f = plasma.forca_oscilador(324.754, 1.395e8, 4, 2)
    assert f == pytest.approx(0.44, abs=0.01)                         # NIST: f = 0,434


# --------------------------------------------- ALIAS: outliers e CL ----
def test_filtro_outliers_alias():
    eps = np.array([1.0, 0.5, 0.2, 0.01])
    inten = np.array([100.0, 50.0, 20.0, 80.0])                       # a última está somada a outra linha
    m = kdet.filtrar_outliers(eps, inten)
    assert m.tolist() == [True, True, True, False]


def test_prior_e_cl():
    assert kdet.prior_abundancia("Si") == 1.0
    assert kdet.prior_abundancia("Cu") == 0.75
    assert kdet.prior_abundancia("Au") == 0.5
    assert kdet.prior_abundancia("Cu", "nenhum") == 1.0
    cl = kdet.nivel_confianca_alias(0.8, True, 1e4, 30.0, "Cu", "crosta")
    assert cl["CL"] == pytest.approx(0.8 * 1 * 1 * 0.75, rel=1e-6)


def test_densidade_local():
    picos = np.r_[np.linspace(300, 301, 11), np.linspace(400, 410, 3)]
    rho = kdet.densidade_local(picos, [300.5, 405.0], 0.5)
    assert rho[0] == pytest.approx(11.0) and rho[1] == pytest.approx(1.0)


def test_pipeline_tem_cl_e_largura_7():
    cfg = Configuracao(simulador="offline")
    assert cfg.deteccao["largura_min"] == 7
    r = analisar(espectro_sintetico(), ["Cu"], cfg=cfg)
    linha = r["resumo"].iloc[0]
    assert 0 <= linha["CL"] <= 1 and "rho_picos_nm" in linha and "N_outliers" in linha


# ------------------------------------------------------- validação ----
def test_metricas_e_logistica():
    gab = validacao.ler_gabarito(pd.DataFrame({
        "amostra": ["a", "a", "b", "b", "c", "c"], "elemento": ["Cu", "Zn"] * 3,
        "concentracao_pct": [99, 0, 60, 40, 70, 0]}))
    res = {
        "a": pd.DataFrame({"Elemento": ["Cu", "Zn"], "presente": [True, True], "k_rate_det": [0.9, 0.2],
                           "k_sim_sa": [0.95, 0.3], "CL": [0.8, 0.1]}),
        "b": pd.DataFrame({"Elemento": ["Cu", "Zn"], "presente": [True, True], "k_rate_det": [0.8, 0.7],
                           "k_sim_sa": [0.9, 0.8], "CL": [0.7, 0.6]}),
        "c": pd.DataFrame({"Elemento": ["Cu", "Zn"], "presente": [True, False], "k_rate_det": [0.85, 0.1],
                           "k_sim_sa": [0.9, 0.2], "CL": [0.75, 0.05]}),
    }
    tab = validacao.comparar_com_gabarito(res, gab)
    m = validacao.metricas_identificacao(tab)
    assert (m["VP"], m["FP"], m["FN"], m["VN"]) == (4, 1, 0, 1)
    assert m["FP_por_amostra"] == pytest.approx(1 / 3)
    mod = validacao.calibrar_logistica(tab, ["k_rate_det", "k_sim_sa", "CL"], l2=0.1)
    p = validacao.aplicar_logistica(mod, tab)
    assert p[tab["verdade"].to_numpy()].min() > p[~tab["verdade"].to_numpy()].max()
    ic = validacao.bootstrap_metricas(tab, n=50)
    assert set(ic["metrica"]) >= {"precisao", "revocacao"}


# ------------------------------------------- plasma com tudo junto ----
def test_analisar_plasma_com_resposta_stark_e_lte():
    r = analisar(espectro_sintetico(), ["Cu"], cfg=Configuracao(simulador="offline"))
    picos = r["picos"]
    tab = stark.carregar_tabela_stark(pd.DataFrame(
        {"especie": ["Cu I", "Cu I"], "lambda_nm": [515.324, 521.820], "w_nm": [0.01, 0.01],
         "fonte": ["teste", "teste"]}))
    lam = np.linspace(250, 700, 100)
    rp = resposta.RespostaEspectral(lam, np.ones_like(lam), "plana")
    try:
        p = analisar_plasma(picos, ["Cu"], tabela_stark=tab, resposta=rp, atraso_s=1e-6)
    except ValueError as e:      # espectro sintético sem largura nessas linhas
        pytest.skip(str(e))
    assert p["ne_cm3"] > 0 and not p["ne_por_linha"].empty
    assert {"tau_rel_s", "lambda_difusao_mm", "passa_temporal"} <= set(p["lte"].columns)
    assert np.allclose(p["linhas"]["Eficiencia"].dropna(), 1.0)


def test_interface_aba_plasma(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    pasta = tmp_path / "amostra"
    pasta.mkdir()
    escrever_esf(pasta / "0_00.esf", espectro_sintetico())
    app = Path(__file__).resolve().parents[1] / "cflibs" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=120)
    at.run()
    at.text_input(key="entrada_txt").set_value(str(pasta))
    at.selectbox(key="cfg.simulador").set_value("offline")
    at.run()
    [b for b in at.button if "Rodar" in b.label][0].click()
    at.run()
    assert not at.exception, at.exception
    at.radio(key="plasma_modo_ne").set_value("fixa")
    at.run()
    [b for b in at.button if b.label == "Calcular plasma"][0].click()
    at.run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert at.session_state["plasma"]["ne_cm3"] == pytest.approx(1e17)
    assert not at.session_state["plasma"]["lte"].empty


# ------------------------------------------- espectros em texto ----
def test_ler_espectro_csv_de_base_aberta(tmp_path):
    m = espectro_sintetico()
    f = tmp_path / "plibs_z300_teste.csv"
    linhas = ["# cabeçalho qualquer", "wavelength,shot1,shot2"]
    linhas += [f"{w},{i},{1.1 * i}" for w, i in zip(m["Wavelength"], m["Intensidade"])]
    f.write_text("\n".join(linhas), encoding="utf-8")
    from cflibs import io as cio

    ind, conf = cio.ler_conjunto(f)
    assert ind.shape[1] == 3 and len(conf) == 2
    r = analisar(f, ["Cu"], cfg=Configuracao(simulador="offline"))
    assert r["resumo"].iloc[0]["presente"]
    g = tmp_path / "br.txt"   # ponto e vírgula + vírgula decimal, λ em Å
    g.write_text("\n".join(f"{w * 10:.2f};{i:.3f}".replace(".", ",") for w, i in
                           zip(m["Wavelength"], m["Intensidade"])), encoding="utf-8")
    d = cio.ler_espectro_texto(g)
    assert d["Wavelength"].iloc[0] == pytest.approx(m["Wavelength"].min(), abs=1e-2)
