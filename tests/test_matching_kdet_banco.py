import numpy as np
import pandas as pd
import pytest

from cflibs import database, kdet, matching


@pytest.fixture
def sim():
    return pd.DataFrame({"wavelength": [324.75, 327.40, 510.55], "intensity": [1.0, 0.5, 0.1]})


@pytest.fixture
def exp():
    return pd.DataFrame({"Wavelength": [324.78, 327.30, 327.45, 600.0],
                         "Intensidade": [200.0, 80.0, 120.0, 50.0]})


def test_correlacao_e_ambiguidade(sim, exp):
    pares = matching.correlacionar_picos(sim, exp, 0.2)
    assert len(pares) == 3
    final, amb = matching.resolver_ambiguidades(pares)
    assert len(final) == 2
    assert set(amb.Simulado_nm) == {327.40}
    linha = final.set_index("Simulado_nm").loc[327.40]
    assert linha.Experimental_nm == 327.45 and linha.Origem == "automatico"


def test_escolhas_do_operador(sim, exp):
    pares = matching.correlacionar_picos(sim, exp, 0.2)
    final, _ = matching.resolver_ambiguidades(pares, escolhas={327.40: 1})
    assert final.set_index("Simulado_nm").loc[327.40, "Experimental_nm"] == 327.30
    final, _ = matching.resolver_ambiguidades(pares, escolhas={327.40: None})
    assert 327.40 not in set(final.Simulado_nm)
    esp = pd.DataFrame({"Wavelength": [327.0, 327.35, 327.7], "Intensidade": [1.0, 99.0, 2.0]})
    final, _ = matching.resolver_ambiguidades(pares, escolhas={327.40: 327.36}, espectro=esp)
    assert final.set_index("Simulado_nm").loc[327.40, "Intensidade_Exp"] == 99.0


def test_escala_pula_par_autoabsorvido():
    corr = pd.DataFrame({
        "Experimental_nm": [324.75, 327.40, 521.8],
        "Intensidade_Exp": [100.0, 90.0, 45.0],   # 324 autoabsorvida
        "Intensidade_Sim": [1.0, 0.5, 0.25],
    })
    r = matching.ajustar_escala_por_razao(corr, 0.2)
    assert r["encontrado"] and r["par"] == (327.40, 521.8)
    assert r["fator"] == pytest.approx(180.0)


def test_kdet_alias_formula():
    corr = pd.DataFrame({"Simulado_nm": [1.0, 2.0], "Intensidade_Sim": [1.0, 0.5],
                         "Experimental_nm": [1.1, 2.0], "Intensidade_Exp": [2.0, 1.0],
                         "Erro_Absoluto": [0.1, 0.0]})
    sim = pd.DataFrame({"wavelength": [1.0, 2.0, 3.0], "intensity": [1.0, 0.5, 0.5]})
    r = kdet.kdet_alias(corr, sim, (0, 5), delta_lambda=0.2)
    assert r["k_sim"] == pytest.approx(1.0)
    assert r["k_rate"] == pytest.approx(0.75)
    assert r["k_shift"] == pytest.approx((0.5 * 1 + 1.0 * 0.5) / 1.5)
    assert r["k_det_alias"] == pytest.approx(0.75 * (r["k_shift"] / 2 + 0.5 * 1.0))


def test_kdet_projeto_perfeito():
    sim = pd.DataFrame({"wavelength": [1.0, 2.0, 3.0], "intensity": [1.0, 0.5, 0.2],
                        "FWHM": [0.05] * 3, "Area_Lorentziana": [1.0, 0.5, 0.2]})
    exp = pd.DataFrame({"Wavelength": [1.0, 2.0, 3.0], "FWHM_Fit": [0.05] * 3,
                        "FWHM_nm": [0.05] * 3, "Area_Lorentziana": [10.0, 5.0, 2.0]})
    corr = pd.DataFrame({"Simulado_nm": [1.0, 2.0, 3.0], "Intensidade_Sim": [1.0, 0.5, 0.2],
                         "Experimental_nm": [1.0, 2.0, 3.0], "Intensidade_Exp": [10.0, 5.0, 2.0],
                         "Erro_Absoluto": [0.0] * 3})
    r = kdet.kdet_projeto(corr, sim, exp)
    assert r["k_det"] == pytest.approx(1.0)
    assert r["S_W"] == pytest.approx(1.0)


def test_banco_regras():
    corr_cu = pd.DataFrame({"Experimental_nm": [324.78, 327.42], "Intensidade_Exp": [10.0, 5.0]})
    banco, conf = database.salvar_confirmados(pd.DataFrame(), corr_cu, "Cu")
    assert list(banco.Elemento) == ["Cu", "Cu"] and conf.empty
    corr_fe = pd.DataFrame({"Experimental_nm": [324.80], "Intensidade_Exp": [9.0]})
    b2, conf = database.salvar_confirmados(banco, corr_fe, "Fe")
    assert conf.Decisao.tolist() == ["pendente"] and "Fe" not in set(b2.Elemento)
    b3, _ = database.salvar_confirmados(banco, corr_fe, "Fe", decisoes={324.80: "ambos"})
    assert sorted(b3.Elemento) == ["Cu", "Cu", "Fe"]
    b4, _ = database.salvar_confirmados(banco, corr_fe, "Fe", decisoes={324.80: "substituir"})
    assert sorted(b4.Elemento) == ["Cu", "Fe"]
    picos = pd.DataFrame({"Wavelength": [324.79, 400.0], "Intensidade": [1.0, 2.0]})
    b5 = database.adicionar_desconhecidos(banco, picos)
    assert b5.set_index("Wavelength_Exp").loc[400.0, "Elemento"] == "Desconhecido"
    assert len(b5) == 3


def test_s_largura_celula_39():
    # |0,05-0,05|/0,05 = 0 e |0,10-0,05|/0,10 = 0,5 -> S_W = 1 - 0,25
    assert kdet._s_largura([0.05, 0.05], [0.05, 0.10]) == pytest.approx(0.75)
    assert kdet._s_largura([0.0], [0.05]) == 0.0


def test_pesos_padrao_somam_um():
    assert sum(kdet.PESOS_PADRAO.values()) == pytest.approx(1.0)
    assert kdet.PESOS_PADRAO["S_W"] == pytest.approx(0.10)


def test_marca_linha_autoabsorvida():
    corr = pd.DataFrame({
        "Experimental_nm": [324.75, 327.40, 521.8],
        "Intensidade_Exp": [100.0, 90.0, 45.0],   # 324 deveria ser 2x a 327
        "Intensidade_Sim": [1.0, 0.5, 0.25],
    })
    r = matching.ajustar_escala_por_razao(corr, 0.2)
    assert r["suspeitas_autoabsorcao"] == [324.75]
