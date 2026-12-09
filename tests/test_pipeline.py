import os
from pathlib import Path

import pytest

from cflibs.cli import main
from cflibs.pipeline import Configuracao, analisar
from conftest import escrever_esf, espectro_sintetico

DADOS_COBRE = Path(os.environ.get("CFLIBS_DADOS_COBRE", "/mnt/project-files/dados/Cobre_amostra.rar"))


def test_pipeline_sintetico_offline(tmp_path, sintetico):
    r = analisar(sintetico, ["Cu"], saida=tmp_path, cfg=Configuracao(simulador="offline"))
    res = r["resumo"].iloc[0]
    assert res["n_correlacionadas"] >= 3
    assert res["k_det_alias"] > 0.5
    for nome in ["medias.csv", "espectro_filtrado.csv", "picos.csv", "correlacao_picos_Cu.csv",
                 "banco_picos_identificados.csv", "resumo_kdet.csv"]:
        assert (tmp_path / nome).exists(), nome


def test_cli_offline(tmp_path):
    pasta = tmp_path / "amostra"
    pasta.mkdir()
    for s in range(2):
        escrever_esf(pasta / f"0_0{s}.esf", espectro_sintetico(seed=s))
    assert main(["analisar", str(tmp_path), "-e", "Cu", "--simulador", "offline",
                 "-o", str(tmp_path / "res")]) == 0
    assert (tmp_path / "res" / "picos.csv").exists()


@pytest.mark.skipif(not DADOS_COBRE.exists(), reason="dados reais de cobre não disponíveis")
def test_dados_reais_cobre(tmp_path):
    r = analisar(DADOS_COBRE, ["Cu"], saida=tmp_path, cfg=Configuracao(simulador="offline"))
    assert len(r["configuracoes"]) == 13
    assert len(r["picos"]) > 100
    corr = r["por_elemento"]["Cu"]["correlacao"]
    # as duas linhas ressonantes de Cu I precisam ser encontradas
    for linha in (324.754, 327.396):
        assert (corr.Simulado_nm - linha).abs().min() < 0.01
    assert r["resumo"].iloc[0]["k_det_alias"] > 0.5


@pytest.mark.skipif(not DADOS_COBRE.exists(), reason="dados reais de cobre não disponíveis")
def test_plasma_cobre(tmp_path):
    from cflibs import plots
    from cflibs.pipeline import analisar_plasma

    r = analisar(DADOS_COBRE, ["Cu"], cfg=Configuracao(simulador="offline"))
    p = analisar_plasma(r["picos"], ["Cu"], ne_cm3=1e17, saida=tmp_path)
    # Cu em LIBS: T de excitação tipicamente entre 0,5 e 1,5 eV
    assert 0.5 < p["boltzmann"].T_eV < 1.5
    assert 0.0 < p["deslocamento_nm"]["Cu"] < 0.1
    assert p["composicao"]["frac_atomica"].sum() == pytest.approx(1.0)
    assert not p["linhas"].set_index("wavelength_nm").loc[324.754, "Usada_Boltzmann"]
    plots.figura_boltzmann(p["boltzmann"], p["linhas"])
    r["picos"].to_csv(tmp_path / "picos.csv", index=False)
    assert main(["plasma", str(tmp_path / "picos.csv"), "-e", "Cu", "--ne", "1e17",
                 "-o", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "composicao.csv").exists()


def test_triagem_ordena_e_registra_falhas(tmp_path, sintetico, monkeypatch):
    import pandas as pd

    from cflibs import pipeline, simulation
    from cflibs.pipeline import triagem

    real = pipeline._simular

    def falso(el, lmin, lmax, cfg, Te_eV=None):
        if el == "Xx":  # elemento fictício com linhas onde o espectro não tem nada
            x = pd.Series(range(int(lmin) * 100, int(lmax) * 100)) / 100
            lin = pd.DataFrame({"wavelength_nm": [350.0, 450.0], "Aki": [1e8, 1e8],
                                "gk": [2, 2], "Ek_eV": [3.5, 3.0]})
            return simulation.simular_por_linhas(lin, lmin, lmax)
        return real(el, lmin, lmax, cfg, Te_eV)

    monkeypatch.setattr(pipeline, "_simular", falso)
    r = triagem(sintetico, ["Xx", "Cu", "Zz"], saida=tmp_path,
                cfg=Configuracao(simulador="offline"))
    assert r["presentes"] == ["Cu"]
    assert list(r["resumo"]["Elemento"]) == ["Cu", "Xx"]          # ordenado por k_det
    assert list(r["falhas"]["Elemento"]) == ["Zz"]                # sem dados: não para
    assert set(r["banco"]["Elemento"]) <= {"Cu", "Desconhecido"}  # só presentes no banco
    assert (tmp_path / "elementos_nao_testados.csv").exists()


def test_cli_triagem(tmp_path, sintetico):
    pasta = tmp_path / "amostra"
    pasta.mkdir()
    escrever_esf(pasta / "0_00.esf", sintetico)
    assert main(["triagem", str(tmp_path), "-c", "Cu", "Fe", "--simulador", "offline",
                 "-o", str(tmp_path / "res")]) == 0
