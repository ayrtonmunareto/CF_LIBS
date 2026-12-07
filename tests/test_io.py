import numpy as np

from cflibs import io
from conftest import escrever_esf, espectro_sintetico


def test_ler_esf_metadados(tmp_path, sintetico):
    f = tmp_path / "0_00.esf"
    escrever_esf(f, sintetico)
    meta, dados = io.ler_esf(f)
    assert meta["spectrometer name"] == "ARYELLE"
    assert meta["delay time"] == 300000
    assert len(dados) == len(sintetico)
    assert list(dados.columns) == ["Wavelength", "Pixel", "Intensidade", "Ordem"]


def test_conjunto_e_media(tmp_path):
    pasta = tmp_path / "t 0,5 us"
    pasta.mkdir()
    esp = [espectro_sintetico(seed=s) for s in range(3)]
    for k, df in enumerate(esp):
        escrever_esf(pasta / f"0_0{k}.esf", df)
    ind, med, cfg = io.processar_espectros(tmp_path)
    assert ind.shape[1] == 4  # Wavelength + 3 arquivos
    assert list(ind.columns[1:]) == ["t 0,5 us_0_00", "t 0,5 us_0_01", "t 0,5 us_0_02"]
    esperado = np.mean([d.Intensidade.values for d in esp], axis=0)
    np.testing.assert_allclose(med.Intensidade.values, esperado)
    resumo = io.resumo_configuracoes(cfg)
    assert "0.3" in resumo.set_index("Parametro").loc["Atraso do ICCD (delay time)", "Valor"]


def test_interpulso_do_nome():
    assert io.nome_amostra_da_pasta("t 0,5 us") == {"interpulso_us": 0.5}
