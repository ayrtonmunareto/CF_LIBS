import numpy as np

from cflibs import peaks as pk
from cflibs import preprocess as pp
from conftest import LINHAS


def _picos(sintetico):
    f = pp.pre_processar(sintetico)
    return pk.detectar_picos(f.Wavelength, f.Intensidade_Savgol, f.Intensidade_Original)


def test_detecta_todas_as_linhas(sintetico):
    p = _picos(sintetico)
    for c, _ in LINHAS:
        assert np.min(np.abs(p.Wavelength - c)) < 0.01, c
    assert (p.FWHM_nm > 0).all()


def test_fwhm_aproximado(sintetico):
    p = _picos(sintetico)
    forte = p.loc[(p.Wavelength - 324.754).abs().idxmin()]
    assert 0.03 < forte.FWHM_nm < 0.10  # verdadeiro: 0,06 nm


def test_area_lorentziana(sintetico):
    p = _picos(sintetico)
    p = pk.ajustar_lorentzianas(sintetico.Wavelength, sintetico.Intensidade, p)
    forte = p.loc[(p.Wavelength - 324.754).abs().idxmin()]
    area_real = 1e5 * np.pi * 0.03
    assert forte.Ajuste_OK
    assert abs(forte.Area_Lorentziana / area_real - 1) < 0.10
    assert abs(forte.FWHM_Fit - 0.06) < 0.01


def test_agrupar_ombros():
    assert pk.agrupar_picos([1.0, 1.3, 1.7, 3.0], 0.5) == [[0, 1, 2], [3]]


def test_soma_lorentzianas_com_reta():
    x = np.linspace(0, 1, 11)
    y = pk.soma_lorentzianas(x, 1.0, 0.5, 0.1, 2.0, 0.0)
    np.testing.assert_allclose(y, pk.lorentziana(x, 1.0, 0.5, 0.1) + 2.0)


def test_filtro_fwhm_intensidade_soberana():
    import pandas as pd
    p = pd.DataFrame({"Wavelength": [1, 2, 3, 4, 5], "Intensidade": [100, 90, 80, 2, 1],
                      "FWHM_nm": [0.05, 0.05, 0.5, 0.5, 0.05]})
    f = pk.filtrar_por_fwhm(p, fracao_fortes=0.4)
    # 3 nm: largo mas intenso (soberano) fica; 4 nm: largo e fraco sai
    assert list(f.Wavelength) == [1, 2, 3, 5]
