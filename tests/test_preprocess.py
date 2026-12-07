import numpy as np
from scipy.signal import argrelmax

from cflibs import preprocess as pp


def test_pchip_nao_cria_maximos(sintetico):
    x, y = sintetico.Wavelength.values, sintetico.Intensidade.values
    xn, yn = pp.reamostrar_pchip(x, y, 5)
    assert len(xn) == 5 * len(x)
    assert (yn >= 0).all()
    # cada máximo local da curva nova está a menos de um passo de um máximo original
    passo = x[1] - x[0]
    max_orig = x[argrelmax(y)[0]]
    for m in xn[argrelmax(yn)[0]]:
        assert np.min(np.abs(max_orig - m)) <= passo


def test_tophat_remove_fundo(sintetico):
    _, y = pp.reamostrar_pchip(sintetico.Wavelength, sintetico.Intensidade, 5)
    sem_fundo = pp.remover_fundo_tophat(y, 120)
    assert np.median(sem_fundo) < 0.1 * np.median(y)


def _altura(f, col, c=324.754):
    i = int(np.argmin(np.abs(f.Wavelength - c)))
    return f[col].iloc[i - 10:i + 10].max()


def test_cadeia_preserva_altura(sintetico):
    f = pp.pre_processar(sintetico)  # SG 7/4 (Dossiê)
    # o filtrado (sem fundo) deve manter >= 93 % da altura do original
    assert _altura(f, "Intensidade_Savgol") > 0.93 * _altura(f, "Intensidade_Original")
    assert (f[["Intensidade_Original", "Intensidade_Suavizada", "Intensidade_Savgol"]] >= 0).all().all()


def test_savgol_curto_achata_menos(sintetico):
    curto = pp.pre_processar(sintetico, savgol_janela=7, savgol_ordem=4)
    longo = pp.pre_processar(sintetico, savgol_janela=31, savgol_ordem=3)
    assert _altura(curto, "Intensidade_Savgol") > _altura(longo, "Intensidade_Savgol")
