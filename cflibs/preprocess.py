"""Pré-processamento: reamostragem PCHIP, remoção de fundo e redução de ruído.

Corresponde às células "PchipInterpolator", "Correção de Linha de Base" e
"Savitzky-Golay" do notebook. A ordem das etapas é a do notebook:

1. :func:`reamostrar_pchip` – aumenta a resolução 5x sem criar máximos falsos
   (Fritsch & Carlson, 1980; Dossiê §3.1);
2. :func:`remover_fundo_tophat` – remove o contínuo (bremsstrahlung) com
   *white top-hat* morfológico, ``size=120`` (Dossiê §3.1);
3. :func:`reduzir_ruido_wavelet` – limiar rígido (*hard*) com wavelet ``sym8``
   e limiar universal de Donoho & Johnstone (1994), atenuado por 0,3;
4. :func:`suavizar_savgol` – polimento Savitzky-Golay (Savitzky & Golay, 1964).

Todas as funções devolvem intensidades não negativas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import white_tophat
from scipy.signal import savgol_filter

__all__ = [
    "reamostrar_pchip",
    "remover_fundo_tophat",
    "reduzir_ruido_wavelet",
    "suavizar_savgol",
    "pre_processar",
]


def reamostrar_pchip(x, y, fator: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Reamostra o espectro numa grade uniforme ``fator`` vezes mais densa.

    O interpolador PCHIP preserva a monotonicidade local e, portanto, não cria
    máximos que não existam nos dados (problema observado com spline e Akima
    em ~360 nm e ~613 nm, Dossiê §3.1).

    Parameters
    ----------
    x, y : array_like
        Comprimento de onda (nm) e intensidade. ``x`` não precisa estar
        ordenado; valores repetidos são agregados pela média.
    fator : int, default 5
        Multiplicador do número de pontos.

    Returns
    -------
    x_novo, y_novo : numpy.ndarray
        Grade uniforme e intensidade interpolada (>= 0).
    """
    s = pd.Series(np.asarray(y, float), index=np.asarray(x, float))
    s = s[~np.isnan(s.values)].groupby(level=0).mean().sort_index()
    xs, ys = s.index.values, s.values
    pchip = PchipInterpolator(xs, ys)
    x_novo = np.linspace(xs.min(), xs.max(), len(xs) * fator)
    y_novo = np.maximum(0, np.nan_to_num(pchip(x_novo)))
    return x_novo, y_novo


def remover_fundo_tophat(y, tamanho: int = 120) -> np.ndarray:
    """Remove o fundo contínuo com a transformada *white top-hat*.

    ``y - abertura(y)``: o elemento estruturante plano de ``tamanho`` pontos
    estima a envoltória inferior (fundo) e a diferença preserva picos mais
    estreitos que ele.

    Parameters
    ----------
    y : array_like
        Intensidade.
    tamanho : int, default 120
        Largura do elemento estruturante em pontos da grade (valor do Dossiê).
        Na grade PCHIP 5x do ARYELLE, 120 pontos ≈ 0,1 a 0,3 nm.
    """
    return white_tophat(np.asarray(y, float), size=tamanho)


def reduzir_ruido_wavelet(
    y,
    wavelet: str = "sym8",
    nivel_sigma: int = 2,
    fator_limiar: float = 0.3,
    modo: str = "hard",
    nivel_decomposicao: int | None = None,
) -> np.ndarray:
    """Reduz ruído por limiarização de coeficientes wavelet.

    O ruído é estimado pela mediana absoluta (MAD) dos coeficientes de detalhe,
    ``sigma = mediana(|d|)/0,6745``, e o limiar universal é
    ``sigma * sqrt(2 ln N)`` (Donoho & Johnstone, 1994), multiplicado por
    ``fator_limiar`` para ser menos agressivo, como no notebook.

    Parameters
    ----------
    y : array_like
        Intensidade (normalmente já sem fundo).
    wavelet : str, default 'sym8'
    nivel_sigma : int, default 2
        Usa ``coeffs[-nivel_sigma]`` para estimar o ruído (no notebook a
        variável se chama ``level``).
    fator_limiar : float, default 0.3
        Atenuação do limiar universal.
    modo : {'hard', 'soft'}, default 'hard'
        Limiar rígido preserva a amplitude dos picos (Dossiê §3.1).
    nivel_decomposicao : int, optional
        Profundidade da decomposição. ``None`` (padrão do notebook) usa o
        máximo permitido pelo comprimento do sinal.

    Returns
    -------
    numpy.ndarray
        Sinal reconstruído com o mesmo comprimento de ``y`` (pode ter valores
        negativos; o corte em zero é feito em :func:`pre_processar`).
    """
    y = np.asarray(y, float)
    coeffs = pywt.wavedec(y, wavelet, mode="periodization", level=nivel_decomposicao)
    sigma = np.median(np.abs(coeffs[-nivel_sigma])) / 0.6745
    limiar = sigma * np.sqrt(2 * np.log(len(y))) * fator_limiar
    coeffs[1:] = [pywt.threshold(c, value=limiar, mode=modo) for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet, mode="periodization")[: len(y)]


def suavizar_savgol(y, janela: int = 7, ordem: int = 4) -> np.ndarray:
    """Polimento Savitzky-Golay, com corte em zero.

    Parameters
    ----------
    janela : int, default 7
        Dossiê (§3.1): janela curta (5 a 7) e ordem 4 para não achatar linhas
        estreitas. O notebook usava 31/3, que reduz a altura de uma linha de
        0,06 nm em ~6 % a mais (ver ``tests/test_preprocess.py``).
    ordem : int, default 4
    """
    return np.clip(savgol_filter(np.asarray(y, float), janela, ordem), 0, None)


def pre_processar(
    medias: pd.DataFrame,
    fator_pchip: int = 5,
    tamanho_tophat: int = 120,
    wavelet_kw: dict | None = None,
    savgol_janela: int = 7,
    savgol_ordem: int = 4,
) -> pd.DataFrame:
    """Executa toda a cadeia de pré-processamento.

    Parameters
    ----------
    medias : pandas.DataFrame
        Colunas ``Wavelength`` e ``Intensidade`` (``medias.csv``).
    fator_pchip, tamanho_tophat, savgol_janela, savgol_ordem
        Ver as funções de cada etapa.
    wavelet_kw : dict, optional
        Argumentos extras de :func:`reduzir_ruido_wavelet`.

    Returns
    -------
    pandas.DataFrame
        ``Wavelength``, ``Intensidade_Original`` (PCHIP, sem filtro),
        ``Intensidade_Suavizada`` (top-hat + wavelet) e ``Intensidade_Savgol``.
        Reúne ``espectro_linear.csv`` e ``espectro_filtrado.csv`` do notebook.
    """
    x, y = reamostrar_pchip(medias["Wavelength"], medias["Intensidade"], fator_pchip)
    y_fundo = remover_fundo_tophat(y, tamanho_tophat)
    y_wav = np.clip(reduzir_ruido_wavelet(y_fundo, **(wavelet_kw or {})), 0, None)
    y_sg = suavizar_savgol(y_wav, savgol_janela, savgol_ordem)
    return pd.DataFrame({
        "Wavelength": x,
        "Intensidade_Original": y,
        "Intensidade_Suavizada": y_wav,
        "Intensidade_Savgol": y_sg,
    })
