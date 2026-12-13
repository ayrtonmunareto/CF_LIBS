"""Detecção de picos pela segunda derivada e ajuste Lorentziano múltiplo.

Corresponde às células "Identificação dos Picos", "Curvas Lorentzianas" e
"Picos do simulado" do notebook.

Física
------
Em LIBS, o alargamento Stark domina o perfil das linhas e é bem descrito por
uma Lorentziana (Griem, 1974; Konjević, 1999):

    L(λ) = A · γ² / ((λ − λ0)² + γ²),     área = A·π·γ,   γ = FWHM/2.

O ajuste é feito por região de confiança refletiva (``scipy.optimize.curve_fit``
com limites, método ``'trf'``), agrupando picos a menos de 0,5 nm (ombros).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths, savgol_filter

__all__ = [
    "detectar_picos",
    "filtrar_por_fwhm",
    "lorentziana",
    "soma_lorentzianas",
    "agrupar_picos",
    "ajustar_lorentzianas",
]


def detectar_picos(
    x,
    sinal_busca,
    sinal_real=None,
    janela_derivada: int = 13,
    ordem: int = 3,
    altura_rel: float = 0.005,
    proeminencia_rel: float = 0.01,
    largura_min: int | None = 7,
    distancia: int = 5,
    zerar_negativos: bool = False,
    sinal_largura=None,
    refino: int = 5,
    ruido: float | None = None,
) -> pd.DataFrame:
    """Detecta picos nos máximos de ``-d²I/dλ²``.

    A segunda derivada (Savitzky-Golay, ``deriv=2``) separa linhas parcialmente
    sobrepostas, que aparecem como mínimos distintos da derivada mesmo quando o
    espectro mostra um único máximo com "ombro".

    Parameters
    ----------
    x : array_like
        Comprimento de onda em grade uniforme (nm).
    sinal_busca : array_like
        Sinal filtrado usado para a derivada e para o FWHM.
    sinal_real : array_like, optional
        Sinal de onde a intensidade do pico é lida (no notebook, o espectro
        PCHIP sem filtro). Padrão: ``sinal_busca``.
    janela_derivada, ordem : int
        Parâmetros do filtro SG da derivada (notebook: 13 e 3 para o
        experimental; 9 e 3 para o simulado).
    altura_rel, proeminencia_rel : float
        Limiares relativos ao máximo de ``-d²I/dλ²`` (0,5 % e 1 %).
    largura_min : int or None
        Largura mínima em pontos do pico na derivada (7 no experimental desde
        a v0.5; o notebook usava 9, que descartava Cu I 296,12 nm com
        SNR 618; ``None`` no simulado).
    distancia : int
        Distância mínima entre picos em pontos (5 no experimental, 11 no simulado).
    zerar_negativos : bool, default False
        Zera os valores negativos de ``-d²I/dλ²`` antes da busca (usado no
        simulado).
    sinal_largura : array_like, optional
        Sinal usado para medir o FWHM. Padrão: ``sinal_busca``.
    refino : int, default 5
        Raio (pontos) da busca do máximo local antes de medir o FWHM.
    ruido : float, optional
        Desvio-padrão do ruído para a coluna ``SNR``. Padrão: estimado pela
        MAD das diferenças de ``sinal_real``. O SNR é ``sinal_busca`` no pico
        (sem fundo) dividido pelo ruído.

    Returns
    -------
    pandas.DataFrame
        ``Wavelength``, ``Intensidade``, ``FWHM_nm``, ``SNR`` e ``Indice``
        (posição na grade), ordenado por comprimento de onda.
    """
    x = np.asarray(x, float)
    busca = np.asarray(sinal_busca, float)
    real = busca if sinal_real is None else np.asarray(sinal_real, float)
    passo = float(np.median(np.diff(x)))

    deteccao = -savgol_filter(busca, janela_derivada, ordem, deriv=2)
    if zerar_negativos:
        deteccao = np.where(deteccao < 0, 0, deteccao)
    maximo = np.max(deteccao)
    idx, _ = find_peaks(
        deteccao,
        height=maximo * altura_rel,
        prominence=maximo * proeminencia_rel,
        width=largura_min,
        distance=distancia,
    )
    larg = busca if sinal_largura is None else np.asarray(sinal_largura, float)
    # O máximo de -d²I/dλ² pode cair 1 ou 2 pontos ao lado do máximo do sinal;
    # peak_widths exige um máximo local e devolvia FWHM = 0 nesses casos
    # (ex.: Cu 324,75 nm). Procura o máximo do sinal a ±refino pontos.
    idx_larg = _refinar_maximo(larg, idx, refino)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        larguras = peak_widths(larg, idx_larg, rel_height=0.5)[0] * passo
    if ruido is None:
        ruido = _ruido_mad(real)
    df = pd.DataFrame({
        "Wavelength": x[idx],
        "Intensidade": real[idx],
        "FWHM_nm": larguras,
        "SNR": busca[idx] / ruido if ruido > 0 else np.inf,
        "Indice": idx,
    })
    return df.sort_values("Wavelength").reset_index(drop=True)


def _refinar_maximo(y, idx, raio: int):
    y = np.asarray(y, float)
    out = np.array(idx, dtype=int)
    for k, i in enumerate(idx):
        a, b = max(0, i - raio), min(len(y), i + raio + 1)
        out[k] = a + int(np.argmax(y[a:b]))
    return out


def _ruido_mad(y) -> float:
    """Desvio-padrão do ruído pela MAD das diferenças de primeira ordem."""
    d = np.diff(np.asarray(y, float))
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))


def filtrar_por_fwhm(
    picos: pd.DataFrame,
    fracao_fortes: float = 0.20,
    fator_min: float = 0.3,
    fator_max: float = 3.0,
    intensidade_soberana: float = 0.05,
) -> pd.DataFrame:
    """Filtro dinâmico de largura descrito no Dossiê (§3.2).

    A referência é a mediana do FWHM dos ``fracao_fortes`` picos mais intensos.
    Picos com FWHM fora de ``[fator_min, fator_max] × referência`` são
    descartados, exceto os que têm intensidade acima de
    ``intensidade_soberana × máximo`` (regra da intensidade soberana, para não
    perder linhas fortes alargadas por efeito Stark, como Cu 324,75 nm).

    Os fatores ``fator_min`` e ``fator_max`` não estão no Dossiê e foram
    escolhidos aqui; ajuste-os se necessário.

    Returns
    -------
    pandas.DataFrame
        Os picos mantidos, com a coluna booleana ``Soberano``.
    """
    if picos.empty:
        return picos.assign(Soberano=pd.Series(dtype=bool))
    n = max(1, int(np.ceil(len(picos) * fracao_fortes)))
    ref = picos.nlargest(n, "Intensidade")["FWHM_nm"].median()
    soberano = picos["Intensidade"] > intensidade_soberana * picos["Intensidade"].max()
    ok = picos["FWHM_nm"].between(fator_min * ref, fator_max * ref)
    return picos[ok | soberano].assign(Soberano=soberano[ok | soberano]).reset_index(drop=True)


def lorentziana(x, amp, cen, wid):
    """Lorentziana de amplitude ``amp``, centro ``cen`` e meia largura ``wid`` (HWHM)."""
    return (amp * wid**2) / ((x - cen) ** 2 + wid**2)


def soma_lorentzianas(x, *params):
    """Soma de Lorentzianas; ``params`` = (amp, cen, wid) × n [+ (a, b) da reta]."""
    x = np.asarray(x, float)
    y = np.zeros_like(x)
    n3 = len(params) - (len(params) % 3)
    for i in range(0, n3, 3):
        y = y + lorentziana(x, *params[i:i + 3])
    if len(params) % 3 == 2:  # intercepto linear local (Dossiê §3.2)
        a, b = params[-2:]
        y = y + a + b * (x - x.mean())
    return y


def agrupar_picos(posicoes, tolerancia: float = 0.5) -> list[list[int]]:
    """Agrupa índices de picos vizinhos a menos de ``tolerancia`` nm (ombros).

    ``posicoes`` deve estar em ordem crescente.
    """
    grupos: list[list[int]] = []
    for i, p in enumerate(posicoes):
        if grupos and p - posicoes[grupos[-1][-1]] <= tolerancia:
            grupos[-1].append(i)
        else:
            grupos.append([i])
    return grupos


def ajustar_lorentzianas(
    x,
    y,
    picos: pd.DataFrame,
    col_x: str = "Wavelength",
    col_y: str = "Intensidade",
    col_fwhm: str = "FWHM_nm",
    tolerancia_grupo: float = 0.5,
    margem: float = 1.0,
    desloc_max: float = 0.1,
    amp_lim: tuple[float, float] = (0.5, 1.2),
    hwhm_min: float = 0.005,
    hwhm_max_abs: float | None = 0.08,
    hwhm_max_rel: float = 1.5,
    hwhm_padrao: float = 0.03,
    fundo_linear: bool = True,
) -> pd.DataFrame:
    """Ajusta somas de Lorentzianas aos grupos de picos e calcula as áreas.

    Parameters
    ----------
    x, y : array_like
        Espectro ao qual o ajuste é feito (no notebook, ``medias.csv``).
    picos : pandas.DataFrame
        Picos detectados, ordenados por comprimento de onda.
    col_x, col_y, col_fwhm : str
        Nomes das colunas de posição, intensidade e FWHM em ``picos``.
    tolerancia_grupo : float, default 0.5
        Distância máxima (nm) para dois picos serem ajustados juntos.
    margem : float, default 1.0
        Janela de ajuste: do primeiro pico − margem ao último + margem (nm).
    desloc_max : float, default 0.1
        Deslocamento máximo do centro (nm). Notebook: 0,1 (exp.), 0,2 (sim.).
    amp_lim : (float, float), default (0.5, 1.2)
        Limites da amplitude relativos à intensidade detectada
        (notebook: 0,5–1,2 exp., 0,5–1,5 sim.).
    hwhm_min : float, default 0.005
        Meia largura mínima (nm), limite instrumental.
    hwhm_max_abs : float or None, default 0.08
        Teto absoluto da meia largura (nm). ``None`` desliga.
    hwhm_max_rel : float, default 1.5
        Teto relativo: ``hwhm_max_rel × FWHM_detectado/2``.
    hwhm_padrao : float, default 0.03
        Chute inicial quando o FWHM detectado é zero.
    fundo_linear : bool, default True
        Inclui reta local ``a + b·(λ − λ̄)`` no ajuste, como descrito no
        Dossiê §3.2. O notebook não tinha esse termo; com ele, o fundo
        contínuo não é somado à área da linha quando o ajuste é feito no
        espectro bruto.

    Returns
    -------
    pandas.DataFrame
        Cópia de ``picos`` com ``Area_Lorentziana``, ``Intensidade_Fit``,
        ``FWHM_Fit``, ``Centro_Fit`` e ``Ajuste_OK``.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ordem = np.argsort(x)
    x, y = x[ordem], y[ordem]
    out = picos.copy().reset_index(drop=True)
    for col in ("Area_Lorentziana", "Intensidade_Fit", "FWHM_Fit", "Centro_Fit"):
        out[col] = 0.0
    out["Ajuste_OK"] = False
    px = out[col_x].to_numpy(float)
    py = out[col_y].to_numpy(float)
    pf = out[col_fwhm].to_numpy(float)

    for grupo in agrupar_picos(px, tolerancia_grupo):
        m = (x >= px[grupo[0]] - margem) & (x <= px[grupo[-1]] + margem)
        xj, yj = x[m], y[m]
        if len(xj) < 5:
            continue
        p0, lo, hi = [], [], []
        for i in grupo:
            amp, cen = max(py[i], 1e-12), px[i]
            wid = pf[i] / 2 if pf[i] > 0 else hwhm_padrao
            wmax = wid * hwhm_max_rel
            if hwhm_max_abs is not None:
                wmax = min(wmax, hwhm_max_abs)
            wmax = max(wmax, hwhm_min * 1.01)
            wid = float(np.clip(wid, hwhm_min, wmax))
            p0 += [amp, cen, wid]
            # Com fundo linear, parte da intensidade detectada é fundo; o piso
            # da amplitude é liberado para zero.
            lo += [0.0 if fundo_linear else amp * amp_lim[0], cen - desloc_max, hwhm_min]
            hi += [amp * amp_lim[1], cen + desloc_max, wmax]
        if fundo_linear:
            base = float(np.percentile(yj, 10))
            amp_ref = max(abs(base), float(np.max(np.abs(yj))), 1.0)
            p0 += [base, 0.0]
            lo += [-amp_ref, -10 * amp_ref]
            hi += [amp_ref, 10 * amp_ref]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(soma_lorentzianas, xj, yj, p0=p0,
                                    bounds=(lo, hi), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        for j, i in enumerate(grupo):
            amp, cen, wid = popt[3 * j:3 * j + 3]
            out.loc[i, ["Area_Lorentziana", "Intensidade_Fit", "FWHM_Fit", "Centro_Fit"]] = (
                amp * np.pi * wid, amp, 2 * wid, cen)
            out.loc[i, "Ajuste_OK"] = True
    return out
