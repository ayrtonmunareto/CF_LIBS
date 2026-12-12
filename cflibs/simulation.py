"""Espectro teórico: simLIBS (NIST LIBS) ou simulação offline por lista de linhas.

Corresponde às células "Gerar amostra simulada" e "Picos do simulado".

* :func:`simular_simlibs` chama o pacote ``simLIBS`` (PyPI), que consulta
  o *NIST LIBS Database* (precisa de internet com acesso a physics.nist.gov);
* :func:`simular_por_linhas` gera um espectro em equilíbrio termodinâmico
  local (LTE) a partir de uma tabela de linhas (λ, A_ki, g_k, E_k), sem rede.
  É a mesma equação de Boltzmann usada depois no CF-LIBS (Ciucci et al., 1999;
  Tognoni et al., 2010):

      I_ki ∝ (g_k A_ki / λ) · exp(−E_k / k_B T)

Uma tabela pequena de linhas de Cu I está em ``cflibs/data/linhas_cu_i.csv``
(valores do NIST ASD, arredondados, só para testes offline).
"""
from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd

from .peaks import ajustar_lorentzianas, detectar_picos

__all__ = [
    "simular_simlibs",
    "simular_por_linhas",
    "carregar_linhas_exemplo",
    "simular_nist",
    "picos_simulados",
]

K_B_EV = 8.617333262e-5  # constante de Boltzmann em eV/K


def simular_simlibs(
    elemento: str,
    low_w: float = 200,
    upper_w: float = 800,
    Te: float = 1.0,
    Ne: float = 1e17,
    resolution: int = 10000,
    max_ion_charge: int = 1,
    webscraping: str = "static",
    espectro_bruto: bool = True,
) -> pd.DataFrame:
    """Espectro de um elemento a 100 % pelo simLIBS.

    Três cuidados (verificados no código do simLIBS 2.0.3 e nos dados de
    ``Testes_3.ipynb``, dez/2026):

    * **meio**: o simLIBS consulta o NIST com ``show_av=3`` ("Vacuum (all
      wavelengths)"), então os comprimentos de onda saem **todos em vácuo**,
      inclusive acima de 200 nm (Cu I 324,754 nm no ar aparece em
      324,848 nm). A coluna ``attrs['meio']`` do resultado vale ``'vacuo'``
      e :func:`cflibs.pipeline._simular` converte para o meio do espectro;
    * **grade**: ``get_interpolated_spectrum()`` reamostra numa grade fixa de
      0,1 nm por spline cúbica, o que arredonda as posições em ±0,05 nm e
      apaga linhas mais estreitas que a grade. Por padrão usamos o espectro
      bruto do NIST (``get_raw_spectrum()``);
    * **ionização**: ``max_ion_charge`` é a carga máxima (0 = neutro), então 1
      inclui só as espécies I e II, como o ALIAS (Noël et al., 2025). O
      notebook usava 3 (até Cu IV).

    Parameters
    ----------
    elemento : str
        Símbolo químico (ex.: ``'Cu'``).
    low_w, upper_w : float
        Janela em nm (use os limites do espectro experimental).
    Te : float, default 1.0
        Temperatura eletrônica em eV.
    Ne : float, default 1e17
        Densidade eletrônica em cm⁻³.
    resolution : int, default 10000
        Poder de resolução λ/Δλ da simulação. Use o do espectrômetro (o
        ARYELLE do cobre mediu ~10 600); o notebook usava 100 000.
    max_ion_charge : int, default 1
        Carga máxima das espécies simuladas (1 = I e II).
    espectro_bruto : bool, default True
        ``False`` volta ao espectro interpolado em 0,1 nm (comportamento antigo).

    Returns
    -------
    pandas.DataFrame
        Colunas ``wavelength`` (vácuo) e ``intensity``.

    Raises
    ------
    ImportError
        Se o pacote ``simLIBS`` não estiver instalado.
    """
    from simLIBS import SimulatedLIBS

    libs = SimulatedLIBS(
        Te=Te, Ne=Ne, elements=[elemento], percentages=[100],
        resolution=resolution, low_w=low_w, upper_w=upper_w,
        max_ion_charge=max_ion_charge, webscraping=webscraping,
    )
    df = libs.get_raw_spectrum() if espectro_bruto else libs.get_interpolated_spectrum()
    if not isinstance(df, pd.DataFrame) or len(df) < 10:
        df = libs.get_interpolated_spectrum()
    df = pd.DataFrame(df).rename(columns=str.lower)[["wavelength", "intensity"]].astype(float)
    df = df.sort_values("wavelength").drop_duplicates("wavelength").reset_index(drop=True)
    df.attrs["meio"] = "vacuo"
    return df


def carregar_linhas_exemplo(elemento: str = "Cu") -> pd.DataFrame:
    """Carrega a tabela offline de linhas (atualmente só Cu I).

    Returns
    -------
    pandas.DataFrame
        ``wavelength_nm``, ``especie``, ``Aki``, ``gk``, ``Ek_eV``, ``Ei_eV``.
    """
    if elemento != "Cu":
        raise ValueError("Tabela offline disponível só para Cu; use simular_simlibs.")
    with resources.files("cflibs.data").joinpath("linhas_cu_i.csv").open() as f:
        return pd.read_csv(f, comment="#")


def simular_por_linhas(
    linhas: pd.DataFrame,
    low_w: float,
    upper_w: float,
    Te_eV: float = 1.0,
    fwhm_nm: float = 0.05,
    passo_nm: float = 0.005,
) -> pd.DataFrame:
    """Espectro LTE de uma espécie a partir de uma tabela de linhas.

    Cada linha recebe intensidade ``g_k A_ki / λ · exp(−E_k/T)`` e perfil
    Lorentziano de largura ``fwhm_nm`` (alargamento Stark dominante). A função
    de partição é omitida porque é a mesma para todas as linhas de uma espécie.

    Parameters
    ----------
    linhas : pandas.DataFrame
        Colunas ``wavelength_nm``, ``Aki`` (s⁻¹), ``gk`` e ``Ek_eV``.
    low_w, upper_w : float
        Janela em nm.
    Te_eV : float, default 1.0
        Temperatura de excitação em eV.
    fwhm_nm : float, default 0.05
    passo_nm : float, default 0.005

    Returns
    -------
    pandas.DataFrame
        ``wavelength`` e ``intensity`` (máximo normalizado a 1).
    """
    x = np.arange(low_w, upper_w + passo_nm, passo_nm)
    y = np.zeros_like(x)
    sel = linhas[(linhas["wavelength_nm"] >= low_w) & (linhas["wavelength_nm"] <= upper_w)]
    g = fwhm_nm / 2
    for _, r in sel.iterrows():
        inten = r["gk"] * r["Aki"] / r["wavelength_nm"] * np.exp(-r["Ek_eV"] / Te_eV)
        y += inten * g**2 / ((x - r["wavelength_nm"]) ** 2 + g**2)
    if y.max() > 0:
        y /= y.max()
    return pd.DataFrame({"wavelength": x, "intensity": y})


def simular_nist(
    elemento: str,
    low_w: float,
    upper_w: float,
    Te_eV: float = 1.0,
    Ne_cm3: float = 1e17,
    fwhm_nm: float = 0.05,
    passo_nm: float = 0.005,
) -> pd.DataFrame:
    """Espectro LTE de um elemento (neutro + 1x ionizado) com dados do NIST ASD.

    Alternativa ao simLIBS que usa o cache local de :mod:`cflibs.atomic`
    (baixa do NIST só na primeira vez). Cada espécie s contribui com
    ``f_s/U_s(T) · g_k A_ki/λ · exp(−E_k/T)``, com f_s a fração de Saha
    (Ciucci et al., 1999; Tognoni et al., 2010).

    Returns
    -------
    pandas.DataFrame
        ``wavelength`` e ``intensity`` (máximo normalizado a 1).
    """
    from . import atomic, plasma

    linhas = atomic.carregar_linhas(elemento, low_w, upper_w, max_ion=2)
    E_ion = atomic.IONIZACAO_EV.get(elemento)
    U, frac = {}, {1: 1.0, 2: 0.0}
    try:
        for i in (1, 2):
            U[i] = plasma.funcao_particao(atomic.carregar_niveis(elemento, i), Te_eV,
                                          E_ion[i - 1] if E_ion else None)
        r = plasma.razao_saha(Te_eV, Ne_cm3, U[1], U[2], E_ion[0]) if E_ion else 0.0
        frac = {1: 1 / (1 + r), 2: r / (1 + r)}
    except Exception:
        U = {1: 1.0, 2: 1.0}  # sem níveis: só o neutro, U cancela
    x = np.arange(low_w, upper_w + passo_nm, passo_nm)
    y = np.zeros_like(x)
    g = fwhm_nm / 2
    for ion, grupo in linhas.groupby("ion"):
        ion = int(ion)
        if ion not in frac or frac[ion] == 0:
            continue
        for _, r in grupo.iterrows():
            inten = (frac[ion] / U[ion]) * r["gk"] * r["Aki"] / r["wavelength_nm"] \
                * np.exp(-r["Ek_eV"] / Te_eV)
            y += inten * g**2 / ((x - r["wavelength_nm"]) ** 2 + g**2)
    if y.max() > 0:
        y /= y.max()
    return pd.DataFrame({"wavelength": x, "intensity": y})


def picos_simulados(simulado: pd.DataFrame, ajustar: bool = True,
                    distancia_nm: float | None = 0.02) -> pd.DataFrame:
    """Detecta e ajusta os picos do espectro teórico (``picos_simulados.csv``).

    Usa os parâmetros da célula "Picos do simulado" do notebook: janela 9,
    derivada negativa zerada e limiares 0,01 %/0,1 % quando o máximo da
    derivada passa de 10⁴, ou 2,5 %/1 % caso contrário.

    A distância mínima entre picos era 11 **pontos** no notebook, o que na
    grade de 0,1 nm do simLIBS dava 1,1 nm e fundia ou perdia linhas vizinhas.
    Agora ela é dada em nm (``distancia_nm``, padrão 0,02 nm) e convertida
    pelo passo da grade; ``None`` volta aos 11 pontos.

    Returns
    -------
    pandas.DataFrame
        ``wavelength``, ``intensity``, ``FWHM`` e, se ``ajustar``, as colunas
        do ajuste Lorentziano (``Area_Lorentziana`` etc.).
    """
    from scipy.signal import savgol_filter

    x = simulado["wavelength"].to_numpy(float)
    y = simulado["intensity"].to_numpy(float)
    if distancia_nm is None:
        dist = 11
    else:
        passo = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
        dist = max(1, int(round(distancia_nm / passo))) if passo > 0 else 1
    suave = savgol_filter(y, 9, 3)
    d2max = np.max(np.clip(-savgol_filter(y, 9, 3, deriv=2), 0, None))
    alt, prom = (0.0001, 0.001) if d2max > 1e4 else (0.025, 0.01)
    p = detectar_picos(x, y, y, sinal_largura=suave, janela_derivada=9, ordem=3, altura_rel=alt,
                       proeminencia_rel=prom, largura_min=None, distancia=dist,
                       zerar_negativos=True)
    p = p.rename(columns={"Wavelength": "wavelength", "Intensidade": "intensity",
                          "FWHM_nm": "FWHM"}).drop(columns=["SNR"])
    if ajustar and not p.empty:
        p = ajustar_lorentzianas(
            x, y, p, col_x="wavelength", col_y="intensity", col_fwhm="FWHM",
            desloc_max=0.2, amp_lim=(0.5, 1.5), hwhm_min=0.01, hwhm_max_abs=0.5,
            hwhm_max_rel=np.inf, hwhm_padrao=0.05, fundo_linear=False,
        )
    return p
