"""Dados atômicos: linhas e níveis do NIST ASD, cache local e conversão vácuo-ar.

Fase B do projeto. O CF-LIBS precisa, para cada linha, de λ, A_ki, g_k, E_k e
da espécie (Ciucci et al., 1999; Tognoni et al., 2010), e, para cada espécie,
dos níveis de energia (funções de partição) e da energia de ionização.

* :func:`baixar_linhas_nist` / :func:`baixar_niveis_nist` consultam o NIST
  Atomic Spectra Database (Kramida et al.) pela interface CGI em formato CSV e
  gravam em cache (``~/.cache/cflibs`` ou ``CFLIBS_CACHE``). Precisam de acesso
  a physics.nist.gov; depois da primeira consulta funcionam offline.
* :func:`vacuo_para_ar` converte λ de vácuo para ar pela fórmula de Edlén
  atualizada por Birch & Downs (1993, 1994), só acima de 200 nm (regra do
  projeto; abaixo disso o NIST já tabela em vácuo).
* :data:`IONIZACAO_EV` traz energias de ionização de elementos frequentes em
  solos, plantas e metais (NIST ASD, arredondadas a 0,001 eV).
"""
from __future__ import annotations

import io as _io
import os
import re
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "vacuo_para_ar",
    "ar_para_vacuo",
    "diretorio_cache",
    "baixar_linhas_nist",
    "baixar_niveis_nist",
    "carregar_linhas",
    "carregar_niveis",
    "IONIZACAO_EV",
    "MEIOS",
    "referencia_para_meio",
    "vacuo_para_meio",
    "meio_da_referencia",
    "descrever_meios",
    "LIMITE_VACUO_AR_NM",
    "LIMITE_AR_VACUO_NM",
]

#: Convenção do NIST ASD para os comprimentos de onda tabelados: vácuo abaixo
#: de 200 nm, ar padrão (15 °C, 101 325 Pa) de 200 a 2000 nm e vácuo de novo
#: acima de 2000 nm (Kramida et al., NIST ASD, "Wavelengths in air and vacuum").
LIMITE_VACUO_AR_NM = 200.0
LIMITE_AR_VACUO_NM = 2000.0

#: Meios de medida aceitos para o espectro experimental.
#:
#: * ``'misto'`` – convenção do NIST ASD: vácuo abaixo de 200 nm e ar acima
#:   (a dos espectrômetros comuns, como o ARYELLE); nada é convertido;
#: * ``'ar'`` – espectro todo em ar. Pela regra do projeto, a conversão só é
#:   feita acima de 200 nm, então na prática é igual a ``'misto'``;
#: * ``'vacuo'`` – espectro todo em vácuo: as linhas de referência acima de
#:   200 nm são levadas de ar para vácuo (Edlén/Birch & Downs).
MEIOS = ("ar", "vacuo", "misto")

#: Primeira e segunda energias de ionização (eV), NIST ASD.
IONIZACAO_EV = {
    "H": (13.598,), "C": (11.260, 24.383), "N": (14.534, 29.601), "O": (13.618, 35.121),
    "Na": (5.139, 47.286), "Mg": (7.646, 15.035), "Al": (5.986, 18.829),
    "Si": (8.152, 16.346), "P": (10.487, 19.769), "S": (10.360, 23.338),
    "K": (4.341, 31.625), "Ca": (6.113, 11.872), "Ti": (6.828, 13.576),
    "Mn": (7.434, 15.640), "Fe": (7.902, 16.199), "Ni": (7.640, 18.169),
    "Cu": (7.726, 20.292), "Zn": (9.394, 17.964), "B": (8.298, 25.155),
    "Ba": (5.212, 10.004), "Sr": (5.695, 11.030), "Pb": (7.417, 15.032),
    "Cr": (6.767, 16.486), "Li": (5.392, 75.640),
}

_ROMANOS = {1: "I", 2: "II", 3: "III", 4: "IV"}


def vacuo_para_ar(lam_vac_nm, limite_nm: float = 200.0):
    """Converte comprimento de onda de vácuo para ar padrão (15 °C, 101 325 Pa).

    Edlén (1966) com os coeficientes de Birch & Downs (1993, 1994):

        (n − 1)·10⁸ = 8342,54 + 2 406 147/(130 − σ²) + 15 998/(38,9 − σ²),

    com σ = 1/λ_vác em µm⁻¹. Abaixo de ``limite_nm`` o valor volta inalterado.

    Parameters
    ----------
    lam_vac_nm : float or array_like
        λ no vácuo (nm).
    limite_nm : float, default 200
        Conversão aplicada só acima deste valor (regra do projeto).

    Returns
    -------
    numpy.ndarray or float
        λ no ar (nm).
    """
    lam = np.asarray(lam_vac_nm, float)
    s2 = (1e3 / lam) ** 2
    n = 1 + 1e-8 * (8342.54 + 2406147 / (130 - s2) + 15998 / (38.9 - s2))
    out = np.where(lam > limite_nm, lam / n, lam)
    return out if out.ndim else float(out)


def ar_para_vacuo(lam_ar_nm, limite_nm: float = 200.0, iteracoes: int = 3):
    """Inverso de :func:`vacuo_para_ar` por iteração de ponto fixo."""
    lam_ar = np.asarray(lam_ar_nm, float)
    lam = lam_ar.copy()
    for _ in range(iteracoes):
        lam = lam + (lam_ar - np.asarray(vacuo_para_ar(lam, limite_nm)))
    return lam if lam.ndim else float(lam)


def meio_da_referencia(lam_nm):
    """Meio em que o NIST tabela cada comprimento de onda: ``'vacuo'`` ou ``'ar'``.

    Vácuo abaixo de :data:`LIMITE_VACUO_AR_NM` (200 nm) e acima de
    :data:`LIMITE_AR_VACUO_NM` (2000 nm); ar entre os dois.
    """
    lam = np.asarray(lam_nm, float)
    ar = (lam > LIMITE_VACUO_AR_NM) & (lam < LIMITE_AR_VACUO_NM)
    out = np.where(ar, "ar", "vacuo")
    return out if out.ndim else str(out)


def vacuo_para_meio(lam_vac_nm, meio: str = "ar", limite_nm: float = LIMITE_VACUO_AR_NM):
    """Leva λ dado **todo em vácuo** (ex.: saída do simLIBS) ao meio do espectro.

    O simLIBS consulta o NIST com ``show_av=3`` ("Vacuum (all wavelengths)"),
    então devolve vácuo também acima de 200 nm. Para ``meio`` ``'ar'`` ou
    ``'misto'`` os valores entre 200 e 2000 nm são convertidos para ar
    (Edlén/Birch & Downs, :func:`vacuo_para_ar`); para ``'vacuo'`` nada muda.

    Parameters
    ----------
    lam_vac_nm : float or array_like
        λ no vácuo (nm).
    meio : {'ar', 'vacuo', 'misto'}
        Meio em que o espectro experimental foi calibrado.

    Returns
    -------
    numpy.ndarray or float
    """
    if meio not in MEIOS:
        raise ValueError(f"meio deve ser um de {MEIOS}, não {meio!r}")
    lam = np.asarray(lam_vac_nm, float)
    if meio == "vacuo":
        return lam if lam.ndim else float(lam)
    ar = np.asarray(vacuo_para_ar(lam, limite_nm), float)
    out = np.where(lam < LIMITE_AR_VACUO_NM, ar, lam)
    return out if out.ndim else float(out)


def descrever_meios(lmin: float, lmax: float, meio: str = "ar") -> dict:
    """Resumo, para a interface, de onde a referência está em ar e onde em vácuo.

    Returns
    -------
    dict
        ``trecho_vacuo`` e ``trecho_ar`` (tuplas (início, fim) em nm, ou
        ``None`` se o espectro não passa por esse trecho), ``meio`` e
        ``correcao_nm`` (diferença vácuo − ar em lmin, no centro e em lmax,
        só onde há ar).
    """
    lo, hi = float(min(lmin, lmax)), float(max(lmin, lmax))
    a, b = LIMITE_VACUO_AR_NM, LIMITE_AR_VACUO_NM
    vac = []
    if lo < a:
        vac.append((lo, min(hi, a)))
    if hi > b:
        vac.append((max(lo, b), hi))
    ar = (max(lo, a), min(hi, b)) if hi > a and lo < b else None
    corr = {}
    if ar is not None:
        for nome, x in (("inicio", ar[0]), ("centro", 0.5 * (ar[0] + ar[1])), ("fim", ar[1])):
            corr[nome] = (x, float(ar_para_vacuo(x, limite_nm=a - 1e-6) - x))
    return {"trecho_vacuo": vac, "trecho_ar": ar, "meio": meio, "correcao_nm": corr}


def referencia_para_meio(lam_ref_nm, meio: str = "ar", limite_nm: float = 200.0):
    """Leva λ de referência (convenção NIST: ar acima de 200 nm) ao meio do espectro.

    Parameters
    ----------
    lam_ref_nm : float or array_like
        λ do NIST/simLIBS (ar acima de ``limite_nm``, vácuo abaixo).
    meio : {'ar', 'vacuo', 'misto'}
        Meio em que o espectro experimental foi calibrado (ver :data:`MEIOS`).

    Returns
    -------
    numpy.ndarray or float
        λ no meio do espectro.
    """
    if meio not in MEIOS:
        raise ValueError(f"meio deve ser um de {MEIOS}, não {meio!r}")
    if meio == "vacuo":
        return ar_para_vacuo(lam_ref_nm, limite_nm)
    lam = np.asarray(lam_ref_nm, float)
    return lam if lam.ndim else float(lam)


def diretorio_cache() -> Path:
    """Pasta do cache de dados atômicos (``CFLIBS_CACHE`` ou ``~/.cache/cflibs``)."""
    p = Path(os.environ.get("CFLIBS_CACHE", Path.home() / ".cache" / "cflibs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _limpar_num(serie: pd.Series) -> pd.Series:
    """Extrai o primeiro número de cada célula (o NIST usa ``="..."``, ``[ ]``, ``?``)."""
    s = serie.astype(str).str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", expand=False)
    return pd.to_numeric(s, errors="coerce")


def _get(url: str, params: dict, timeout: float = 60) -> str:
    import requests

    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    if "<html" in r.text[:500].lower():
        raise RuntimeError("O NIST devolveu HTML (consulta sem resultado ou formato mudou).")
    return r.text


def baixar_linhas_nist(
    elemento: str,
    low_w: float = 200.0,
    upper_w: float = 900.0,
    max_ion: int = 2,
    usar_cache: bool = True,
) -> pd.DataFrame:
    """Baixa (ou lê do cache) as linhas de ``elemento`` I..``max_ion``.

    Só ficam linhas com A_ki, g_k e E_k tabelados. Os comprimentos de onda
    vêm do NIST em ar acima de 200 nm (``unit=1``, padrão do ASD) e em vácuo
    abaixo, de modo que nenhuma conversão extra é necessária para casar com o
    ARYELLE; a coluna ``medio`` indica o meio.

    Returns
    -------
    pandas.DataFrame
        ``wavelength_nm``, ``especie`` (ex.: ``'Cu I'``), ``ion`` (1 = neutro),
        ``Aki``, ``gk``, ``gi``, ``Ek_eV``, ``Ei_eV``, ``acc`` (classe de
        exatidão do A_ki), ``medio``.
    """
    cache = diretorio_cache() / f"linhas_{elemento}_{low_w:g}_{upper_w:g}_{max_ion}.csv"
    if usar_cache and cache.exists():
        return pd.read_csv(cache)
    spectra = "; ".join(f"{elemento} {_ROMANOS[i]}" for i in range(1, max_ion + 1))
    params = {
        "spectra": spectra, "low_w": low_w, "upp_w": upper_w, "unit": 1, "format": 2,
        "line_out": 2,  # só linhas com probabilidade de transição
        "en_unit": 1, "output": 0, "page_size": 15, "show_obs_wl": 1, "show_calc_wl": 1,
        "A_out": 0, "allowed_out": 1, "forbid_out": 1, "enrg_out": "on", "g_out": "on",
        "J_out": "on", "remove_js": "on", "submit": "Retrieve Data",
    }
    txt = _get("https://physics.nist.gov/cgi-bin/ASD/lines1.pl", params)
    bruto = pd.read_csv(_io.StringIO(txt), dtype=str)
    df = _normalizar_linhas(bruto, elemento)
    df.to_csv(cache, index=False)
    return df


def _normalizar_linhas(bruto: pd.DataFrame, elemento: str) -> pd.DataFrame:
    cols = {c: c.strip() for c in bruto.columns}
    b = bruto.rename(columns=cols)

    def col(*nomes):
        for n in nomes:
            for c in b.columns:
                if c.lower().startswith(n.lower()):
                    return b[c]
        return pd.Series([np.nan] * len(b))

    lam = _limpar_num(col("obs_wl_air", "obs_wl", "ritz_wl_air", "ritz_wl"))
    lam_ritz = _limpar_num(col("ritz_wl_air", "ritz_wl"))
    lam = lam.fillna(lam_ritz)
    ion = pd.to_numeric(col("sp_num"), errors="coerce")
    df = pd.DataFrame({
        "wavelength_nm": lam,
        "ion": ion,
        "Aki": _limpar_num(col("Aki")),
        "gk": _limpar_num(col("g_k")),
        "gi": _limpar_num(col("g_i")),
        "Ek_eV": _limpar_num(col("Ek")),
        "Ei_eV": _limpar_num(col("Ei")),
        "acc": col("Acc").astype(str).str.strip(),
    })
    df["especie"] = [f"{elemento} {_ROMANOS.get(int(i), str(i))}" if pd.notna(i) else elemento
                     for i in df["ion"]]
    df["medio"] = np.where(df["wavelength_nm"] > 200, "ar", "vacuo")
    df = df.dropna(subset=["wavelength_nm", "Aki", "gk", "Ek_eV"])
    return df.sort_values("wavelength_nm").reset_index(drop=True)


def baixar_niveis_nist(elemento: str, ion: int = 1, usar_cache: bool = True) -> pd.DataFrame:
    """Baixa (ou lê do cache) os níveis de energia de uma espécie.

    Returns
    -------
    pandas.DataFrame
        ``g`` e ``E_eV`` de cada nível (para a função de partição).
    """
    cache = diretorio_cache() / f"niveis_{elemento}_{ion}.csv"
    if usar_cache and cache.exists():
        return pd.read_csv(cache)
    params = {"spectrum": f"{elemento} {_ROMANOS[ion]}", "units": 1, "format": 2,
              "output": 0, "page_size": 15, "multiplet_ordered": 0, "conf_out": "on",
              "term_out": "on", "level_out": "on", "j_out": "on", "g_out": "on",
              "submit": "Retrieve Data"}
    txt = _get("https://physics.nist.gov/cgi-bin/ASD/energy1.pl", params)
    b = pd.read_csv(_io.StringIO(txt), dtype=str)
    b.columns = [c.strip() for c in b.columns]
    gcol = next(c for c in b.columns if c.lower() == "g")
    ecol = next(c for c in b.columns if c.lower().startswith("level"))
    df = pd.DataFrame({"g": _limpar_num(b[gcol]), "E_eV": _limpar_num(b[ecol])}).dropna()
    df.to_csv(cache, index=False)
    return df


def _offline(nome: str) -> pd.DataFrame:
    with resources.files("cflibs.data").joinpath(nome).open() as f:
        return pd.read_csv(f, comment="#")


def carregar_linhas(elemento: str, low_w: float = 200.0, upper_w: float = 900.0,
                    max_ion: int = 2) -> pd.DataFrame:
    """Linhas do NIST (cache ou download); sem rede, usa a tabela offline de teste.

    A tabela offline (só Cu I/Cu II) é para testes: emite um aviso.
    """
    try:
        return baixar_linhas_nist(elemento, low_w, upper_w, max_ion)
    except Exception as erro:
        import warnings

        if elemento != "Cu":
            raise RuntimeError(f"Sem dados de linhas para {elemento}: {erro}") from erro
        warnings.warn("NIST inacessível; usando a tabela offline de teste (Cu).")
        df = _offline("linhas_cu_i.csv")
        df["ion"] = df["especie"].map(especie_para_ion)
        return df[(df.wavelength_nm >= low_w) & (df.wavelength_nm <= upper_w)].reset_index(drop=True)


def carregar_niveis(elemento: str, ion: int = 1) -> pd.DataFrame:
    """Níveis do NIST (cache ou download); sem rede, níveis baixos de Cu I/II de teste."""
    try:
        return baixar_niveis_nist(elemento, ion)
    except Exception as erro:
        import warnings

        if elemento != "Cu":
            raise RuntimeError(f"Sem níveis para {elemento} {ion}: {erro}") from erro
        warnings.warn("NIST inacessível; usando níveis offline de teste (Cu).")
        df = _offline("niveis_cu.csv")
        return df[df["ion"] == ion][["g", "E_eV"]].reset_index(drop=True)


def especie_para_ion(especie: str) -> int:
    """``'Cu II'`` → 2."""
    m = re.search(r"\b(I{1,3}|IV)\b", especie)
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else 1
