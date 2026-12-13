"""Parâmetros de alargamento Stark e densidade eletrônica por linha.

A densidade eletrônica sai da largura Lorentziana de linhas isoladas:

    Δλ_S(FWHM) = 2 w (n_e / n_ref)                                         (1)

com w a meia largura (HWHM) de impacto eletrônico tabelada a n_ref
(10¹⁶ cm⁻³ para neutros nas tabelas de Griem, 1974, e de Konjević et al.,
2002). A contribuição iônica é desprezada, o que vale para as linhas
isoladas usadas em LIBS (Konjević, 1999). Para Hα usa-se o ajuste de
Gigosos, González e Cardeñoso (2003), que já inclui a dinâmica iônica:

    Δλ_FWHM(Hα) = 1,098 (n_e / 10¹⁷ cm⁻³)^0,67965 nm                       (2)

Fontes dos valores de w
-----------------------
O pacote **não** traz valores de w de elementos além do Hα: os valores
dependem de T e da fonte (medidos ou semiclássicos), têm incerteza de 15 a
50 % e precisam vir com referência. A tabela padrão ``data/stark.csv`` lista
as linhas recomendadas por elemento com a coluna ``w_nm`` vazia; o operador
preenche com o valor da fonte (Konjević et al., 2002; STARK-B, Sahal-Bréchot
et al.) e passa o arquivo a :func:`carregar_tabela_stark`. Linhas sem w são
ignoradas no cálculo.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "COLUNAS_STARK", "carregar_tabela_stark", "normalizar_tabela_stark",
    "parametro_w", "densidade_halpha", "densidades_por_linha",
]

#: Colunas da tabela normalizada.
COLUNAS_STARK = ["especie", "lambda_nm", "w_nm", "ne_ref_cm3", "T_K", "fonte", "observacao"]


def normalizar_tabela_stark(df: pd.DataFrame) -> pd.DataFrame:
    """Põe uma tabela de Stark no formato interno (w em nm, HWHM, a n_ref).

    Aceita as colunas ``especie``, ``lambda_nm`` e, para a largura, uma
    destas formas:

    * ``w_nm`` (HWHM em nm);
    * ``w_A`` (HWHM em Å);
    * ``fwhm_nm`` ou ``fwhm_A`` (largura total, convertida para HWHM).

    ``ne_ref_cm3`` (padrão 10¹⁶), ``T_K``, ``fonte`` e ``observacao`` são
    opcionais. Linhas sem largura ficam com ``w_nm`` NaN.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabela lida de CSV.

    Returns
    -------
    pandas.DataFrame
        Colunas :data:`COLUNAS_STARK`, ordenadas por espécie e λ.
    """
    d = df.copy()
    d.columns = [str(c).strip() for c in d.columns]
    if "especie" not in d or "lambda_nm" not in d:
        raise ValueError("A tabela de Stark precisa das colunas 'especie' e 'lambda_nm'.")
    w = pd.Series(np.nan, index=d.index)
    for col, fator in (("w_nm", 1.0), ("w_A", 0.1), ("fwhm_nm", 0.5), ("fwhm_A", 0.05)):
        if col in d:
            w = w.fillna(pd.to_numeric(d[col], errors="coerce") * fator)
    d["w_nm"] = w
    d["lambda_nm"] = pd.to_numeric(d["lambda_nm"], errors="coerce")
    d["ne_ref_cm3"] = pd.to_numeric(d.get("ne_ref_cm3", 1e16), errors="coerce")
    d["ne_ref_cm3"] = d["ne_ref_cm3"].fillna(1e16)
    d["T_K"] = pd.to_numeric(d.get("T_K", np.nan), errors="coerce")
    for col in ("fonte", "observacao"):
        d[col] = d.get(col, "").fillna("") if col in d else ""
    d["especie"] = d["especie"].astype(str).str.strip()
    d = d.dropna(subset=["lambda_nm"])
    return d[COLUNAS_STARK].sort_values(["especie", "lambda_nm", "T_K"]).reset_index(drop=True)


def carregar_tabela_stark(*arquivos, incluir_padrao: bool = True) -> pd.DataFrame:
    """Lê a tabela de linhas Stark do pacote e/ou arquivos do operador.

    Parameters
    ----------
    *arquivos : str, Path or pandas.DataFrame
        Tabelas do operador (CSV com ``#`` para comentários). Valores do
        operador substituem os do pacote para a mesma espécie, λ e T.
    incluir_padrao : bool, default True
        Inclui ``data/stark.csv`` (linhas recomendadas, w vazio).

    Returns
    -------
    pandas.DataFrame
        Tabela normalizada (:func:`normalizar_tabela_stark`).
    """
    partes = []
    if incluir_padrao:
        with resources.files("cflibs.data").joinpath("stark.csv").open("r", encoding="utf-8") as f:
            partes.append(normalizar_tabela_stark(pd.read_csv(f, comment="#")))
    for a in arquivos:
        df = a if isinstance(a, pd.DataFrame) else pd.read_csv(Path(a), comment="#")
        partes.append(normalizar_tabela_stark(df))
    if not partes:
        return pd.DataFrame(columns=COLUNAS_STARK)
    tab = pd.concat(partes, ignore_index=True)
    tab["_chave"] = (tab["especie"] + tab["lambda_nm"].round(2).astype(str)
                     + tab["T_K"].fillna(-1).astype(str))
    # o último arquivo vence; linha com w vence linha sem w
    tab = tab.assign(_tem=tab["w_nm"].notna()).sort_values("_tem", kind="stable")
    tab = tab.drop_duplicates("_chave", keep="last").drop(columns=["_chave", "_tem"])
    return tab.sort_values(["especie", "lambda_nm", "T_K"]).reset_index(drop=True)


def parametro_w(tabela: pd.DataFrame, especie: str, lambda_nm: float,
                T_K: float | None = None, tol_nm: float = 0.05):
    """w (HWHM, nm, a 10¹⁶ cm⁻³) de uma linha, interpolado em T.

    Com vários T tabelados, interpola ln w contra ln T (as larguras de
    impacto eletrônico variam como potência fraca de T; Griem, 1974) e
    satura nas pontas. Valores a outro n_ref são reescalados para
    10¹⁶ cm⁻³ pela eq. (1).

    Returns
    -------
    tuple
        ``(w_nm, fonte)``; ``(nan, "")`` se a linha não tem w.
    """
    t = tabela[(tabela["especie"] == especie) & ((tabela["lambda_nm"] - lambda_nm).abs() <= tol_nm)
               & tabela["w_nm"].notna()]
    if t.empty:
        return np.nan, ""
    lam0 = t.loc[(t["lambda_nm"] - lambda_nm).abs().idxmin(), "lambda_nm"]
    t = t[t["lambda_nm"] == lam0]
    w = t["w_nm"].to_numpy(float) * 1e16 / t["ne_ref_cm3"].to_numpy(float)
    fonte = "; ".join(sorted(set(t["fonte"].astype(str)) - {""}))
    Ts = t["T_K"].to_numpy(float)
    if len(t) == 1 or T_K is None or not np.isfinite(Ts).all():
        return float(np.nanmean(w)), fonte
    o = np.argsort(Ts)
    return float(np.exp(np.interp(np.log(T_K), np.log(Ts[o]), np.log(w[o])))), fonte


def densidade_halpha(fwhm_nm, fwhm_instrumental_nm: float = 0.0):
    """n_e pela largura de Hα (Gigosos, González e Cardeñoso, 2003).

    Inverte a eq. (2): n_e = 10¹⁷ (Δλ/1,098)^(1/0,67965) cm⁻³, com
    Δλ = FWHM_Lorentz − FWHM_instrumental.
    """
    ds = np.asarray(fwhm_nm, float) - fwhm_instrumental_nm
    ne = np.where(ds > 0, 1e17 * (np.clip(ds, 1e-12, None) / 1.098) ** (1 / 0.67965), np.nan)
    return ne if ne.ndim else float(ne)


def densidades_por_linha(linhas: pd.DataFrame, tabela: pd.DataFrame, T_K: float | None = None,
                         fwhm_instrumental_nm: float = 0.0, col_fwhm: str = "FWHM_Fit_exp",
                         tol_nm: float = 0.05) -> pd.DataFrame:
    """n_e de cada linha casada que tem w na tabela (e de Hα, se houver).

    Parameters
    ----------
    linhas : pandas.DataFrame
        Linhas do banco casadas com picos (``especie``, ``wavelength_nm`` e
        a coluna de largura Lorentziana ``col_fwhm``).
    tabela : pandas.DataFrame
        Saída de :func:`carregar_tabela_stark`.
    T_K : float, optional
        Temperatura para interpolar w.
    fwhm_instrumental_nm : float, default 0
        Largura instrumental (perfil tratado como Lorentziano; para
        instrumental Gaussiano use :func:`plasma.fwhm_lorentz_de_voigt` antes).

    Returns
    -------
    pandas.DataFrame
        ``especie``, ``lambda_nm``, ``FWHM_nm``, ``w_nm``, ``ne_cm3``, ``fonte``.
    """
    from .plasma import densidade_stark

    out = []
    for _, r in linhas.iterrows():
        esp, lam = str(r.get("especie", "")), float(r["wavelength_nm"])
        fw = float(r.get(col_fwhm, np.nan))
        if not np.isfinite(fw):
            continue
        if esp == "H I" and abs(lam - 656.28) < 0.3:
            out.append({"especie": esp, "lambda_nm": lam, "FWHM_nm": fw, "w_nm": np.nan,
                        "ne_cm3": densidade_halpha(fw, fwhm_instrumental_nm),
                        "fonte": "Gigosos et al. 2003 (Hα)"})
            continue
        w, fonte = parametro_w(tabela, esp, lam, T_K, tol_nm)
        if np.isfinite(w):
            out.append({"especie": esp, "lambda_nm": lam, "FWHM_nm": fw, "w_nm": w,
                        "ne_cm3": densidade_stark(fw, w, fwhm_instrumental_nm), "fonte": fonte})
    return pd.DataFrame(out, columns=["especie", "lambda_nm", "FWHM_nm", "w_nm", "ne_cm3", "fonte"])
