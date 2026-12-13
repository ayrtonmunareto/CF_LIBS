"""Autocalibração por amostra.

A ideia do CF-LIBS é não depender de curvas de calibração externas. O que
ainda varia de amostra para amostra (e de dia para dia no espectrômetro) é
estimado a partir do próprio espectro, usando as linhas já identificadas com
segurança como referência interna:

* **deslocamento de comprimento de onda**, ajustado como Δλ(λ) = a + b·(λ − λ_c)
  por mínimos quadrados com rejeição iterativa a 3σ (o ARYELLE do cobre mostra
  +0,03 a +0,045 nm);
* **incerteza de posição** σ_λ (resíduo do ajuste), que define a tolerância de
  casamento adaptada à amostra (em vez de 0,2 nm fixos);
* **resolução instrumental**: FWHM mediano das linhas de referência mais
  finas e o poder de resolução λ/Δλ;
* **ruído** da linha de base;
* **temperatura de excitação** pelo gráfico de Boltzmann das linhas de
  referência não ressonantes, usada para refazer o espectro teórico.

Esses valores alimentam a segunda passada do pipeline
(:func:`cflibs.pipeline.analisar` com ``autocalibrar=True``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["Calibracao", "estimar_calibracao", "aplicar_calibracao", "tolerancia_adaptada"]


@dataclass
class Calibracao:
    """Parâmetros de calibração estimados da própria amostra."""

    a_nm: float = 0.0              # deslocamento em λ_c
    b: float = 0.0                 # inclinação (nm/nm)
    lambda_c_nm: float = 500.0
    sigma_nm: float = np.nan       # resíduo (desvio-padrão robusto)
    n_linhas: int = 0
    fwhm_instrumental_nm: float = np.nan
    poder_resolucao: float = np.nan
    ruido: float = np.nan
    T_eV: float = np.nan
    sigma_T_eV: float = np.nan
    n_linhas_boltzmann: int = 0
    elementos_ref: list = field(default_factory=list)
    valida: bool = False
    observacao: str = ""
    pontos: object = field(default=None, repr=False)      # linhas de referência casadas
    boltzmann: object = field(default=None, repr=False)   # plasma.ResultadoBoltzmann

    def deslocamento(self, lam):
        """Δλ(λ) previsto (nm)."""
        return self.a_nm + self.b * (np.asarray(lam, float) - self.lambda_c_nm)

    def como_tabela(self) -> pd.DataFrame:
        rot = {
            "a_nm": ("Deslocamento em λ_c", "nm"), "b": ("Inclinação do deslocamento", "nm/nm"),
            "lambda_c_nm": ("λ_c (centro do ajuste)", "nm"), "sigma_nm": ("Incerteza de posição σ_λ", "nm"),
            "n_linhas": ("Linhas de referência", ""), "fwhm_instrumental_nm": ("FWHM instrumental", "nm"),
            "poder_resolucao": ("Poder de resolução λ/Δλ", ""), "ruido": ("Ruído da linha de base", "u.a."),
            "T_eV": ("Temperatura de excitação", "eV"), "sigma_T_eV": ("Incerteza de T", "eV"),
            "n_linhas_boltzmann": ("Linhas no Boltzmann", ""), "elementos_ref": ("Elementos de referência", ""),
            "valida": ("Calibração válida", ""), "observacao": ("Observação", ""),
        }
        d = {k: getattr(self, k) for k in rot}
        return pd.DataFrame([{"Parametro": rot[k][0], "Valor": v, "Unidade": rot[k][1]}
                             for k, v in d.items()])


def _ajuste_robusto(x, y, w=None, n_sigma=3.0, iteracoes=5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    ok = np.ones_like(x, bool)
    coef = np.array([np.median(y), 0.0])
    for _ in range(iteracoes):
        if ok.sum() >= 3 and np.ptp(x[ok]) > 0:
            A = np.column_stack([np.ones(ok.sum()), x[ok]])
            sw = np.sqrt(w[ok])
            coef, *_ = np.linalg.lstsq(A * sw[:, None], y[ok] * sw, rcond=None)
        else:
            coef = np.array([np.median(y[ok]) if ok.any() else 0.0, 0.0])
        res = y - (coef[0] + coef[1] * x)
        s = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok]))) if ok.sum() > 1 else np.nan
        if not np.isfinite(s) or s == 0:
            break
        novo = np.abs(res) <= n_sigma * s
        if (novo == ok).all():
            break
        ok = novo
    res = y - (coef[0] + coef[1] * x)
    s = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok]))) if ok.sum() > 1 else np.nan
    return coef, s, ok


def estimar_calibracao(
    picos: pd.DataFrame,
    linhas_ref: pd.DataFrame,
    tolerancia_busca: float = 0.2,
    ruido: float | None = None,
    grau: int = 1,
    min_linhas: int = 3,
    boltzmann: bool = True,
) -> Calibracao:
    """Estima a calibração da amostra a partir de linhas de referência.

    Parameters
    ----------
    picos : pandas.DataFrame
        ``picos.csv`` (``Wavelength``, ``Intensidade``, ``FWHM_Fit``,
        ``Area_Lorentziana``).
    linhas_ref : pandas.DataFrame
        Linhas do banco atômico dos elementos já identificados
        (``wavelength_nm``, ``Aki``, ``gk``, ``Ek_eV``, ``Ei_eV``, ``especie``).
    tolerancia_busca : float, default 0.2
        Janela inicial de busca (nm), a mesma da primeira passada.
    ruido : float, optional
        Ruído da linha de base, só registrado.
    grau : {0, 1}
        0 = deslocamento constante; 1 = linear em λ.
    min_linhas : int, default 3
        Mínimo de linhas casadas para a calibração ser considerada válida.
    boltzmann : bool, default True
        Estima T pelas linhas de referência não ressonantes.

    Returns
    -------
    Calibracao
    """
    from .matching import casar_linhas_banco

    cal = Calibracao(ruido=float(ruido) if ruido is not None else np.nan)
    if linhas_ref is None or linhas_ref.empty or picos.empty:
        cal.observacao = "sem linhas de referência"
        return cal
    casadas, desl0 = casar_linhas_banco(linhas_ref, picos, tolerancia=tolerancia_busca,
                                        deslocamento=0.0, tolerancia_busca=tolerancia_busca)
    if len(casadas) < min_linhas:
        cal.observacao = f"só {len(casadas)} linha(s) de referência casada(s)"
        return cal
    lam = casadas["wavelength_nm"].to_numpy(float)
    d = casadas["Wavelength_exp"].to_numpy(float) - lam
    w = np.sqrt(np.clip(casadas["Intensidade_exp"].to_numpy(float), 1e-9, None))
    lc = float(np.average(lam, weights=w))
    # primeira estimativa robusta do deslocamento constante, depois o ajuste
    med = float(np.median(d))
    perto = np.abs(d - med) <= max(0.05, 3 * 1.4826 * np.median(np.abs(d - med)))
    coef, s, ok = _ajuste_robusto(lam[perto] - lc, d[perto], w[perto])
    if grau == 0 or np.ptp(lam[perto]) < 50:
        coef = np.array([float(np.average(d[perto], weights=w[perto])), 0.0])
        res = d[perto] - coef[0]
        s = 1.4826 * np.median(np.abs(res - np.median(res)))
        ok = np.abs(res) <= 3 * max(s, 1e-6)
    usadas = casadas[perto].iloc[np.where(ok)[0]]
    pts = casadas.copy()
    pts["Delta_bruto_nm"] = d
    pts["Usada_calibracao"] = False
    pts.loc[usadas.index, "Usada_calibracao"] = True
    cal.pontos = pts
    cal.a_nm, cal.b, cal.lambda_c_nm = float(coef[0]), float(coef[1]), lc
    cal.sigma_nm = float(max(s, 1e-4)) if np.isfinite(s) else np.nan
    cal.n_linhas = int(ok.sum())
    cal.elementos_ref = sorted(set(usadas["especie"].str.split().str[0]))
    if "FWHM_Fit_exp" in usadas:
        f = usadas["FWHM_Fit_exp"].to_numpy(float)
        f = f[f > 0]
        if len(f):
            cal.fwhm_instrumental_nm = float(np.percentile(f, 25))
            cal.poder_resolucao = float(np.median(usadas["wavelength_nm"]) / cal.fwhm_instrumental_nm)
    cal.valida = cal.n_linhas >= min_linhas
    if boltzmann and "Area_Lorentziana_exp" in usadas:
        from .plasma import ajuste_boltzmann

        b = usadas.copy()
        b["Area_Lorentziana"] = b["Area_Lorentziana_exp"]
        if "Ei_eV" in b:
            b = b[b["Ei_eV"].fillna(1) > 1e-3]          # sem ressonantes
        b = b[b["especie"].str.endswith(" I")]
        if len(b) >= 3 and b["Ek_eV"].nunique() >= 2:
            try:
                rb = ajuste_boltzmann(b)
                if 0.3 < rb.T_eV < 3.0:
                    cal.T_eV, cal.sigma_T_eV = float(rb.T_eV), float(rb.sigma_T_eV)
                    cal.n_linhas_boltzmann = len(b)
                    cal.boltzmann = rb
            except ValueError:
                pass
    cal.observacao = "ok" if cal.valida else cal.observacao
    return cal


def aplicar_calibracao(picos: pd.DataFrame, cal: Calibracao) -> pd.DataFrame:
    """Corrige as posições dos picos: ``Wavelength`` ← λ − Δλ(λ).

    A posição original fica em ``Wavelength_bruto``.
    """
    p = picos.copy()
    if "Wavelength_bruto" not in p:
        p["Wavelength_bruto"] = p["Wavelength"]
    if cal.valida:
        p["Wavelength"] = p["Wavelength_bruto"] - cal.deslocamento(p["Wavelength_bruto"])
    return p


def tolerancia_adaptada(cal: Calibracao, padrao: float = 0.2, fator: float = 4.0,
                        minimo: float = 0.03) -> float:
    """Tolerância de casamento depois da calibração: clip(fator·σ_λ, mínimo, padrão).

    Também nunca fica abaixo de metade da resolução instrumental.
    """
    if not cal.valida or not np.isfinite(cal.sigma_nm):
        return padrao
    tol = fator * cal.sigma_nm
    if np.isfinite(cal.fwhm_instrumental_nm):
        tol = max(tol, 0.5 * cal.fwhm_instrumental_nm)
    return float(np.clip(tol, minimo, padrao))
