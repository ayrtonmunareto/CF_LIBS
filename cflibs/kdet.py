"""Coeficientes de certeza de identificação de um elemento.

Duas versões convivem aqui:

* :func:`kdet_projeto` – o k_det do notebook (célula ``calcular_certeza_material``),
  com seis sub-índices (S_λ, S_I, S_A, S_H, S_C, S_D) e, opcionalmente, o
  sub-índice de largura S_W descrito no Dossiê (§4).
* :func:`kdet_alias` – a definição original do ALIAS (Noël et al., 2025,
  Spectrochim. Acta B 231, 107255, eqs. 3 a 6) com k_sim, k_rate, k_shift e
  limiar de decisão C_th = 0,5.

Comparar as duas no mesmo espectro ajuda a decidir qual fica no v1.0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["kdet_projeto", "kdet_alias", "classificar"]

PESOS_NOTEBOOK = {"S_lambda": 0.15, "S_I": 0.15, "S_A": 0.15, "S_H": 0.20,
                  "S_C": 0.15, "S_D": 0.20, "S_W": 0.0}


def classificar(k: float) -> str:
    """Faixas de status usadas no notebook."""
    if k > 0.85:
        return "ALTA CONFIRMAÇÃO (ELEMENTO PRESENTE)"
    if k > 0.65:
        return "PRESENÇA PROVÁVEL"
    if k > 0.40:
        return "INDÍCIOS FRACOS / TRAÇOS"
    return "NÃO DETECTADO / RUÍDO"


def _ranks_com_empate(valores: pd.Series, limiar: float) -> pd.Series:
    ordenado = valores.sort_values(ascending=False)
    ranks, atual = [], 1
    v = ordenado.to_numpy(float)
    for i in range(len(v)):
        if i > 0:
            m = max(v[i - 1], v[i])
            if m > 0 and abs(v[i - 1] - v[i]) / m > limiar:
                atual += 1
        ranks.append(atual)
    return pd.Series(ranks, index=ordenado.index).reindex(valores.index)


def _pearson_pos(a: pd.Series, b: pd.Series) -> float:
    r = a.corr(b)
    return 0.0 if pd.isna(r) else max(0.0, float(r))


def _s_largura(fwhm_exp, fwhm_ref, pesos, compensacao=1.2, inclinacao=10.0) -> float:
    """Conformidade de largura (interpretação do Dossiê §4, fórmula não registrada).

    Para cada linha, ``r = FWHM_exp / FWHM_ref``. Linhas mais estreitas que
    ``FWHM_ref/compensacao`` recebem penalidade logística
    ``1/(1+exp(−inclinacao·(r·compensacao − 1)))``·2 (fisicamente impossível
    ser mais estreita que o instrumento); linhas mais largas que
    ``compensacao·FWHM_ref`` decaem como ``exp(−(r/compensacao − 1))``
    (Stark/autoabsorção toleradas). Média ponderada pela intensidade.
    """
    fe, fr, w = (np.asarray(v, float) for v in (fwhm_exp, fwhm_ref, pesos))
    ok = (fe > 0) & (fr > 0) & np.isfinite(fe) & np.isfinite(fr)
    if not ok.any():
        return 0.0
    r = fe[ok] / fr[ok]
    s = np.ones_like(r)
    estreito = r * compensacao < 1
    s[estreito] = 2 / (1 + np.exp(-inclinacao * (r[estreito] * compensacao - 1)))
    largo = r > compensacao
    s[largo] = np.exp(-(r[largo] / compensacao - 1))
    ww = np.clip(w[ok], 0, None)
    return float(np.average(s, weights=ww)) if ww.sum() > 0 else float(s.mean())


def kdet_projeto(
    correlacao: pd.DataFrame,
    picos_sim: pd.DataFrame,
    picos_exp: pd.DataFrame,
    tolerancia: float = 0.2,
    limiar_empate: float = 0.15,
    limiar_critico: float = 0.80,
    pesos: dict | None = None,
    fwhm_instrumental: float | None = None,
) -> dict:
    """k_det do projeto (notebook + Dossiê).

    Sub-índices (Dossiê §4):

    * ``S_lambda`` = 1 − erro médio de posição / tolerância;
    * ``S_I`` = Pearson(I_sim, I_exp), truncado em 0;
    * ``S_A`` = Pearson(área_sim, área_exp) das Lorentzianas, truncado em 0;
    * ``S_H`` = 1 − desvio médio de ranking / n, com empates a 15 %;
    * ``S_C`` = fração das linhas críticas (≥ ``limiar_critico`` do máximo
      teórico) encontradas. Dossiê: 80 %; notebook: 70 %;
    * ``S_D`` = linhas correlacionadas / linhas teóricas na janela;
    * ``S_W`` = conformidade de largura (peso 0 por padrão; ver
      :func:`_s_largura`).

    Parameters
    ----------
    correlacao : pandas.DataFrame
        ``correlacao_picos.csv``.
    picos_sim : pandas.DataFrame
        ``picos_simulados.csv`` (``wavelength``, ``intensity``, ``FWHM``,
        ``Area_Lorentziana``).
    picos_exp : pandas.DataFrame
        ``picos.csv`` (``Wavelength``, ``FWHM_nm``, ``Area_Lorentziana``).
    pesos : dict, optional
        Pesos de cada sub-índice; padrão :data:`PESOS_NOTEBOOK`.
    fwhm_instrumental : float, optional
        Largura instrumental (nm) usada como piso da referência de S_W.

    Returns
    -------
    dict
        Sub-índices, ``k_det``, ``status`` e contagens.
    """
    pesos = {**PESOS_NOTEBOOK, **(pesos or {})}
    lmin, lmax = picos_exp["Wavelength"].min(), picos_exp["Wavelength"].max()
    vis = picos_sim[(picos_sim["wavelength"] >= lmin) & (picos_sim["wavelength"] <= lmax)]
    n_vis, n = len(vis), len(correlacao)
    res = {"n_teoricas_na_janela": n_vis, "n_correlacionadas": n}
    if n_vis == 0:
        return res | {k: 0.0 for k in pesos} | {"k_det": 0.0, "status": "SEM LINHAS NA JANELA"}

    c = correlacao.copy()
    s = {}
    s["S_D"] = min(1.0, n / n_vis)
    erro = c["Erro_Absoluto"].mean() if n else tolerancia
    s["S_lambda"] = max(0.0, 1 - erro / tolerancia)
    s["S_I"] = _pearson_pos(c["Intensidade_Sim"], c["Intensidade_Exp"]) if n > 1 else 0.0
    if n > 1:
        dr = (_ranks_com_empate(c["Intensidade_Sim"], limiar_empate)
              - _ranks_com_empate(c["Intensidade_Exp"], limiar_empate)).abs()
        s["S_H"] = max(0.0, 1 - dr.mean() / n)
    else:
        s["S_H"] = 0.0
    criticas = vis[vis["intensity"] >= limiar_critico * vis["intensity"].max()]["wavelength"].to_numpy()
    achadas = sum(np.any(np.abs(c["Simulado_nm"].to_numpy() - lc) <= 1e-4) for lc in criticas) if n else 0
    s["S_C"] = achadas / len(criticas) if len(criticas) else 0.0
    res |= {"n_criticas": len(criticas), "n_criticas_encontradas": int(achadas)}

    sim_cols = picos_sim.set_index("wavelength")
    exp_cols = picos_exp.set_index("Wavelength")
    def _col(df, chave, col):
        return df[col].reindex(chave.to_numpy()).to_numpy() if col in df else np.full(len(chave), np.nan)
    a_sim = pd.Series(_col(sim_cols, c["Simulado_nm"], "Area_Lorentziana"))
    a_exp = pd.Series(_col(exp_cols, c["Experimental_nm"], "Area_Lorentziana"))
    s["S_A"] = _pearson_pos(a_sim, a_exp) if n > 1 else 0.0

    f_sim = _col(sim_cols, c["Simulado_nm"], "FWHM")
    f_exp = _col(exp_cols, c["Experimental_nm"], "FWHM_Fit")
    if fwhm_instrumental:
        f_sim = np.maximum(np.nan_to_num(f_sim), fwhm_instrumental)
    s["S_W"] = _s_largura(f_exp, f_sim, c["Intensidade_Exp"]) if n else 0.0

    total = sum(pesos.values())
    k = sum(pesos[nome] * s[nome] for nome in pesos) / (total if total else 1)
    return res | s | {"k_det": float(k), "status": classificar(k)}


def kdet_alias(
    correlacao: pd.DataFrame,
    picos_sim: pd.DataFrame,
    janela: tuple[float, float],
    delta_lambda: float = 0.2,
    limiar: float = 0.5,
) -> dict:
    """k_det do ALIAS (Noël et al., 2025, eqs. 3–6).

    * ``k_sim`` – similaridade de cosseno entre emissividades teóricas ε_i e
      intensidades experimentais I_i das linhas detectadas (eq. 3);
    * ``k_rate`` – soma das ε das linhas detectadas / soma das ε de todas as
      linhas teóricas na janela (eq. 4);
    * ``k_shift`` – 1 − |λ_th − λ_exp|/Δλ, média ponderada por ε (eq. 5);
    * ``k_det = k_rate · (k_shift/N + (N−1)/N · k_sim)`` (eq. 6), com N o
      número de linhas detectadas. Presente se ``k_det > limiar`` (0,5).

    Parameters
    ----------
    correlacao : pandas.DataFrame
        ``correlacao_picos.csv``.
    picos_sim : pandas.DataFrame
        Linhas teóricas (``wavelength``, ``intensity`` = emissividade).
    janela : (float, float)
        Faixa espectral medida (nm).
    delta_lambda : float, default 0.2
        Δλ da eq. 5; aqui igual à tolerância de casamento.
    limiar : float, default 0.5
        C_th do ALIAS.
    """
    vis = picos_sim[(picos_sim["wavelength"] >= janela[0]) & (picos_sim["wavelength"] <= janela[1])]
    n = len(correlacao)
    if n == 0 or vis.empty:
        return {"k_sim": 0.0, "k_rate": 0.0, "k_shift": 0.0, "k_det_alias": 0.0,
                "presente": False, "N": n}
    eps = correlacao["Intensidade_Sim"].to_numpy(float)
    inten = correlacao["Intensidade_Exp"].to_numpy(float)
    k_sim = float(eps @ inten / (np.linalg.norm(eps) * np.linalg.norm(inten)))
    k_rate = float(eps.sum() / vis["intensity"].sum())
    shift = 1 - correlacao["Erro_Absoluto"].to_numpy(float) / delta_lambda
    k_shift = float(np.average(shift, weights=eps)) if eps.sum() > 0 else float(shift.mean())
    k = k_rate * (k_shift / n + (n - 1) / n * k_sim)
    return {"k_sim": k_sim, "k_rate": k_rate, "k_shift": k_shift,
            "k_det_alias": float(k), "presente": bool(k > limiar), "N": n}
