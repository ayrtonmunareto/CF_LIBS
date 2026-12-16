"""Coeficientes de certeza de identificação de um elemento.

Duas versões convivem aqui:

* :func:`kdet_alias` – **critério oficial de presença** (decisão de 07/12/2026):
  a definição original do ALIAS (Noël et al., 2025, Spectrochim. Acta B 231,
  107255, eqs. 3 a 6) com k_sim, k_rate, k_shift e limiar C_th = 0,5.
* :func:`kdet_completo` – extensão do ALIAS (dez/2026) que usa a
  autocalibração da amostra: só cobra linhas detectáveis acima do ruído,
  desconta casamentos ao acaso, usa σ_λ medido na amostra, ignora linhas
  com suspeita de autoabsorção na forma do espectro, inclui a ordem das
  intensidades (Spearman) e penaliza picos disputados por outro elemento.
  É o critério de presença padrão da interface; os outros dois continuam
  calculados e exibidos.
* :func:`kdet_projeto` – **diagnóstico complementar**: o k_det do notebook
  (célula ``calcular_certeza_material``) com sete sub-índices (S_λ, S_I, S_A,
  S_H, S_C, S_D, S_W).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["kdet_projeto", "kdet_alias", "kdet_completo", "classificar", "classificar_confianca",
           "PESOS_PADRAO", "PESOS_NOTEBOOK", "filtrar_outliers", "prior_abundancia",
           "nivel_confianca_alias", "ABUNDANCIA_CROSTA_PCT", "densidade_local"]

#: Pesos do notebook (0,15/0,15/0,15/0,20/0,15/0,20) multiplicados por 0,9
#: para abrir espaço ao S_W com 0,10 (decisão de 07/12/2026). Soma = 1.
PESOS_PADRAO = {"S_lambda": 0.135, "S_I": 0.135, "S_A": 0.135, "S_H": 0.18,
                "S_C": 0.135, "S_D": 0.18, "S_W": 0.10}
#: Pesos do notebook limpo, sem S_W, para reproduzir resultados antigos.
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


def _s_largura(fwhm_exp, fwhm_ref) -> float:
    """Similaridade de largura S_W (Testes_3.ipynb, célula 39).

    ``S_W = max(0, 1 − média(|FWHM_ref − FWHM_exp| / max(FWHM_ref, FWHM_exp)))``.
    Pares com largura ausente ou nula são ignorados.

    A versão do Dossiê (§4), com penalidade logística assimétrica e fator 1,20,
    não foi recuperada; esta é a última versão registrada em código.
    """
    fe, fr = (np.asarray(v, float) for v in (fwhm_exp, fwhm_ref))
    ok = (fe > 0) & (fr > 0) & np.isfinite(fe) & np.isfinite(fr)
    if not ok.any():
        return 0.0
    erro = np.abs(fr[ok] - fe[ok]) / np.maximum(fr[ok], fe[ok])
    return float(max(0.0, 1 - erro.mean()))


def kdet_projeto(
    correlacao: pd.DataFrame,
    picos_sim: pd.DataFrame,
    picos_exp: pd.DataFrame,
    tolerancia: float = 0.2,
    limiar_empate: float = 0.15,
    limiar_critico: float = 0.70,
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
      teórico) encontradas. 70 %, valor que rodou no notebook (o Dossiê
      fala em 80 %); decisão de 07/12/2026;
    * ``S_D`` = linhas correlacionadas / linhas teóricas na janela;
    * ``S_W`` = similaridade de largura (ver :func:`_s_largura`), peso 0,10.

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
        Pesos de cada sub-índice; padrão :data:`PESOS_PADRAO`.
    fwhm_instrumental : float, optional
        Largura instrumental (nm) usada como piso da referência de S_W.

    Returns
    -------
    dict
        Sub-índices, ``k_det``, ``status`` e contagens.
    """
    pesos = {**PESOS_PADRAO, **(pesos or {})}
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
    # Como na célula 39: as duas larguras medidas do mesmo jeito (peak_widths).
    f_exp = _col(exp_cols, c["Experimental_nm"], "FWHM_nm")
    if fwhm_instrumental:
        f_sim = np.maximum(np.nan_to_num(f_sim), fwhm_instrumental)
    s["S_W"] = _s_largura(f_exp, f_sim) if n else 0.0

    total = sum(pesos.values())
    k = sum(pesos[nome] * s[nome] for nome in pesos) / (total if total else 1)
    return res | s | {"k_det": float(k), "status": classificar(k)}


def kdet_alias(
    correlacao: pd.DataFrame,
    picos_sim: pd.DataFrame,
    janela: tuple[float, float],
    delta_lambda: float = 0.2,
    limiar: float = 0.5,
    filtro_outliers: bool = True,
    fator_outlier: float = 5.0,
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
    filtro_outliers : bool, default True
        Filtro do material suplementar do ALIAS (seção D): com o nível
        L = Σ I / Σ ε (média de I/ε ponderada por ε), só entram no cosseno
        as linhas com I < ``fator_outlier``·L·ε. Tira linhas fracas do
        elemento somadas a linhas fortes de outro.
    """
    vis = picos_sim[(picos_sim["wavelength"] >= janela[0]) & (picos_sim["wavelength"] <= janela[1])]
    n = len(correlacao)
    if n == 0 or vis.empty:
        return {"k_sim": 0.0, "k_rate": 0.0, "k_shift": 0.0, "k_det_alias": 0.0,
                "presente": False, "N": n}
    eps = correlacao["Intensidade_Sim"].to_numpy(float)
    inten = correlacao["Intensidade_Exp"].to_numpy(float)
    manter = filtrar_outliers(eps, inten, fator_outlier) if filtro_outliers else np.ones(n, bool)
    e_k, i_k = eps[manter], inten[manter]
    nk = np.linalg.norm(e_k) * np.linalg.norm(i_k)
    k_sim = float(e_k @ i_k / nk) if nk > 0 else 0.0
    k_rate = float(eps.sum() / vis["intensity"].sum())
    # Escolhas manuais fora da janela davam k_shift negativo: limita a [0, 1].
    shift = np.clip(1 - correlacao["Erro_Absoluto"].to_numpy(float) / delta_lambda, 0.0, 1.0)
    k_shift = float(np.average(shift, weights=eps)) if eps.sum() > 0 else float(shift.mean())
    k = k_rate * (k_shift / n + (n - 1) / n * k_sim)
    return {"k_sim": k_sim, "k_rate": k_rate, "k_shift": k_shift,
            "k_det_alias": float(k), "presente": bool(k > limiar), "N": n,
            "N_outliers": int((~manter).sum())}


def filtrar_outliers(eps, inten, fator: float = 5.0) -> np.ndarray:
    """Máscara das linhas mantidas no k_sim (ALIAS, material suplementar §D).

    Nível L = Σ I / Σ ε; mantém I < fator·L·ε. Se o filtro tiraria todas as
    linhas, mantém todas.
    """
    eps = np.asarray(eps, float)
    inten = np.asarray(inten, float)
    if eps.sum() <= 0 or len(eps) < 2:
        return np.ones(len(eps), bool)
    nivel = inten.sum() / eps.sum()
    m = inten < fator * nivel * eps
    return m if m.any() else np.ones(len(eps), bool)


#: Abundância na crosta continental (% em massa), CRC Handbook of Chemistry and
#: Physics, "Abundance of elements in the earth's crust and in the sea" (Rumble,
#: ed., 2019). Usada só pelo prior P_ab do ALIAS.
ABUNDANCIA_CROSTA_PCT = {
    "O": 46.1, "Si": 28.2, "Al": 8.23, "Fe": 5.63, "Ca": 4.15, "Na": 2.36, "Mg": 2.33,
    "K": 2.09, "Ti": 0.565, "H": 0.14, "P": 0.105, "Mn": 0.095, "F": 0.0585, "Ba": 0.0425,
    "Sr": 0.037, "S": 0.035, "C": 0.02, "Zr": 0.0165, "V": 0.012, "Cl": 0.0145,
    "Cr": 0.0102, "Rb": 0.009, "Ni": 0.0084, "Zn": 0.007, "Ce": 0.00665, "Cu": 0.006,
    "Nd": 0.00415, "La": 0.0039, "Y": 0.0033, "Co": 0.0025, "Sc": 0.0022, "Li": 0.002,
    "N": 0.0019, "Nb": 0.002, "Ga": 0.0019, "Pb": 0.0014, "B": 0.001, "Th": 0.00096,
    "Pr": 0.00092, "Sm": 0.000705, "Gd": 0.00062, "Dy": 0.00052, "Er": 0.00035,
    "Yb": 0.00032, "Hf": 0.0003, "Cs": 0.0003, "Be": 0.00028, "Sn": 0.00023, "Eu": 0.0002,
    "U": 0.00027, "Ta": 0.0002, "As": 0.00018, "Ge": 0.00015, "Mo": 0.00012, "W": 0.000125,
    "Ho": 0.00013, "Tb": 0.00012, "Tl": 0.000085, "Tm": 0.000052, "Lu": 0.00008,
    "Sb": 0.00002, "I": 0.000045, "Bi": 0.0000085, "Cd": 0.000015, "In": 0.000025,
    "Ag": 0.0000075, "Se": 0.000005, "Hg": 0.0000085, "Pd": 0.0000015, "Pt": 0.0000005,
    "Au": 0.0000004, "Te": 0.0000001, "Rh": 0.0000001, "Re": 0.00000007, "Ir": 0.0000001,
    "Os": 0.00000015, "Ru": 0.0000001,
}


def prior_abundancia(elemento: str, prior: str | dict = "crosta") -> float:
    """P_ab do ALIAS (material suplementar §E).

    ``'crosta'``: 1 se a abundância crustal > 0,01 %, 0,5 se < 10⁻⁶ %, 0,75
    no meio (Noël et al., 2025). ``'nenhum'``: 1 para todos (ligas e amostras
    em que a crosta não é referência). Um dicionário ``{El: P}`` define um
    prior por matriz; elementos ausentes recebem 0,75.
    """
    if isinstance(prior, dict):
        return float(prior.get(elemento, 0.75))
    if prior == "nenhum":
        return 1.0
    a = ABUNDANCIA_CROSTA_PCT.get(elemento)
    if a is None:
        return 0.75
    return 1.0 if a > 0.01 else (0.5 if a < 1e-6 else 0.75)


def nivel_confianca_alias(k_det: float, forte_encontrada: bool, i_forte_exp: float,
                          limiar_intensidade: float, elemento: str,
                          prior: str | dict = "crosta") -> dict:
    """CL = k_det · P_maj · P_SNR · P_ab (ALIAS, material suplementar §E).

    * P_maj = 1 se a linha mais forte prevista foi detectada, senão 0,5;
    * P_SNR = Φ(I/I_th), Φ a distribuição normal acumulada, I a intensidade
      da linha detectada mais forte do elemento e I_th o limiar de detecção;
    * P_ab = :func:`prior_abundancia`.

    O CL é um produto de fatores heurísticos, não uma probabilidade
    calibrada; serve de variável para a calibração logística
    (:mod:`cflibs.validacao`).
    """
    from scipy.stats import norm

    p_maj = 1.0 if forte_encontrada else 0.5
    if limiar_intensidade and np.isfinite(limiar_intensidade) and limiar_intensidade > 0 \
            and np.isfinite(i_forte_exp):
        p_snr = float(norm.cdf(i_forte_exp / limiar_intensidade))
    else:
        p_snr = 1.0
    p_ab = prior_abundancia(elemento, prior)
    return {"CL": float(k_det * p_maj * p_snr * p_ab), "P_maj": p_maj, "P_SNR": p_snr, "P_ab": p_ab}


def classificar_confianca(k: float, n: int, forte_encontrada: bool, limiar: float = 0.5) -> str:
    """Nível de confiança da identificação (``'alta'``, ``'media'``, ``'baixa'``, ``'ausente'``).

    * alta: k ≥ 0,7, pelo menos 3 linhas e a linha mais forte prevista encontrada;
    * media: k ≥ ``limiar``;
    * baixa: ``limiar`` − 0,2 ≤ k < ``limiar`` (elemento duvidoso, pede confirmação);
    * ausente: abaixo disso.
    """
    if k >= 0.7 and n >= 3 and forte_encontrada:
        return "alta"
    if k >= limiar:
        return "media"
    if k >= limiar - 0.2:
        return "baixa"
    return "ausente"


def kdet_completo(
    correlacao: pd.DataFrame,
    picos_sim: pd.DataFrame,
    picos_exp: pd.DataFrame,
    janela: tuple[float, float],
    tolerancia: float = 0.2,
    sigma_lambda: float | None = None,
    ruido: float | None = None,
    fator_escala: float | None = None,
    compartilhados=None,
    peso_compartilhado: float = 0.5,
    limiar: float = 0.5,
    n_sigma_deteccao: float = 3.0,
    janela_densidade_nm: float | None = 5.0,
    filtro_outliers: bool = True,
    fator_outlier: float = 5.0,
) -> dict:
    """k_det completo: ALIAS (eq. 6) com as correções da autocalibração.

    ``k = k_rate* · k_int · (k_shift*/N + (N−1)/N · (k_sim* + k_rank)/2)``

    * ``k_rate*`` – como a eq. 4 do ALIAS (Noël et al., 2025), mas só sobre
      as linhas **detectáveis**: intensidade prevista
      ``fator_escala·ε`` ≥ ``n_sigma_deteccao``·ruído (critério 3σ de
      detecção, IUPAC). Em seguida é corrigido pela chance de um casamento
      ao acaso, ``p₀ = 1 − exp(−ρ·2Δλ)`` (ρ = picos experimentais por nm,
      processo de Poisson), na forma do κ de Cohen (1960):
      ``(k_rate − p₀)/(1 − p₀)``. Com ``janela_densidade_nm``, ρ é a
      densidade **local** de picos em ±janela de cada linha detectável
      (sem contar os picos já atribuídos ao próprio elemento) e p₀ é a média
      ponderada por ε dos p₀ de cada linha: no UV de solos a densidade é
      várias vezes a média global e o acaso fica subestimado;
    * ``k_shift*`` – média ponderada por ε de ``exp(−Δ²/2σ²)`` (gaussiana)
      com σ = incerteza de posição medida na autocalibração (piso Δλ/4); a
      versão linear do ALIAS trata 0,01 e 0,1 nm quase igual quando Δλ = 0,2;
    * ``k_sim*`` – cosseno da eq. 3 sem as linhas com suspeita de
      autoabsorção (achatadas pelo plasma, distorcem a forma) e, com
      ``filtro_outliers``, sem as linhas fortes demais para o nível do
      elemento (:func:`filtrar_outliers`, ALIAS suplementar §D);
    * ``k_rank`` – correlação de Spearman entre ε e I_exp (ordem das linhas,
      robusta a erro de resposta espectral), truncada em 0;
    * ``k_int`` – ``1 − (1 − peso_compartilhado)·f``, com f a fração de ε em
      picos também atribuídos a outro elemento provável (interferência).

    Parameters
    ----------
    correlacao : pandas.DataFrame
        ``correlacao_picos.csv`` (com ``Suspeita_Autoabsorcao`` se houver).
    picos_sim : pandas.DataFrame
        Linhas teóricas (``wavelength``, ``intensity``).
    picos_exp : pandas.DataFrame
        ``picos.csv`` (para a densidade de picos).
    janela : (float, float)
        Faixa espectral medida (nm).
    tolerancia : float
        Δλ de casamento usado (nm).
    sigma_lambda : float, optional
        Incerteza de posição da autocalibração (nm).
    ruido : float, optional
        Ruído da linha de base (mesma escala de ``Intensidade_Exp``).
    fator_escala : float, optional
        I_exp/ε (ajuste por razão de linhas). Se ausente, usa a mediana de
        I_exp/ε das linhas casadas sem autoabsorção.
    compartilhados : iterable of float, optional
        ``Experimental_nm`` dos picos disputados com outros elementos.
    limiar : float, default 0.5
        Limiar de presença (C_th do ALIAS).

    Returns
    -------
    dict
        ``k_completo``, ``presente_completo``, ``confianca`` e os termos.
    """
    vazio = {"k_completo": 0.0, "presente_completo": False, "confianca": "ausente",
             "k_rate_det": 0.0, "p_acaso": np.nan, "k_shift_g": 0.0, "k_sim_sa": 0.0,
             "k_rank": 0.0, "k_int": 1.0, "N_detectaveis": 0, "N_casadas": 0,
             "forte_encontrada": False}
    vis = picos_sim[(picos_sim["wavelength"] >= janela[0]) & (picos_sim["wavelength"] <= janela[1])]
    c = correlacao.copy()
    n = len(c)
    if n == 0 or vis.empty:
        return vazio
    eps_c = c["Intensidade_Sim"].to_numpy(float)
    i_c = c["Intensidade_Exp"].to_numpy(float)
    sus = (c["Suspeita_Autoabsorcao"].to_numpy(bool) if "Suspeita_Autoabsorcao" in c
           else np.zeros(n, bool))
    boas = ~sus if (~sus).sum() >= 1 else np.ones(n, bool)

    # intensidade prevista -> linhas detectáveis
    if not fator_escala or not np.isfinite(fator_escala) or fator_escala <= 0:
        r = i_c[boas] / np.clip(eps_c[boas], 1e-12, None)
        fator_escala = float(np.median(r)) if len(r) else np.nan
    eps_v = vis["intensity"].to_numpy(float)
    if ruido and np.isfinite(ruido) and np.isfinite(fator_escala):
        det = fator_escala * eps_v >= n_sigma_deteccao * ruido
        if not det.any():
            det = eps_v >= eps_v.max()
    else:
        det = np.ones(len(eps_v), bool)
    lam_v = vis["wavelength"].to_numpy(float)
    lam_det = lam_v[det]
    casada_det = np.isin(np.round(c["Simulado_nm"].to_numpy(float), 6), np.round(lam_det, 6))
    k_rate = float(eps_c[casada_det].sum() / eps_v[det].sum()) if eps_v[det].sum() > 0 else 0.0
    k_rate = min(k_rate, 1.0)
    # chance de casar ao acaso (Poisson)
    largura = max(janela[1] - janela[0], 1e-9)
    if janela_densidade_nm:
        # picos já atribuídos a este elemento não contam como "fundo" de acaso
        lp = picos_exp["Wavelength"].to_numpy(float)
        lp = lp[~np.isin(np.round(lp, 6), np.round(c["Experimental_nm"].to_numpy(float), 6))]
        rho_i = densidade_local(lp, lam_det, janela_densidade_nm, janela)
        p0_i = 1 - np.exp(-rho_i * 2 * tolerancia)
        w_det = eps_v[det]
        p0 = float(np.average(p0_i, weights=w_det)) if w_det.sum() > 0 else float(p0_i.mean())
        rho = float(np.average(rho_i, weights=w_det)) if w_det.sum() > 0 else float(rho_i.mean())
    else:
        rho = len(picos_exp) / largura
        p0 = float(1 - np.exp(-rho * 2 * tolerancia))
    k_rate_c = max(0.0, (k_rate - p0) / (1 - p0)) if p0 < 1 else 0.0
    forte = float(lam_v[np.argmax(eps_v)])
    forte_ok = bool(np.any(np.abs(c["Simulado_nm"].to_numpy(float) - forte) <= 1e-6))

    # posição (gaussiana)
    sig = max(sigma_lambda if sigma_lambda and np.isfinite(sigma_lambda) else tolerancia / 2,
              tolerancia / 4)
    d = (c["Experimental_nm"] - c["Simulado_nm"]).to_numpy(float)
    g = np.exp(-0.5 * (d / sig) ** 2)
    k_shift = float(np.average(g, weights=eps_c)) if eps_c.sum() > 0 else float(g.mean())

    # forma (sem autoabsorção)
    if filtro_outliers:
        novo = boas & filtrar_outliers(eps_c, i_c, fator_outlier)
        if novo.any():   # o filtro nunca esvazia o conjunto já sem autoabsorção
            boas = novo
    e_b, i_b = eps_c[boas], i_c[boas]
    nb = np.linalg.norm(e_b) * np.linalg.norm(i_b)
    k_sim = float(e_b @ i_b / nb) if nb > 0 else 0.0
    if boas.sum() >= 3:
        from scipy.stats import spearmanr

        rho_s = spearmanr(e_b, i_b).statistic
        k_rank = 0.0 if not np.isfinite(rho_s) else max(0.0, float(rho_s))
    else:
        k_rank = k_sim

    # interferência
    k_int = 1.0
    if compartilhados is not None and len(compartilhados):
        comp = np.isin(np.round(c["Experimental_nm"].to_numpy(float), 6),
                       np.round(np.asarray(list(compartilhados), float), 6))
        f = float(eps_c[comp].sum() / eps_c.sum()) if eps_c.sum() > 0 else 0.0
        k_int = 1 - (1 - peso_compartilhado) * f

    forma = 0.5 * (k_sim + k_rank)
    k = k_rate_c * k_int * (k_shift / n + (n - 1) / n * forma)
    k = float(np.clip(k, 0, 1))
    return {"k_completo": k, "presente_completo": bool(k >= limiar),
            "confianca": classificar_confianca(k, n, forte_ok, limiar),
            "k_rate_det": k_rate_c, "k_rate_bruto": k_rate, "p_acaso": p0,
            "k_shift_g": k_shift, "k_sim_sa": k_sim, "k_rank": k_rank, "k_int": k_int,
            "N_detectaveis": int(det.sum()), "N_casadas": n, "forte_encontrada": forte_ok,
            "sigma_usado_nm": sig, "fator_escala_usado": fator_escala, "rho_picos_nm": rho,
            "I_forte_exp": float(np.max(i_c)) if n else np.nan}


def densidade_local(lam_picos, lam_linhas, meia_janela_nm: float = 5.0, faixa=None) -> np.ndarray:
    """Picos experimentais por nm em ±``meia_janela_nm`` de cada linha.

    A janela é cortada na faixa medida, para não subestimar ρ nas pontas.
    """
    lp = np.sort(np.asarray(lam_picos, float))
    ll = np.asarray(lam_linhas, float)
    lo, hi = ll - meia_janela_nm, ll + meia_janela_nm
    if faixa is not None:
        lo, hi = np.maximum(lo, faixa[0]), np.minimum(hi, faixa[1])
    n = np.searchsorted(lp, hi, "right") - np.searchsorted(lp, lo, "left")
    return n / np.clip(hi - lo, 1e-9, None)
