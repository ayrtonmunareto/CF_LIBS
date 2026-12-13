"""Correlação entre picos simulados e experimentais e ajuste de escala.

Corresponde às células "Correlação de pontos amostra x simulados" e "Plot de
gráfico com correlação de picos" do notebook.

A versão do notebook pedia ao usuário, com ``input()``, para escolher o pico
experimental quando mais de um caía na janela de ±0,2 nm. Aqui a lógica não
interage com ninguém:

1. :func:`correlacionar_picos` devolve todos os pares candidatos;
2. :func:`resolver_ambiguidades` escolhe um par por linha simulada com uma regra
   automática (padrão: o mais próximo) e lista as linhas ambíguas;
3. a interface (CLI, Streamlit, notebook) mostra as ambíguas e passa as
   escolhas do operador em ``escolhas`` — o mesmo que o menu do notebook fazia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "correlacionar_picos",
    "resolver_ambiguidades",
    "ajustar_escala_por_razao",
    "pontuar_candidatos",
    "PESOS_AMBIGUIDADE",
    "CRITERIOS_AMBIGUIDADE",
]

#: Regras automáticas para linhas com mais de um pico candidato.
CRITERIOS_AMBIGUIDADE = ("mais_proximo", "mais_intenso", "pontuacao")

COLUNAS = ["Simulado_nm", "Intensidade_Sim", "Experimental_nm", "Intensidade_Exp", "Erro_Absoluto"]


def correlacionar_picos(
    picos_sim: pd.DataFrame,
    picos_exp: pd.DataFrame,
    tolerancia: float = 0.2,
) -> pd.DataFrame:
    """Lista todos os pares (simulado, experimental) com |Δλ| ≤ ``tolerancia``.

    Parameters
    ----------
    picos_sim : pandas.DataFrame
        Colunas ``wavelength`` e ``intensity`` (``picos_simulados.csv``).
    picos_exp : pandas.DataFrame
        Colunas ``Wavelength`` e ``Intensidade`` (``picos.csv``).
    tolerancia : float, default 0.2
        Tolerância de casamento em nm (padrão do projeto).

    Returns
    -------
    pandas.DataFrame
        ``Simulado_nm``, ``Intensidade_Sim``, ``Experimental_nm``,
        ``Intensidade_Exp``, ``Erro_Absoluto``.
    """
    s = picos_sim[["wavelength", "intensity"]].to_numpy(float)
    e = picos_exp[["Wavelength", "Intensidade"]].to_numpy(float)
    if len(s) == 0 or len(e) == 0:
        return pd.DataFrame(columns=COLUNAS)
    dist = np.abs(s[:, [0]] - e[None, :, 0])
    i, j = np.nonzero(dist <= tolerancia)
    return pd.DataFrame({
        "Simulado_nm": s[i, 0], "Intensidade_Sim": s[i, 1],
        "Experimental_nm": e[j, 0], "Intensidade_Exp": e[j, 1],
        "Erro_Absoluto": dist[i, j],
    }).sort_values(["Simulado_nm", "Erro_Absoluto"]).reset_index(drop=True)


#: Pesos do critério de ambiguidade ``'pontuacao'`` (média geométrica ponderada).
PESOS_AMBIGUIDADE = {"posicao": 1.0, "intensidade": 1.0, "largura": 0.5, "snr": 0.5}

#: Fator que vale 1 desvio-padrão na escala log para intensidade (3×) e largura (2×).
_FATOR_INT, _FATOR_LARG = 3.0, 2.0
_CUSTO_SEM_PAR = 1e6     # custo de deixar uma linha sem pico na atribuição global


def _atributos_exp(pares: pd.DataFrame, picos_exp: pd.DataFrame | None) -> pd.DataFrame:
    """FWHM e SNR do pico experimental de cada par (procura pelo λ mais próximo)."""
    out = pd.DataFrame(index=pares.index, data={"FWHM_Exp": np.nan, "SNR_Exp": np.nan})
    if picos_exp is None or picos_exp.empty or pares.empty:
        return out
    e = picos_exp.sort_values("Wavelength").reset_index(drop=True)
    we = e["Wavelength"].to_numpy(float)
    x = pares["Experimental_nm"].to_numpy(float)
    idx = np.clip(np.searchsorted(we, x), 1, max(len(we) - 1, 1))
    idx = np.where(np.abs(we[idx - 1] - x) <= np.abs(we[np.minimum(idx, len(we) - 1)] - x), idx - 1, idx)
    idx = np.clip(idx, 0, len(we) - 1)
    fw = next((c for c in ("FWHM_Fit", "FWHM_nm") if c in e), None)
    if fw is not None:
        f = e[fw].to_numpy(float)[idx]
        if fw == "FWHM_Fit" and "FWHM_nm" in e:      # ajuste que não convergiu
            f = np.where(np.isfinite(f) & (f > 0), f, e["FWHM_nm"].to_numpy(float)[idx])
        out["FWHM_Exp"] = f
    if "SNR" in e:
        out["SNR_Exp"] = e["SNR"].to_numpy(float)[idx]
    return out


def pontuar_candidatos(
    pares: pd.DataFrame,
    picos_exp: pd.DataFrame | None = None,
    sigma_nm: float | None = None,
    pesos: dict | None = None,
    fwhm_ref: float | None = None,
) -> pd.DataFrame:
    """Pontua cada par (linha teórica, pico experimental) candidato.

    A ideia é usar o **próprio elemento** como referência: as linhas dele que
    têm um único candidato (sem ambiguidade) dizem qual é o deslocamento
    sistemático de λ, a escala de intensidade e a largura típica naquela
    amostra; cada candidato de uma linha ambígua é então comparado com o
    que essas linhas preveem.

    Sub-pontuações (todas entre 0 e 1):

    * ``S_pos`` – ``exp(−½·((Δ − Δ₀)/σ)²)``: Δ = λ_exp − λ_teo, Δ₀ = mediana
      de Δ nas linhas sem ambiguidade (deslocamento do elemento), σ = incerteza
      de posição (autocalibração ou perfil do aparelho; padrão: metade da
      maior distância candidata);
    * ``S_int`` – ``exp(−½·(ln(I_exp / (f·ε)) / ln 3)²)``: f = mediana de
      I_exp/ε nas linhas sem ambiguidade (intensidade esperada = f·ε).
      Errar por um fator 3 custa 1 desvio-padrão (autoabsorção, erro de T e
      de resposta espectral cabem nessa margem);
    * ``S_larg`` – o mesmo na escala log da largura, com fator 2 = 1σ, contra
      a mediana do FWHM das linhas sem ambiguidade (ou ``fwhm_ref``);
    * ``S_snr`` – ``1/(1 + exp(−(SNR − 3)))``: penaliza picos no nível do
      ruído (critério 3σ).

    ``Pontuacao`` é a média geométrica ponderada por ``pesos``
    (:data:`PESOS_AMBIGUIDADE`). Sem linhas de referência suficientes
    (menos de 2), o termo correspondente vale 1 (neutro).

    Parameters
    ----------
    pares : pandas.DataFrame
        Saída de :func:`correlacionar_picos`.
    picos_exp : pandas.DataFrame, optional
        ``picos.csv`` (para FWHM e SNR).
    sigma_nm : float, optional
        Incerteza de posição (nm).
    pesos : dict, optional
    fwhm_ref : float, optional
        Largura de referência (nm), ex.: FWHM instrumental.

    Returns
    -------
    pandas.DataFrame
        ``pares`` com ``Delta_nm``, ``FWHM_Exp``, ``SNR_Exp``, ``S_pos``,
        ``S_int``, ``S_larg``, ``S_snr`` e ``Pontuacao``.
    """
    pesos = {**PESOS_AMBIGUIDADE, **(pesos or {})}
    g = pares.copy()
    if g.empty:
        for c in ("Delta_nm", "FWHM_Exp", "SNR_Exp", "S_pos", "S_int", "S_larg", "S_snr", "Pontuacao"):
            g[c] = pd.Series(dtype=float)
        return g
    g = pd.concat([g, _atributos_exp(g, picos_exp)], axis=1)
    g["Delta_nm"] = g["Experimental_nm"] - g["Simulado_nm"]
    n_cand = g.groupby("Simulado_nm")["Experimental_nm"].transform("size")
    ref = g[n_cand == 1]
    # deslocamento do elemento
    if len(ref) >= 2:
        w = np.clip(ref["Intensidade_Sim"].to_numpy(float), 1e-12, None)
        d = ref["Delta_nm"].to_numpy(float)
        o = np.argsort(d)
        acum = np.cumsum(w[o])
        d0 = float(d[o][np.searchsorted(acum, acum[-1] / 2)])
    else:
        d0 = 0.0
    tol_max = float(g["Erro_Absoluto"].max()) if len(g) else 0.1
    sig = sigma_nm if sigma_nm and np.isfinite(sigma_nm) and sigma_nm > 0 else max(tol_max / 2, 1e-3)
    g["S_pos"] = np.exp(-0.5 * ((g["Delta_nm"] - d0) / sig) ** 2)
    # intensidade esperada
    ok = (ref["Intensidade_Sim"] > 0) & (ref["Intensidade_Exp"] > 0)
    if ok.sum() >= 2:
        f = float(np.median(ref.loc[ok, "Intensidade_Exp"] / ref.loc[ok, "Intensidade_Sim"]))
        razao = g["Intensidade_Exp"].clip(lower=1e-12) / (f * g["Intensidade_Sim"].clip(lower=1e-12))
        g["S_int"] = np.exp(-0.5 * (np.log(razao) / np.log(_FATOR_INT)) ** 2)
    else:
        g["S_int"] = 1.0
    # largura
    wref = fwhm_ref if fwhm_ref and np.isfinite(fwhm_ref) and fwhm_ref > 0 else np.nan
    fr = ref["FWHM_Exp"].to_numpy(float) if "FWHM_Exp" in ref else np.array([])
    fr = fr[np.isfinite(fr) & (fr > 0)]
    if len(fr) >= 2:
        wref = float(np.median(fr))
    fe = g["FWHM_Exp"].to_numpy(float)
    if np.isfinite(wref):
        lw = np.where(np.isfinite(fe) & (fe > 0), np.log(np.clip(fe, 1e-12, None) / wref), 0.0)
        g["S_larg"] = np.exp(-0.5 * (lw / np.log(_FATOR_LARG)) ** 2)
    else:
        g["S_larg"] = 1.0
    # sinal/ruído
    snr = g["SNR_Exp"].to_numpy(float)
    g["S_snr"] = np.where(np.isfinite(snr), 1 / (1 + np.exp(-(snr - 3))), 1.0)
    nomes = {"posicao": "S_pos", "intensidade": "S_int", "largura": "S_larg", "snr": "S_snr"}
    tot = sum(pesos.get(k, 0.0) for k in nomes) or 1.0
    log_s = sum(pesos.get(k, 0.0) * np.log(np.clip(g[c].to_numpy(float), 1e-12, 1.0))
                for k, c in nomes.items())
    g["Pontuacao"] = np.exp(log_s / tot)
    g.attrs.update({"deslocamento_elemento_nm": d0, "sigma_nm": sig})
    return g


def _atribuir_um_para_um(g: pd.DataFrame, custo: pd.Series, bloqueados: set) -> dict:
    """Atribuição global (algoritmo húngaro): cada pico serve a no máximo uma linha.

    ``custo`` é indexado como ``g``. Retorna ``{Simulado_nm: índice do par
    em g}``; linhas que perderam o pico e não têm outro candidato livre ficam
    de fora.
    """
    from scipy.optimize import linear_sum_assignment

    g = g[~g["Experimental_nm"].round(6).isin(bloqueados)]
    if g.empty:
        return {}
    linhas = np.sort(g["Simulado_nm"].unique())
    picos = np.sort(g["Experimental_nm"].unique())
    li = {v: i for i, v in enumerate(linhas)}
    pj = {v: j for j, v in enumerate(picos)}
    n, m = len(linhas), len(picos)
    M = np.full((n, m + n), _CUSTO_SEM_PAR * 10)
    M[np.arange(n), m + np.arange(n)] = _CUSTO_SEM_PAR       # coluna "sem pico" de cada linha
    idx = np.full((n, m), -1)
    for k, s, e in zip(g.index, g["Simulado_nm"], g["Experimental_nm"]):
        i, j = li[s], pj[e]
        c = float(custo.loc[k])
        if c < M[i, j]:
            M[i, j], idx[i, j] = c, k
    r, c = linear_sum_assignment(M)
    return {linhas[i]: int(idx[i, j]) for i, j in zip(r, c) if j < m and idx[i, j] >= 0}


def resolver_ambiguidades(
    pares: pd.DataFrame,
    criterio: str = "mais_proximo",
    escolhas: dict | None = None,
    espectro: pd.DataFrame | None = None,
    picos_exp: pd.DataFrame | None = None,
    sigma_nm: float | None = None,
    pesos: dict | None = None,
    fwhm_ref: float | None = None,
    um_para_um: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Escolhe um pico experimental por linha simulada.

    Parameters
    ----------
    pares : pandas.DataFrame
        Saída de :func:`correlacionar_picos`.
    criterio : {'mais_proximo', 'mais_intenso', 'pontuacao'}
        Regra automática para linhas com mais de um candidato. ``'pontuacao'``
        usa :func:`pontuar_candidatos` (posição corrigida pelo deslocamento do
        próprio elemento, intensidade esperada, largura e SNR).
    escolhas : dict, optional
        Decisões do operador, ``{Simulado_nm: valor}``, com ``valor``:

        * ``None`` – descarta a linha simulada (comando ``n`` do notebook);
        * ``int`` – índice do candidato (ordem de ``Erro_Absoluto``);
        * ``float`` – comprimento de onda digitado; a intensidade é lida em
          ``espectro`` no ponto mais próximo.
    espectro : pandas.DataFrame, optional
        ``Wavelength``/``Intensidade`` (``medias.csv``), necessário para
        escolhas por comprimento de onda.
    picos_exp, sigma_nm, pesos, fwhm_ref
        Usados pelo critério ``'pontuacao'`` (ver :func:`pontuar_candidatos`).
    um_para_um : bool, default True
        Um pico experimental explica no máximo uma linha teórica do mesmo
        elemento. A atribuição é global (algoritmo húngaro; Kuhn, 1955)
        minimizando Σ distância (``mais_proximo``), Σ −ln I (``mais_intenso``)
        ou Σ −ln pontuação (``pontuacao``). Antes (v0.3.0) duas linhas podiam
        ficar com o mesmo pico e inflar o k_det.

    Returns
    -------
    final : pandas.DataFrame
        Um par por linha simulada (``correlacao_picos.csv``), com ``Origem`` =
        ``'unico'``, ``'automatico'`` ou ``'operador'`` e, no critério
        ``'pontuacao'``, ``Pontuacao`` e ``Margem`` (razão entre a melhor e a
        segunda pontuação; < 1,5 = decisão apertada).
    ambiguos : pandas.DataFrame
        Todos os candidatos das linhas que tinham mais de um, com ``Candidato``
        (índice usado em ``escolhas``) e, no critério ``'pontuacao'``, as
        sub-pontuações.
    """
    if criterio not in CRITERIOS_AMBIGUIDADE:
        raise ValueError(f"criterio deve ser um de {CRITERIOS_AMBIGUIDADE}")
    escolhas = {round(float(k), 6): v for k, v in (escolhas or {}).items()}
    colunas = COLUNAS + ["Origem"] + (["Pontuacao", "Margem"] if criterio == "pontuacao" else [])
    if pares.empty:
        return (pd.DataFrame(columns=colunas),
                pd.DataFrame(columns=COLUNAS + ["Candidato"]))
    g_all = pares.sort_values(["Simulado_nm", "Erro_Absoluto"]).reset_index(drop=True)
    g_all["Candidato"] = g_all.groupby("Simulado_nm").cumcount()
    if criterio == "pontuacao":
        g_all = pontuar_candidatos(g_all, picos_exp, sigma_nm, pesos, fwhm_ref)
        custo = -np.log(np.clip(g_all["Pontuacao"].to_numpy(float), 1e-12, 1.0))
    elif criterio == "mais_intenso":
        imax = max(float(g_all["Intensidade_Exp"].max()), 1e-12)
        custo = -np.log(np.clip(g_all["Intensidade_Exp"].to_numpy(float) / imax, 1e-12, 1.0))
    else:
        custo = g_all["Erro_Absoluto"].to_numpy(float)
    n_cand = g_all.groupby("Simulado_nm")["Experimental_nm"].transform("size")

    linhas, bloqueados, operador = [], set(), {}
    for sim_nm, g in g_all.groupby("Simulado_nm", sort=True):
        chave = round(float(sim_nm), 6)
        if chave not in escolhas:
            continue
        v = escolhas[chave]
        operador[sim_nm] = True
        if v is None:
            continue
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            r = g.iloc[int(v)][COLUNAS].to_dict()
        else:
            if espectro is None:
                raise ValueError("escolha por comprimento de onda requer 'espectro'")
            k = (espectro["Wavelength"] - float(v)).abs().idxmin()
            r = {"Simulado_nm": sim_nm, "Intensidade_Sim": g["Intensidade_Sim"].iloc[0],
                 "Experimental_nm": float(v),
                 "Intensidade_Exp": float(espectro.loc[k, "Intensidade"]),
                 "Erro_Absoluto": abs(sim_nm - float(v))}
        r["Origem"] = "operador"
        bloqueados.add(round(float(r["Experimental_nm"]), 6))
        linhas.append(r)

    livres = g_all[~g_all["Simulado_nm"].isin(list(operador))]
    if um_para_um:
        esc = _atribuir_um_para_um(livres, pd.Series(custo, index=g_all.index).loc[livres.index],
                                   bloqueados)
    else:
        esc = {s: int(gr.index[np.argmin(custo[gr.index])]) for s, gr in livres.groupby("Simulado_nm")}
    for sim_nm, i in esc.items():
        r = g_all.loc[i, COLUNAS].to_dict()
        r["Origem"] = "unico" if n_cand.loc[i] == 1 else "automatico"
        if criterio == "pontuacao":
            sc = np.sort(g_all.loc[g_all["Simulado_nm"] == sim_nm, "Pontuacao"].to_numpy(float))[::-1]
            r["Pontuacao"] = float(g_all.loc[i, "Pontuacao"])
            r["Margem"] = float(sc[0] / max(sc[1], 1e-12)) if len(sc) > 1 else np.inf
        linhas.append(r)
    final = (pd.DataFrame(linhas, columns=colunas).sort_values("Simulado_nm").reset_index(drop=True)
             if linhas else pd.DataFrame(columns=colunas))
    amb = g_all[n_cand > 1]
    ambiguos = amb.reset_index(drop=True) if len(amb) else pd.DataFrame(columns=COLUNAS + ["Candidato"])
    return final, ambiguos


def ajustar_escala_por_razao(
    correlacao: pd.DataFrame,
    tolerancia: float = 0.2,
) -> dict:
    """Fator de escala simulado→experimental usando um par opticamente fino.

    Percorre os pares de linhas em ordem decrescente de intensidade
    experimental e aceita o primeiro par cuja razão experimental concorda com
    a simulada, ``|(I1/I2)_exp / (I1/I2)_sim − 1| < tolerancia``. Linhas
    ressonantes autoabsorvidas (ex.: Cu 324,75 nm) quebram essa razão e são
    puladas. Sem par válido, usa a razão do pico mais intenso.

    Pares rejeitados em que a linha teoricamente mais forte aparece fraca
    demais (``razão_exp/razão_sim < 1 − tolerancia``) marcam essa linha como
    suspeita de autoabsorção, para tratamento posterior com o SAC (Fase C).

    Parameters
    ----------
    correlacao : pandas.DataFrame
        ``correlacao_picos.csv``.
    tolerancia : float, default 0.2
        Desvio relativo aceito entre as razões (valor que rodou no notebook;
        mantido por decisão de 07/12/2026. Com 0,7, o par autoabsorvido
        Cu 324,75/327,40 nm seria aceito).

    Returns
    -------
    dict
        ``fator``, ``par`` (tupla de comprimentos de onda ou ``None``),
        ``desvio``, ``encontrado`` e ``suspeitas_autoabsorcao`` (lista de
        comprimentos de onda experimentais).
    """
    c = correlacao.sort_values("Intensidade_Exp", ascending=False).reset_index(drop=True)
    suspeitas: list[float] = []
    if c.empty:
        return {"fator": np.nan, "par": None, "desvio": np.nan, "encontrado": False,
                "suspeitas_autoabsorcao": suspeitas}

    def marcar(i, j, razao):
        # Só marca quando a linha deficiente é a teoricamente mais forte do par:
        # é ela que a autoabsorção atenua. razao < 1 → i está fraca demais.
        si, sj = c.loc[i, "Intensidade_Sim"], c.loc[j, "Intensidade_Sim"]
        if razao < 1 - tolerancia and si >= sj:
            alvo = i
        elif razao > 1 / (1 - tolerancia) and sj > si:
            alvo = j
        else:
            return
        w = float(c.loc[alvo, "Experimental_nm"])
        if w not in suspeitas:
            suspeitas.append(w)

    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            e1, e2 = c.loc[i, "Intensidade_Exp"], c.loc[j, "Intensidade_Exp"]
            s1, s2 = c.loc[i, "Intensidade_Sim"], c.loc[j, "Intensidade_Sim"]
            if s1 == 0 or s2 == 0 or e2 == 0:
                continue
            razao = (e1 / e2) / (s1 / s2)
            desvio = abs(razao - 1)
            if desvio < tolerancia:
                return {"fator": (e1 / s1 + e2 / s2) / 2,
                        "par": (c.loc[i, "Experimental_nm"], c.loc[j, "Experimental_nm"]),
                        "desvio": desvio, "encontrado": True,
                        "suspeitas_autoabsorcao": suspeitas}
            marcar(i, j, razao)
    s0 = c.loc[0, "Intensidade_Sim"]
    return {"fator": c.loc[0, "Intensidade_Exp"] / s0 if s0 else np.nan,
            "par": None, "desvio": np.nan, "encontrado": False,
            "suspeitas_autoabsorcao": suspeitas}


def casar_linhas_banco(
    linhas: pd.DataFrame,
    picos_exp: pd.DataFrame,
    tolerancia: float = 0.05,
    deslocamento: float | str = "auto",
    tolerancia_busca: float = 0.2,
) -> tuple[pd.DataFrame, float]:
    """Casa linhas do banco atômico com picos experimentais (para Boltzmann).

    Diferente de :func:`correlacionar_picos`, aqui a tolerância é estreita e o
    deslocamento sistemático de calibração (ex.: +0,03 a +0,045 nm no ARYELLE
    do cobre) é estimado e descontado antes do casamento.

    Parameters
    ----------
    linhas : pandas.DataFrame
        ``wavelength_nm`` + colunas atômicas (:func:`cflibs.atomic.carregar_linhas`).
    picos_exp : pandas.DataFrame
        ``picos.csv`` (``Wavelength`` e colunas do ajuste Lorentziano).
    tolerancia : float, default 0.05
        |λ_exp − deslocamento − λ_banco| máximo (nm) depois da correção.
    deslocamento : float or 'auto'
        ``'auto'`` usa a mediana de (λ_exp − λ_banco) dos pares mais próximos
        a menos de ``tolerancia_busca``, ponderada pela intensidade.

    Returns
    -------
    casadas : pandas.DataFrame
        Uma linha por linha do banco casada, com as colunas do pico
        experimental mais próximo e ``Delta_nm``.
    deslocamento : float
        Deslocamento usado (nm).
    """
    e = picos_exp.sort_values("Wavelength").reset_index(drop=True)
    we = e["Wavelength"].to_numpy(float)
    lb = linhas["wavelength_nm"].to_numpy(float)
    if len(we) == 0 or len(lb) == 0:
        return linhas.iloc[0:0].copy(), 0.0
    idx = np.clip(np.searchsorted(we, lb), 1, len(we) - 1)
    viz = np.where(np.abs(we[idx - 1] - lb) <= np.abs(we[idx] - lb), idx - 1, idx)
    d = we[viz] - lb
    if deslocamento == "auto":
        ok = np.abs(d) <= tolerancia_busca
        if ok.any():
            pesos = e["Intensidade"].to_numpy(float)[viz[ok]]
            ordem = np.argsort(d[ok])
            acum = np.cumsum(pesos[ordem])
            deslocamento = float(d[ok][ordem][np.searchsorted(acum, acum[-1] / 2)])
        else:
            deslocamento = 0.0
    d_corr = d - deslocamento
    sel = np.abs(d_corr) <= tolerancia
    casadas = linhas.loc[sel].copy().reset_index(drop=True)
    exp_sel = e.iloc[viz[sel]].reset_index(drop=True).add_suffix("_exp")
    casadas = pd.concat([casadas, exp_sel], axis=1)
    casadas["Delta_nm"] = d_corr[sel]
    # um pico experimental não pode explicar duas linhas: fica a de maior gA
    casadas["gA"] = casadas["gk"] * casadas["Aki"]
    casadas = (casadas.sort_values("gA", ascending=False)
               .drop_duplicates("Wavelength_exp").sort_values("wavelength_nm")
               .reset_index(drop=True))
    return casadas, float(deslocamento)
