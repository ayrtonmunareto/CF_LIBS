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
]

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


def resolver_ambiguidades(
    pares: pd.DataFrame,
    criterio: str = "mais_proximo",
    escolhas: dict | None = None,
    espectro: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Escolhe um pico experimental por linha simulada.

    Parameters
    ----------
    pares : pandas.DataFrame
        Saída de :func:`correlacionar_picos`.
    criterio : {'mais_proximo', 'mais_intenso'}
        Regra automática para linhas com mais de um candidato.
    escolhas : dict, optional
        Decisões do operador, ``{Simulado_nm: valor}``, com ``valor``:

        * ``None`` – descarta a linha simulada (comando ``n`` do notebook);
        * ``int`` – índice do candidato (ordem de ``Erro_Absoluto``);
        * ``float`` – comprimento de onda digitado; a intensidade é lida em
          ``espectro`` no ponto mais próximo.
    espectro : pandas.DataFrame, optional
        ``Wavelength``/``Intensidade`` (``medias.csv``), necessário para
        escolhas por comprimento de onda.

    Returns
    -------
    final : pandas.DataFrame
        Um par por linha simulada (``correlacao_picos.csv``), com a coluna
        ``Origem`` = ``'unico'``, ``'automatico'`` ou ``'operador'``.
    ambiguos : pandas.DataFrame
        Todos os candidatos das linhas que tinham mais de um, com ``Candidato``
        (índice usado em ``escolhas``).
    """
    escolhas = {round(float(k), 6): v for k, v in (escolhas or {}).items()}
    linhas, amb = [], []
    for sim_nm, g in pares.groupby("Simulado_nm", sort=True):
        g = g.sort_values("Erro_Absoluto").reset_index(drop=True)
        chave = round(float(sim_nm), 6)
        if len(g) > 1:
            amb.append(g.assign(Candidato=range(len(g))))
        if chave in escolhas:
            v = escolhas[chave]
            if v is None:
                continue
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                r = g.iloc[int(v)].to_dict()
            else:
                if espectro is None:
                    raise ValueError("escolha por comprimento de onda requer 'espectro'")
                k = (espectro["Wavelength"] - float(v)).abs().idxmin()
                r = {"Simulado_nm": sim_nm, "Intensidade_Sim": g["Intensidade_Sim"].iloc[0],
                     "Experimental_nm": float(v),
                     "Intensidade_Exp": float(espectro.loc[k, "Intensidade"]),
                     "Erro_Absoluto": abs(sim_nm - float(v))}
            r["Origem"] = "operador"
        elif len(g) == 1:
            r = g.iloc[0].to_dict() | {"Origem": "unico"}
        else:
            k = 0 if criterio == "mais_proximo" else int(g["Intensidade_Exp"].idxmax())
            r = g.iloc[k].to_dict() | {"Origem": "automatico"}
        linhas.append(r)
    final = pd.DataFrame(linhas, columns=COLUNAS + ["Origem"])
    ambiguos = pd.concat(amb, ignore_index=True) if amb else pd.DataFrame(columns=COLUNAS + ["Candidato"])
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
