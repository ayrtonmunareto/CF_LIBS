"""Validação da identificação contra um gabarito e calibração logística.

Gabarito
--------
CSV com uma linha por (amostra, elemento):

    amostra,elemento,concentracao_pct,presente
    CuPuro,Cu,99.9,1
    CuPuro,Zn,,0

``presente`` é 1 (certificado presente acima do limite de detecção) ou 0
(ausente ou abaixo do LD). Se só houver ``concentracao_pct``, presente =
concentração > ``limite_pct``.

Métricas
--------
Precisão, revocação (sensibilidade), especificidade, F1 e falsos positivos
por amostra (a quantidade mais intuitiva para o usuário; relatório de
identificação, protocolo de validação). Intervalos por bootstrap agrupado
por amostra, para não vazar espectros repetidos da mesma pastilha.

Calibração logística
--------------------
Os pesos do k_det e da pontuação foram escolhidos à mão. Com um gabarito,
:func:`calibrar_logistica` ajusta P(presente | x) = 1/(1 + e^{−(β₀ + βᵀx)})
por máxima verossimilhança com penalização L2 (ridge), com x = (k_rate_det,
k_sim_sa, k_shift_g, N_casadas, rho_picos_nm, CL...), como em El Haddad et
al. (2014) para classificação em LIBS e no item M6 do relatório de
identificação. As variáveis são padronizadas; o modelo resultante é um
dicionário que vai em ``Configuracao.modelo_logistico``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "VARIAVEIS_PADRAO", "ler_gabarito", "comparar_com_gabarito", "metricas_identificacao",
    "bootstrap_metricas", "calibrar_logistica", "aplicar_logistica", "salvar_modelo",
    "carregar_modelo",
]

#: Variáveis de entrada da calibração logística (colunas do resumo).
VARIAVEIS_PADRAO = ["k_rate_det", "k_sim_sa", "k_rank", "k_shift_g", "k_int", "N_casadas",
                    "rho_picos_nm", "CL"]


def ler_gabarito(arquivo, limite_pct: float = 0.0) -> pd.DataFrame:
    """Lê o gabarito (``amostra``, ``elemento``, ``concentracao_pct``, ``presente``)."""
    g = arquivo.copy() if isinstance(arquivo, pd.DataFrame) else pd.read_csv(arquivo, comment="#")
    g.columns = [c.strip().lower() for c in g.columns]
    for c in ("amostra", "elemento"):
        if c not in g:
            raise ValueError(f"Gabarito sem a coluna '{c}'.")
    g["amostra"] = g["amostra"].astype(str).str.strip()
    g["elemento"] = g["elemento"].astype(str).str.strip()
    conc = pd.to_numeric(g.get("concentracao_pct", np.nan), errors="coerce")
    g["concentracao_pct"] = conc
    if "presente" in g:
        g["presente"] = pd.to_numeric(g["presente"], errors="coerce")
        g["presente"] = g["presente"].fillna((conc > limite_pct).astype(float))
    else:
        g["presente"] = (conc > limite_pct).astype(float)
    g["presente"] = g["presente"].fillna(0).astype(bool)
    return g[["amostra", "elemento", "concentracao_pct", "presente"]]


def comparar_com_gabarito(resumos: dict, gabarito: pd.DataFrame,
                          coluna_previsao: str = "presente") -> pd.DataFrame:
    """Junta os resumos de várias amostras ao gabarito.

    Parameters
    ----------
    resumos : dict
        ``{amostra: resumo}`` (``resumo`` de :func:`pipeline.analisar`).
    gabarito : pandas.DataFrame
        :func:`ler_gabarito`. Só os pares (amostra, elemento) do gabarito
        entram; elementos testados fora dele são ignorados.
    coluna_previsao : str
        Coluna booleana do resumo com a decisão (``presente`` ou outra).

    Returns
    -------
    pandas.DataFrame
        Uma linha por par, com ``verdade``, ``previsto`` e as colunas do resumo.
    """
    linhas = []
    for amostra, r in resumos.items():
        g = gabarito[gabarito["amostra"] == str(amostra)]
        idx = r.set_index("Elemento") if not r.empty else pd.DataFrame()
        for _, gg in g.iterrows():
            base = {"amostra": str(amostra), "Elemento": gg["elemento"],
                    "verdade": bool(gg["presente"]), "concentracao_pct": gg["concentracao_pct"]}
            if gg["elemento"] in idx.index:
                row = idx.loc[gg["elemento"]]
                base.update(row.to_dict())
                base["previsto"] = bool(row.get(coluna_previsao, False))
                base["avaliado"] = True
            else:
                base["previsto"] = False
                base["avaliado"] = False
            linhas.append(base)
    return pd.DataFrame(linhas)


def metricas_identificacao(tabela: pd.DataFrame, previsto: str = "previsto") -> dict:
    """Precisão, revocação, especificidade, F1, acurácia e FP por amostra."""
    v = tabela["verdade"].to_numpy(bool)
    p = tabela[previsto].to_numpy(bool)
    vp, fp = int((v & p).sum()), int((~v & p).sum())
    fn, vn = int((v & ~p).sum()), int((~v & ~p).sum())
    div = lambda a, b: float(a / b) if b else np.nan  # noqa: E731
    prec, rev = div(vp, vp + fp), div(vp, vp + fn)
    f1 = div(2 * prec * rev, prec + rev) if np.isfinite(prec) and np.isfinite(rev) else np.nan
    n_am = tabela["amostra"].nunique() if "amostra" in tabela else 1
    return {"VP": vp, "FP": fp, "FN": fn, "VN": vn, "precisao": prec, "revocacao": rev,
            "especificidade": div(vn, vn + fp), "F1": f1, "acuracia": div(vp + vn, len(v)),
            "FP_por_amostra": div(fp, n_am), "n_amostras": int(n_am)}


def bootstrap_metricas(tabela: pd.DataFrame, n: int = 1000, semente: int = 0,
                       previsto: str = "previsto") -> pd.DataFrame:
    """IC 95 % das métricas por bootstrap agrupado por amostra."""
    rng = np.random.default_rng(semente)
    grupos = {a: g for a, g in tabela.groupby("amostra")}
    nomes = list(grupos)
    res = []
    for _ in range(n):
        esc = rng.choice(nomes, len(nomes), replace=True)
        t = pd.concat([grupos[a].assign(amostra=f"{a}#{i}") for i, a in enumerate(esc)])
        res.append(metricas_identificacao(t, previsto))
    r = pd.DataFrame(res)
    cols = ["precisao", "revocacao", "especificidade", "F1", "FP_por_amostra"]
    return pd.DataFrame({"metrica": cols,
                         "ic95_inf": [np.nanpercentile(r[c], 2.5) for c in cols],
                         "ic95_sup": [np.nanpercentile(r[c], 97.5) for c in cols]})


def _matriz(tabela: pd.DataFrame, variaveis) -> np.ndarray:
    X = np.column_stack([pd.to_numeric(tabela.get(v, np.nan), errors="coerce").to_numpy(float)
                         for v in variaveis])
    return np.where(np.isfinite(X), X, 0.0)


def calibrar_logistica(tabela: pd.DataFrame, variaveis=None, l2: float = 1.0) -> dict:
    """Ajusta a regressão logística P(presente | x) com penalização L2.

    Parameters
    ----------
    tabela : pandas.DataFrame
        Saída de :func:`comparar_com_gabarito` (precisa de ``verdade`` e das
        variáveis). Pares não avaliados são descartados.
    variaveis : list of str, optional
        Padrão :data:`VARIAVEIS_PADRAO` (as ausentes na tabela são ignoradas).
    l2 : float, default 1
        Força da penalização (λ‖β‖²/2, sem penalizar o intercepto). Evita
        separação perfeita com poucas amostras.

    Returns
    -------
    dict
        ``variaveis``, ``media``, ``desvio``, ``beta0``, ``beta``, ``l2``,
        ``n`` e ``log_verossimilhanca``.
    """
    from scipy.optimize import minimize

    t = tabela[tabela.get("avaliado", True) == True] if "avaliado" in tabela else tabela  # noqa: E712
    variaveis = [v for v in (variaveis or VARIAVEIS_PADRAO) if v in t.columns]
    if not variaveis:
        raise ValueError("Nenhuma das variáveis está na tabela.")
    y = t["verdade"].to_numpy(float)
    if len(np.unique(y)) < 2:
        raise ValueError("O gabarito precisa ter casos presentes e ausentes.")
    X = _matriz(t, variaveis)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd

    def nll(b):
        eta = b[0] + Z @ b[1:]
        return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * l2 * np.sum(b[1:] ** 2))

    def grad(b):
        pr = 1 / (1 + np.exp(-(b[0] + Z @ b[1:])))
        g = np.concatenate([[np.sum(pr - y)], Z.T @ (pr - y)])
        g[1:] += l2 * b[1:]
        return g

    r = minimize(nll, np.zeros(len(variaveis) + 1), jac=grad, method="BFGS")
    return {"variaveis": variaveis, "media": mu.tolist(), "desvio": sd.tolist(),
            "beta0": float(r.x[0]), "beta": r.x[1:].tolist(), "l2": l2, "n": int(len(y)),
            "log_verossimilhanca": -float(r.fun)}


def aplicar_logistica(modelo: dict, linha) -> float | np.ndarray:
    """Probabilidade de presença de um resumo (linha dict/Series ou DataFrame)."""
    df = pd.DataFrame([linha]) if isinstance(linha, (dict, pd.Series)) else linha
    Z = (_matriz(df, modelo["variaveis"]) - np.asarray(modelo["media"])) / np.asarray(modelo["desvio"])
    p = 1 / (1 + np.exp(-(modelo["beta0"] + Z @ np.asarray(modelo["beta"]))))
    return float(p[0]) if isinstance(linha, (dict, pd.Series)) else p


def salvar_modelo(modelo: dict, caminho) -> None:
    """Grava o modelo logístico em JSON."""
    Path(caminho).write_text(json.dumps(modelo, indent=2), encoding="utf-8")


def carregar_modelo(caminho) -> dict:
    """Lê um modelo logístico salvo por :func:`salvar_modelo`."""
    return json.loads(Path(caminho).read_text(encoding="utf-8"))
