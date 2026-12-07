"""Banco cumulativo de picos identificados (``banco_picos_identificados.csv``).

Corresponde à célula ``salvar_picos_confirmados`` / ``salvar_picos_restantes``.
Regras (Dossiê §3.3):

* pico novo sem nada a ±0,2 nm → entra no banco;
* conflito só com o mesmo elemento ou com ``'Desconhecido'`` → atualiza em
  silêncio;
* conflito com outro elemento → decisão do operador: ``'substituir'`` [1],
  ``'manter'`` [2] ou ``'ambos'`` [3]. Sem decisão, o existente é mantido e o
  conflito é devolvido para a interface perguntar.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["carregar_banco", "salvar_confirmados", "adicionar_desconhecidos"]

COLUNAS = ["Wavelength_Exp", "Intensidade_Exp", "Elemento"]
DESCONHECIDO = "Desconhecido"


def _vazio() -> pd.DataFrame:
    return pd.DataFrame({"Wavelength_Exp": pd.Series(dtype=float),
                         "Intensidade_Exp": pd.Series(dtype=float),
                         "Elemento": pd.Series(dtype=str)})


def _tipos(banco: pd.DataFrame) -> pd.DataFrame:
    return banco.astype({"Wavelength_Exp": float, "Intensidade_Exp": float})


def carregar_banco(caminho) -> pd.DataFrame:
    """Lê o banco; devolve um banco vazio se o arquivo não existir."""
    p = Path(caminho)
    return _tipos(pd.read_csv(p)) if p.exists() else _vazio()


def salvar_confirmados(
    banco: pd.DataFrame,
    correlacao: pd.DataFrame,
    elemento: str,
    tolerancia: float = 0.2,
    decisoes: dict | None = None,
    politica_padrao: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grava no banco os picos confirmados de ``elemento``.

    Parameters
    ----------
    banco : pandas.DataFrame
        Banco atual (:func:`carregar_banco`).
    correlacao : pandas.DataFrame
        ``correlacao_picos.csv`` aprovado.
    elemento : str
    tolerancia : float, default 0.2
    decisoes : dict, optional
        ``{Experimental_nm: 'substituir' | 'manter' | 'ambos'}`` para
        conflitos com outros elementos.
    politica_padrao : str, optional
        Decisão aplicada a conflitos sem entrada em ``decisoes``. ``None``
        mantém o existente e registra o conflito como pendente.

    Returns
    -------
    banco : pandas.DataFrame
        Banco atualizado, ordenado por comprimento de onda.
    conflitos : pandas.DataFrame
        Conflitos com outros elementos, com a decisão aplicada
        (``'pendente'`` quando ninguém decidiu).
    """
    banco = _tipos(banco.copy()) if not banco.empty else _vazio()
    decisoes = {round(float(k), 6): v for k, v in (decisoes or {}).items()}
    novos, remover, conflitos = [], set(), []
    for _, r in correlacao.iterrows():
        w, i = float(r["Experimental_nm"]), float(r["Intensidade_Exp"])
        reg = {"Wavelength_Exp": w, "Intensidade_Exp": i, "Elemento": elemento}
        perto = banco[(banco["Wavelength_Exp"] - w).abs() <= tolerancia]
        if perto.empty:
            novos.append(reg)
        elif perto["Elemento"].isin([elemento, DESCONHECIDO]).all():
            remover.update(perto.index)
            novos.append(reg)
        else:
            d = decisoes.get(round(w, 6), politica_padrao)
            conflitos.append({"Wavelength_Exp": w, "Elemento_novo": elemento,
                              "Existentes": "; ".join(f"{a:.3f} {b}" for a, b in
                                                      zip(perto["Wavelength_Exp"], perto["Elemento"])),
                              "Decisao": d or "pendente"})
            if d == "substituir":
                remover.update(perto.index)
                novos.append(reg)
            elif d == "ambos":
                novos.append(reg)
    banco = banco.drop(index=list(remover))
    if novos:
        banco = pd.concat([banco, pd.DataFrame(novos)], ignore_index=True)
    banco = _tipos(banco).sort_values("Wavelength_Exp").reset_index(drop=True)
    return banco, pd.DataFrame(conflitos)


def adicionar_desconhecidos(banco: pd.DataFrame, picos_exp: pd.DataFrame,
                            tolerancia: float = 0.2) -> pd.DataFrame:
    """Acrescenta como ``'Desconhecido'`` os picos de ``picos.csv`` sem registro."""
    banco = _tipos(banco.copy()) if not banco.empty else _vazio()
    ws = banco["Wavelength_Exp"].to_numpy(float)
    novos = [{"Wavelength_Exp": w, "Intensidade_Exp": i, "Elemento": DESCONHECIDO}
             for w, i in zip(picos_exp["Wavelength"], picos_exp["Intensidade"])
             if not (len(ws) and (abs(ws - w) <= tolerancia).any())]
    if novos:
        banco = pd.concat([banco, pd.DataFrame(novos)], ignore_index=True)
    return _tipos(banco).sort_values("Wavelength_Exp").reset_index(drop=True)
