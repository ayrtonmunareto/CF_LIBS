"""Resposta espectral do espectrômetro (eficiência relativa por comprimento de onda).

O CCD conta fótons depois de fibra, grade e detector, e cada um tem
transmissão ou eficiência quântica que muda com λ. Sem corrigir isso, as
intensidades relativas de linhas distantes ficam distorcidas e o gráfico de
Boltzmann ganha uma inclinação falsa (Tognoni et al., 2010, §3.3; Aragón e
Aguilera, 2008).

A eficiência é medida com uma lâmpada de irradiância conhecida (deutério
para o UV, tungstênio-halogênio para o visível e o IV próximo), na mesma
geometria e com a mesma fibra:

    ε(λ) = (S_lâmpada(λ) − S_escuro(λ)) / (t_int · L_cert(λ))                (1)

com S em contagens, t_int o tempo de integração e L_cert a irradiância
certificada em unidades de **energia** (ex.: µW cm⁻² nm⁻¹). A intensidade
corrigida I/ε fica então proporcional à potência emitida, que é a grandeza
da equação de Boltzmann usada em :mod:`cflibs.plasma` (y = ln(I λ / g A)).
ε é normalizada pelo máximo; só razões entre linhas importam no CF-LIBS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["RespostaEspectral", "resposta_por_lampada", "ler_tabela_dois_campos"]


@dataclass
class RespostaEspectral:
    """Curva de eficiência relativa ε(λ), normalizada pelo máximo.

    Parameters
    ----------
    lambda_nm, eficiencia : array_like
        Curva tabelada (λ crescente).
    fonte : str
        Lâmpada, certificado, data.
    frac_min : float, default 0.02
        Abaixo desta fração do máximo a correção é considerada não confiável e
        :meth:`avaliar` devolve NaN (as linhas dessa região saem do Boltzmann).
    """

    lambda_nm: np.ndarray
    eficiencia: np.ndarray
    fonte: str = ""
    frac_min: float = 0.02
    observacao: str = field(default="")

    def __post_init__(self):
        lam = np.asarray(self.lambda_nm, float)
        e = np.asarray(self.eficiencia, float)
        o = np.argsort(lam)
        lam, e = lam[o], e[o]
        ok = np.isfinite(lam) & np.isfinite(e)
        lam, e = lam[ok], e[ok]
        if len(lam) < 2:
            raise ValueError("A curva de resposta precisa de pelo menos 2 pontos.")
        m = np.nanmax(e)
        if not m > 0:
            raise ValueError("A curva de resposta não tem valores positivos.")
        self.lambda_nm, self.eficiencia = lam, e / m

    def avaliar(self, lam) -> np.ndarray:
        """ε(λ) interpolada; NaN fora da faixa ou abaixo de ``frac_min``."""
        x = np.asarray(lam, float)
        e = np.interp(x, self.lambda_nm, self.eficiencia, left=np.nan, right=np.nan)
        e = np.where(e >= self.frac_min, e, np.nan)
        return e if e.ndim else float(e)

    def corrigir(self, intensidade, lam):
        """Intensidade corrigida I/ε(λ) (NaN onde ε não é confiável)."""
        return np.asarray(intensidade, float) / self.avaliar(lam)

    @property
    def faixa_nm(self) -> tuple[float, float]:
        return float(self.lambda_nm[0]), float(self.lambda_nm[-1])

    def para_dict(self) -> dict:
        return {"lambda_nm": self.lambda_nm.round(4).tolist(),
                "eficiencia": self.eficiencia.round(6).tolist(),
                "fonte": self.fonte, "frac_min": self.frac_min, "observacao": self.observacao}

    @classmethod
    def de_dict(cls, d: dict) -> "RespostaEspectral":
        return cls(np.asarray(d["lambda_nm"]), np.asarray(d["eficiencia"]), d.get("fonte", ""),
                   d.get("frac_min", 0.02), d.get("observacao", ""))

    def como_tabela(self) -> pd.DataFrame:
        return pd.DataFrame({"lambda_nm": self.lambda_nm, "eficiencia": self.eficiencia})


def ler_tabela_dois_campos(arquivo, nomes=("lambda_nm", "valor")) -> pd.DataFrame:
    """Lê um arquivo de duas colunas numéricas (CSV, TSV ou espaços).

    Serve para o certificado da lâmpada e para o espectro medido exportado.
    Linhas de cabeçalho ou comentários (não numéricas) são ignoradas.
    """
    if isinstance(arquivo, bytes):
        txt = arquivo.decode("utf-8", errors="replace")
    elif hasattr(arquivo, "read"):
        conteudo = arquivo.read()
        txt = conteudo.decode("utf-8", errors="replace") if isinstance(conteudo, bytes) else conteudo
    else:
        txt = Path(arquivo).read_text(encoding="utf-8", errors="replace")
    linhas = []
    for ln in txt.splitlines():
        # com ";" ou tabulação separando, a vírgula é decimal (padrão brasileiro)
        if ";" in ln or "\t" in ln:
            ln = ln.replace(",", ".").replace(";", " ")
        else:
            ln = ln.replace(",", " ")
        partes = ln.replace("\t", " ").split()
        try:
            a, b = float(partes[0]), float(partes[1])
        except (ValueError, IndexError):
            continue
        linhas.append((a, b))
    if len(linhas) < 2:
        raise ValueError("Arquivo sem duas colunas numéricas suficientes.")
    return pd.DataFrame(linhas, columns=list(nomes))


def resposta_por_lampada(medido: pd.DataFrame, certificado: pd.DataFrame,
                         escuro: pd.DataFrame | None = None, tempo_integracao_s: float = 1.0,
                         suavizar_nm: float = 2.0, fonte: str = "", frac_min: float = 0.02
                         ) -> RespostaEspectral:
    """Eficiência relativa a partir de uma lâmpada calibrada (eq. 1).

    Parameters
    ----------
    medido : pandas.DataFrame
        Espectro da lâmpada medido pelo aparelho (``Wavelength``,
        ``Intensidade``) em contagens.
    certificado : pandas.DataFrame
        Irradiância certificada (``lambda_nm``, ``valor``) em unidades de
        energia por nm. É interpolada (log-linear) na grade medida.
    escuro : pandas.DataFrame, optional
        Espectro de escuro com o mesmo tempo de integração.
    tempo_integracao_s : float, default 1
        Só muda a escala (ε é normalizada), mas fica registrado.
    suavizar_nm : float, default 2
        Mediana móvel em nm, para tirar ruído e linhas da lâmpada de D₂
        (Balmer do deutério) sem achatar a forma larga da resposta.
    fonte : str
        Descrição (lâmpada, número do certificado, data).

    Returns
    -------
    RespostaEspectral
    """
    lam = medido["Wavelength"].to_numpy(float)
    s = medido["Intensidade"].to_numpy(float)
    if escuro is not None:
        s = s - np.interp(lam, escuro["Wavelength"].to_numpy(float),
                          escuro["Intensidade"].to_numpy(float))
    lc = certificado["lambda_nm"].to_numpy(float)
    vc = certificado["valor"].to_numpy(float)
    o = np.argsort(lc)
    lc, vc = lc[o], vc[o]
    pos = vc > 0
    L = np.exp(np.interp(lam, lc[pos], np.log(vc[pos]), left=np.nan, right=np.nan))
    e = s / (tempo_integracao_s * L)
    ok = np.isfinite(e)
    lam, e = lam[ok], e[ok]
    if suavizar_nm and suavizar_nm > 0 and len(lam) > 5:
        passo = float(np.median(np.diff(lam)))
        janela = max(3, int(round(suavizar_nm / max(passo, 1e-9))) | 1)
        e = pd.Series(e).rolling(janela, center=True, min_periods=1).median().to_numpy()
    e = np.clip(e, 0, None)
    return RespostaEspectral(lam, e, fonte=fonte, frac_min=frac_min,
                             observacao=f"t_int={tempo_integracao_s} s; mediana {suavizar_nm} nm")
