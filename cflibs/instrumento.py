"""Perfil do aparelho: margem de erro de λ de cada espectrômetro.

Cada espectrômetro tem um erro próprio entre a posição em que mede uma linha
e o valor do NIST: um deslocamento sistemático, que costuma variar devagar
com λ (no ARYELLE do cobre, +0,025 nm a 282 nm e +0,053 nm a 578 nm), e uma
dispersão aleatória em torno dele. Esse erro muda pouco de uma amostra para
outra, mas pode mudar de um dia para outro (temperatura, realinhamento).

O perfil guarda essa margem de erro para que a **primeira passada** de uma
amostra nova já comece corrigida e com uma tolerância justa, em vez dos
±0,2 nm fixos:

* Δλ(λ) = a + b·(λ − λ_c): média das autocalibrações de várias amostras
  (:mod:`cflibs.calibracao`), ponderada pelo número de linhas;
* σ_dentro: incerteza de posição de uma linha dentro de uma amostra
  (média quadrática dos σ_λ);
* σ_entre: variação do deslocamento de uma amostra/dia para outro (desvio
  padrão de Δλ(λ_c) entre as calibrações);
* tolerância de casamento
  ``tol(λ) = max(k·√(σ_dentro² + σ_entre²), λ/(2·RP))``, limitada a
  [``tol_min``, ``tol_max``]. O termo λ/(2RP) é a janela do ALIAS
  (Noël et al., 2025, §3.4); o termo k·σ é o critério de k desvios-padrão
  de um erro de posição gaussiano.

Fluxo sugerido: medir uma amostra de referência bem conhecida (cobre, ou
melhor uma lâmpada Hg-Ar) no início de cada dia ou campanha, rodar a
autocalibração e **adicionar ao perfil**; nas amostras desconhecidas,
carregar o perfil.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

import numpy as np

__all__ = ["PerfilInstrumento"]


@dataclass
class PerfilInstrumento:
    """Margem de erro de comprimento de onda de um espectrômetro."""

    nome: str = "espectrometro"
    meio: str = "ar"
    a_nm: float = 0.0
    b: float = 0.0
    lambda_c_nm: float = 500.0
    sigma_dentro_nm: float = np.nan
    sigma_entre_nm: float = np.nan
    fwhm_instrumental_nm: float = np.nan
    poder_resolucao: float = np.nan
    k_sigma: float = 3.0
    tol_min_nm: float = 0.02
    tol_max_nm: float = 0.2
    calibracoes: list = field(default_factory=list)
    observacao: str = ""
    #: Eficiência relativa do espectrômetro (:class:`resposta.RespostaEspectral`
    #: em forma de dicionário); medida com lâmpada calibrada.
    resposta: dict | None = None

    # ------------------------------------------------------------------
    @property
    def n_calibracoes(self) -> int:
        return len(self.calibracoes)

    @property
    def valido(self) -> bool:
        return self.n_calibracoes > 0 and np.isfinite(self.sigma_dentro_nm)

    def deslocamento(self, lam):
        """Δλ(λ) previsto (nm): λ medido − λ de referência."""
        return self.a_nm + self.b * (np.asarray(lam, float) - self.lambda_c_nm)

    def sigma_total_nm(self) -> float:
        """√(σ_dentro² + σ_entre²); σ_entre desconhecido (1 calibração) conta como σ_dentro."""
        sd = self.sigma_dentro_nm if np.isfinite(self.sigma_dentro_nm) else 0.0
        se = self.sigma_entre_nm if np.isfinite(self.sigma_entre_nm) else sd
        return float(np.hypot(sd, se))

    def tolerancia(self, lam=None) -> float | np.ndarray:
        """Tolerância de casamento (nm) em ``lam`` (padrão: λ_c).

        ``max(k·σ_total, λ/(2·RP))`` limitada a [``tol_min_nm``, ``tol_max_nm``].
        """
        lam = self.lambda_c_nm if lam is None else lam
        lam = np.asarray(lam, float)
        meia = lam / (2 * self.poder_resolucao) if np.isfinite(self.poder_resolucao) and self.poder_resolucao > 0 \
            else np.zeros_like(lam)
        tol = np.maximum(self.k_sigma * self.sigma_total_nm(), meia)
        tol = np.clip(tol, self.tol_min_nm, self.tol_max_nm)
        return tol if tol.ndim else float(tol)

    def como_calibracao(self):
        """:class:`cflibs.calibracao.Calibracao` equivalente, para corrigir os picos."""
        from .calibracao import Calibracao

        return Calibracao(a_nm=self.a_nm, b=self.b, lambda_c_nm=self.lambda_c_nm,
                          sigma_nm=self.sigma_total_nm(), n_linhas=0,
                          fwhm_instrumental_nm=self.fwhm_instrumental_nm,
                          poder_resolucao=self.poder_resolucao, valida=self.valido,
                          observacao=f"perfil do aparelho '{self.nome}'")

    # ------------------------------------------------------------------
    def adicionar(self, cal, amostra: str = "", data: str | None = None) -> "PerfilInstrumento":
        """Acrescenta uma autocalibração válida e recalcula o perfil.

        Parameters
        ----------
        cal : cflibs.calibracao.Calibracao
            Resultado de :func:`cflibs.calibracao.estimar_calibracao`.
        amostra : str
            Nome da amostra de referência.
        data : str, optional
            Data da medida (ISO); padrão hoje.
        """
        if not getattr(cal, "valida", False):
            raise ValueError("A calibração não é válida; não pode entrar no perfil.")
        self.calibracoes.append({
            "amostra": amostra, "data": data or date.today().isoformat(),
            "a_nm": float(cal.a_nm), "b": float(cal.b), "lambda_c_nm": float(cal.lambda_c_nm),
            "sigma_nm": float(cal.sigma_nm), "n_linhas": int(cal.n_linhas),
            "fwhm_instrumental_nm": float(cal.fwhm_instrumental_nm),
            "poder_resolucao": float(cal.poder_resolucao),
        })
        self._recalcular()
        return self

    def remover(self, indice: int) -> "PerfilInstrumento":
        """Retira a calibração de posição ``indice`` e recalcula."""
        self.calibracoes.pop(indice)
        self._recalcular()
        return self

    def _recalcular(self) -> None:
        cs = self.calibracoes
        if not cs:
            self.a_nm, self.b = 0.0, 0.0
            self.sigma_dentro_nm = self.sigma_entre_nm = np.nan
            return
        n = np.array([max(c["n_linhas"], 1) for c in cs], float)
        lc = float(np.average([c["lambda_c_nm"] for c in cs], weights=n))
        # cada calibração avaliada no λ_c comum
        a_i = np.array([c["a_nm"] + c["b"] * (lc - c["lambda_c_nm"]) for c in cs])
        b_i = np.array([c["b"] for c in cs])
        self.lambda_c_nm = lc
        self.a_nm = float(np.average(a_i, weights=n))
        self.b = float(np.average(b_i, weights=n))
        s = np.array([c["sigma_nm"] for c in cs], float)
        s = s[np.isfinite(s)]
        self.sigma_dentro_nm = float(np.sqrt(np.mean(s ** 2))) if len(s) else np.nan
        self.sigma_entre_nm = float(np.std(a_i, ddof=1)) if len(cs) >= 2 else np.nan
        f = np.array([c["fwhm_instrumental_nm"] for c in cs], float)
        f = f[np.isfinite(f) & (f > 0)]
        self.fwhm_instrumental_nm = float(np.median(f)) if len(f) else np.nan
        rp = np.array([c["poder_resolucao"] for c in cs], float)
        rp = rp[np.isfinite(rp) & (rp > 0)]
        self.poder_resolucao = float(np.median(rp)) if len(rp) else np.nan
        self.observacao = ("só 1 calibração: a variação entre dias ainda é desconhecida "
                           "(adicione mais amostras de referência)" if len(cs) < 2 else "ok")

    # ------------------------------------------------------------------
    def para_dict(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}

    @classmethod
    def de_dict(cls, d: dict) -> "PerfilInstrumento":
        nomes = {f.name for f in fields(cls)}
        d = {k: (np.nan if v is None and k != "resposta" else v) for k, v in d.items() if k in nomes}
        p = cls(**d)
        if p.calibracoes:
            p._recalcular()
        return p

    def definir_resposta(self, resposta) -> None:
        """Guarda a curva de eficiência (``RespostaEspectral`` ou None)."""
        self.resposta = None if resposta is None else resposta.para_dict()

    def obter_resposta(self):
        """Curva de eficiência como :class:`resposta.RespostaEspectral` (ou None)."""
        if not self.resposta:
            return None
        from .resposta import RespostaEspectral

        return RespostaEspectral.de_dict(self.resposta)

    def salvar(self, caminho) -> None:
        Path(caminho).write_text(json.dumps(self.para_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def carregar(cls, caminho) -> "PerfilInstrumento":
        return cls.de_dict(json.loads(Path(caminho).read_text(encoding="utf-8")))

    def como_tabela(self):
        import pandas as pd

        itens = [
            ("Aparelho", self.nome, ""), ("Meio", self.meio, ""),
            ("Calibrações no perfil", self.n_calibracoes, ""),
            ("Deslocamento Δλ em λ_c", self.a_nm, "nm"), ("Inclinação", self.b, "nm/nm"),
            ("λ_c", self.lambda_c_nm, "nm"),
            ("σ dentro da amostra", self.sigma_dentro_nm, "nm"),
            ("σ entre amostras/dias", self.sigma_entre_nm, "nm"),
            ("Tolerância em λ_c", self.tolerancia(), "nm"),
            ("FWHM instrumental", self.fwhm_instrumental_nm, "nm"),
            ("Poder de resolução", self.poder_resolucao, ""),
            ("Resposta espectral", (f"{self.resposta['lambda_nm'][0]:.0f}–{self.resposta['lambda_nm'][-1]:.0f} nm"
                                    if self.resposta else "não medida"), ""),
            ("Observação", self.observacao, ""),
        ]
        return pd.DataFrame(itens, columns=["Parametro", "Valor", "Unidade"])
