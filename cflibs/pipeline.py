"""Pipeline ponta a ponta, do .rar ao banco de picos identificados.

Encadeia os módulos na ordem do notebook e grava os mesmos CSVs
(``medias.csv`` → ``espectro_filtrado.csv`` → ``picos.csv`` →
``simulado_<El>.csv`` → ``picos_simulados_<El>.csv`` →
``correlacao_picos_<El>.csv`` → ``banco_picos_identificados.csv``), mais
``configuracoes.csv`` e ``resumo_kdet.csv``.

Nada aqui pede entrada do usuário: ambiguidades e conflitos são resolvidos
por regras automáticas e devolvidos no resultado para revisão na interface.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import database, io, kdet, matching, peaks, preprocess, simulation

__all__ = ["Configuracao", "analisar", "triagem", "CANDIDATOS_PADRAO", "analisar_plasma"]

#: Elementos testados por padrão na triagem automática: majoritários e traços
#: frequentes em solos tropicais, plantas (milho) e ligas metálicas, com linhas
#: fortes entre ~270 e ~800 nm, mais H, N e O do ar.
CANDIDATOS_PADRAO = ["Al", "Ba", "C", "Ca", "Cr", "Cu", "Fe", "H", "K", "Li", "Mg", "Mn",
                     "N", "Na", "Ni", "O", "Pb", "Si", "Sr", "Ti", "Zn"]


@dataclass
class Configuracao:
    """Parâmetros do pipeline (padrões = notebook, salvo indicação).

    Attributes
    ----------
    tolerancia : float
        Casamento de linhas (nm), padrão do projeto 0,2.
    fator_pchip, tamanho_tophat : int
        Pré-processamento (5x, 120).
    savgol_janela, savgol_ordem : int
        Polimento SG. Padrão 7/4, como no Dossiê §3.1 (notebook: 31/3).
    filtrar_fwhm : bool
        Aplica o filtro de largura do Dossiê §3.2.
    fundo_linear : bool
        Intercepto linear local no ajuste Lorentziano (Dossiê §3.2).
    simulador : {'auto', 'simlibs', 'nist', 'offline'}
        ``'simlibs'`` precisa de acesso a physics.nist.gov; ``'nist'`` usa
        :func:`simulation.simular_nist` com o cache local do NIST ASD;
        ``'offline'`` usa a tabela embutida (só Cu); ``'auto'`` tenta simLIBS,
        depois o cache NIST, depois a tabela offline, com aviso.
    Te_eV, Ne_cm3 : float
        Condições da simulação (1 eV, 1e17 cm⁻³).
    criterio_ambiguidade : str
        ``'mais_proximo'`` ou ``'mais_intenso'``.
    escolhas : dict
        ``{elemento: {Simulado_nm: escolha}}`` (ver
        :func:`matching.resolver_ambiguidades`).
    tolerancia_razao : float
        Desvio aceito no ajuste de escala por razão de linhas (0,2).
    limiar_critico : float
        Linhas críticas para S_C (0,7; o Dossiê fala em 0,8).
    """

    tolerancia: float = 0.2
    fator_pchip: int = 5
    tamanho_tophat: int = 120
    savgol_janela: int = 7
    savgol_ordem: int = 4
    filtrar_fwhm: bool = True
    fundo_linear: bool = True
    simulador: str = "auto"
    Te_eV: float = 1.0
    Ne_cm3: float = 1e17
    criterio_ambiguidade: str = "mais_proximo"
    escolhas: dict = field(default_factory=dict)
    tolerancia_razao: float = 0.2
    limiar_critico: float = 0.7
    decisoes_banco: dict = field(default_factory=dict)


def _simular(elemento: str, lmin: float, lmax: float, cfg: Configuracao) -> pd.DataFrame:
    erros = []
    if cfg.simulador in ("auto", "simlibs"):
        try:
            return simulation.simular_simlibs(elemento, lmin, lmax, Te=cfg.Te_eV, Ne=cfg.Ne_cm3)
        except Exception as erro:
            if cfg.simulador == "simlibs":
                raise
            erros.append(f"simLIBS: {type(erro).__name__}")
    if cfg.simulador in ("auto", "nist"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return simulation.simular_nist(elemento, lmin, lmax, cfg.Te_eV, cfg.Ne_cm3)
        except Exception as erro:
            if cfg.simulador == "nist":
                raise
            erros.append(f"NIST: {type(erro).__name__}")
    linhas = simulation.carregar_linhas_exemplo(elemento)  # só Cu; senão ValueError
    if erros:
        warnings.warn(f"{elemento}: {'; '.join(erros)}; usando a tabela offline de teste.")
    return simulation.simular_por_linhas(linhas, lmin, lmax, Te_eV=cfg.Te_eV)


def analisar(
    entrada,
    elementos: list[str],
    saida=None,
    cfg: Configuracao | None = None,
    banco_existente=None,
    ignorar_falhas: bool = False,
    banco_somente_presentes: bool = False,
) -> dict:
    """Executa o pipeline completo.

    Parameters
    ----------
    entrada : str or Path or pandas.DataFrame
        ``.rar``, pasta com ``.esf`` ou um ``medias.csv`` já carregado.
    elementos : list of str
        Elementos a testar, um por vez (como no notebook).
    saida : str or Path, optional
        Pasta onde os CSVs são gravados. ``None`` não grava nada.
    cfg : Configuracao, optional
    banco_existente : str or Path, optional
        Banco cumulativo de análises anteriores.
    ignorar_falhas : bool, default False
        Se ``True``, um elemento sem dados de simulação é registrado em
        ``falhas`` em vez de interromper a análise.
    banco_somente_presentes : bool, default False
        Grava no banco só os elementos com k_det do ALIAS > 0,5.

    Returns
    -------
    dict
        ``medias``, ``configuracoes``, ``filtrado``, ``picos``, ``banco``,
        ``resumo`` (por elemento: ``presente`` e ``k_det_alias`` são o
        critério oficial; ``k_det`` e ``status_projeto``, diagnóstico) e ``por_elemento`` (simulado, picos
        simulados, correlação, ambíguos, escala, conflitos).
    """
    cfg = cfg or Configuracao()
    out_dir = Path(saida) if saida is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def gravar(df: pd.DataFrame, nome: str):
        if out_dir is not None and df is not None:
            df.to_csv(out_dir / nome, index=False)

    if isinstance(entrada, pd.DataFrame):
        medias, configuracoes = entrada, pd.DataFrame()
    else:
        _, medias, configuracoes = io.processar_espectros(entrada)
    gravar(medias, "medias.csv")
    gravar(configuracoes, "configuracoes.csv")
    if not configuracoes.empty:
        gravar(io.resumo_configuracoes(configuracoes), "configuracoes_resumo.csv")

    filtrado = preprocess.pre_processar(
        medias, cfg.fator_pchip, cfg.tamanho_tophat,
        savgol_janela=cfg.savgol_janela, savgol_ordem=cfg.savgol_ordem)
    gravar(filtrado, "espectro_filtrado.csv")

    ruido = peaks._ruido_mad(medias["Intensidade"])
    p = peaks.detectar_picos(filtrado["Wavelength"], filtrado["Intensidade_Savgol"],
                             filtrado["Intensidade_Original"], ruido=ruido)
    if cfg.filtrar_fwhm:
        p = peaks.filtrar_por_fwhm(p)
    p = peaks.ajustar_lorentzianas(medias["Wavelength"], medias["Intensidade"], p,
                                   fundo_linear=cfg.fundo_linear)
    gravar(p, "picos.csv")

    lmin, lmax = float(medias["Wavelength"].min()), float(medias["Wavelength"].max())
    banco = database.carregar_banco(banco_existente) if banco_existente else database._vazio()
    resumo, por_elemento, falhas = [], {}, []
    for el in elementos:
        try:
            res, det = _avaliar_elemento(el, p, medias, lmin, lmax, cfg)
        except Exception as erro:
            if not ignorar_falhas:
                raise
            falhas.append({"Elemento": el, "erro": f"{type(erro).__name__}: {erro}"[:300]})
            continue
        resumo.append(res)
        por_elemento[el] = det
        gravar(det["simulado"], f"simulado_{el}.csv")
        gravar(det["picos_simulados"], f"picos_simulados_{el}.csv")
        gravar(det["correlacao"], f"correlacao_picos_{el}.csv")
        gravar(det["ambiguos"], f"ambiguos_{el}.csv")
    resumo = pd.DataFrame(resumo)
    if not resumo.empty:
        resumo = resumo.sort_values("k_det_alias", ascending=False).reset_index(drop=True)
        # o banco recebe primeiro os elementos com maior k_det: em conflito sem
        # decisão do operador, o pico fica com o mais provável
        for el in resumo["Elemento"]:
            if banco_somente_presentes and not por_elemento[el]["kdet_alias"]["presente"]:
                por_elemento[el]["conflitos"] = pd.DataFrame()
                continue
            banco, conf = database.salvar_confirmados(
                banco, por_elemento[el]["correlacao"], el, cfg.tolerancia,
                cfg.decisoes_banco.get(el))
            por_elemento[el]["conflitos"] = conf
    banco = database.adicionar_desconhecidos(banco, p, cfg.tolerancia)
    gravar(banco, "banco_picos_identificados.csv")
    gravar(resumo, "resumo_kdet.csv")
    falhas = pd.DataFrame(falhas, columns=["Elemento", "erro"])
    if not falhas.empty:
        gravar(falhas, "elementos_nao_testados.csv")
    return {"medias": medias, "configuracoes": configuracoes, "filtrado": filtrado,
            "picos": p, "banco": banco, "resumo": resumo, "por_elemento": por_elemento,
            "falhas": falhas}


def _avaliar_elemento(el, p, medias, lmin, lmax, cfg):
    sim = _simular(el, lmin, lmax, cfg)
    psim = simulation.picos_simulados(sim)
    pares = matching.correlacionar_picos(psim, p, cfg.tolerancia)
    corr, amb = matching.resolver_ambiguidades(
        pares, cfg.criterio_ambiguidade, cfg.escolhas.get(el), espectro=medias)
    escala = matching.ajustar_escala_por_razao(corr, cfg.tolerancia_razao)
    corr["Intensidade_Sim_Ajustada"] = corr["Intensidade_Sim"] * escala["fator"]
    corr["Suspeita_Autoabsorcao"] = corr["Experimental_nm"].isin(escala["suspeitas_autoabsorcao"])
    kp = kdet.kdet_projeto(corr, psim, p, cfg.tolerancia, limiar_critico=cfg.limiar_critico)
    ka = kdet.kdet_alias(corr, psim, (lmin, lmax), cfg.tolerancia)
    kp = {("status_projeto" if k == "status" else k): v for k, v in kp.items()}
    res = {"Elemento": el,
           # critério oficial: ALIAS (k_det > 0,5); o resto é diagnóstico
           "presente": ka["presente"], "k_det_alias": ka["k_det_alias"],
           **{k: v for k, v in ka.items() if k not in ("presente", "k_det_alias")},
           **kp, "escala": escala["fator"], "par_escala": escala["par"],
           "suspeitas_autoabsorcao": escala["suspeitas_autoabsorcao"]}
    det = {"simulado": sim, "picos_simulados": psim, "correlacao": corr, "ambiguos": amb,
           "escala": escala, "conflitos": pd.DataFrame(), "kdet": kp, "kdet_alias": ka}
    return res, det


def triagem(
    entrada,
    candidatos: list[str] | None = None,
    saida=None,
    cfg: Configuracao | None = None,
    banco_existente=None,
) -> dict:
    """Testa automaticamente uma lista de elementos candidatos.

    Roda :func:`analisar` para todos os ``candidatos`` (padrão
    :data:`CANDIDATOS_PADRAO`), ordena pelo k_det do ALIAS e grava no banco
    só os elementos presentes (k_det > 0,5), do mais provável para o menos.
    Elementos sem dados de simulação (sem rede e sem cache) não interrompem a
    triagem: aparecem em ``falhas`` / ``elementos_nao_testados.csv``.

    Returns
    -------
    dict
        O mesmo de :func:`analisar`, com ``presentes`` (lista ordenada).
    """
    r = analisar(entrada, candidatos or CANDIDATOS_PADRAO, saida=saida, cfg=cfg,
                 banco_existente=banco_existente, ignorar_falhas=True,
                 banco_somente_presentes=True)
    r["presentes"] = (r["resumo"].loc[r["resumo"]["presente"], "Elemento"].tolist()
                      if not r["resumo"].empty else [])
    return r


def analisar_plasma(
    picos: pd.DataFrame,
    elementos: list[str],
    ne_cm3: float | None = None,
    stark: dict | None = None,
    fwhm_instrumental_nm: float = 0.0,
    excluir_ressonantes: bool = True,
    excluir_nm: list[float] | None = None,
    tolerancia: float = 0.05,
    janela: tuple[float, float] = (200.0, 900.0),
    saida=None,
) -> dict:
    """Fase B: temperatura, densidade eletrônica, McWhirter e composição CF-LIBS.

    Parameters
    ----------
    picos : pandas.DataFrame
        ``picos.csv`` com o ajuste Lorentziano (``Area_Lorentziana``, ``FWHM_Fit``).
    elementos : list of str
        Elementos confirmados (ex.: os com ``presente`` no resumo do ALIAS).
    ne_cm3 : float, optional
        Densidade eletrônica conhecida. Se ``None``, é calculada por Stark.
    stark : dict, optional
        ``{λ_banco_nm: w_nm}`` com o parâmetro de impacto eletrônico (HWHM a
        10¹⁶ cm⁻³) de linhas isoladas, **com referência da literatura**. A
        média das n_e obtidas é usada.
    fwhm_instrumental_nm : float, default 0
        Largura instrumental, descontada do FWHM Lorentziano.
    excluir_ressonantes : bool, default True
        Retira do gráfico de Boltzmann as linhas que terminam no nível
        fundamental (E_i = 0), as mais sujeitas a autoabsorção. Paliativo até
        a correção SAC (Fase C).
    excluir_nm : list of float, optional
        Outras linhas do banco a excluir (ex.: as marcadas como suspeitas).
    tolerancia : float, default 0.05
        Casamento banco × picos depois de descontar o deslocamento (nm).
    janela : (float, float)
        Faixa espectral para baixar linhas.
    saida : str or Path, optional
        Pasta para ``linhas_boltzmann.csv`` e ``plasma.csv``.

    Returns
    -------
    dict
        ``boltzmann`` (:class:`plasma.ResultadoBoltzmann`), ``ne_cm3``,
        ``mcwhirter``, ``composicao``, ``linhas`` e ``deslocamento_nm``.
    """
    from . import atomic, plasma

    casadas, deslocs = [], {}
    for el in elementos:
        lin = atomic.carregar_linhas(el, *janela)
        c, d = matching.casar_linhas_banco(lin, picos, tolerancia)
        deslocs[el] = d
        casadas.append(c)
    linhas = pd.concat(casadas, ignore_index=True)
    linhas["Area_Lorentziana"] = linhas["Area_Lorentziana_exp"]
    usar = linhas["Area_Lorentziana"] > 0
    if excluir_ressonantes and "Ei_eV" in linhas:
        usar &= linhas["Ei_eV"].fillna(1) > 1e-3
    if excluir_nm:
        usar &= ~linhas["wavelength_nm"].round(3).isin([round(w, 3) for w in excluir_nm])
    linhas["Usada_Boltzmann"] = usar
    bolt = plasma.ajuste_boltzmann(linhas[usar])

    if ne_cm3 is None:
        if not stark:
            raise ValueError("Informe ne_cm3 ou o dicionário 'stark' {λ: w} com referência.")
        vals = []
        for lam, w in stark.items():
            m = (linhas["wavelength_nm"] - lam).abs() < 1e-3
            if m.any():
                vals.append(plasma.densidade_stark(float(linhas.loc[m, "FWHM_Fit_exp"].iloc[0]),
                                                   w, fwhm_instrumental_nm))
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            raise ValueError("Nenhuma linha de 'stark' foi encontrada com largura válida.")
        ne_cm3 = float(np.mean(vals))

    usadas = linhas[usar]
    dE = float((usadas["Ek_eV"] - usadas.get("Ei_eV", 0)).max())
    mcw = plasma.criterio_mcwhirter(ne_cm3, bolt.T_eV, dE)
    niveis = {(el, i): atomic.carregar_niveis(el, i) for el in elementos for i in (1, 2)}
    comp = plasma.composicao_cflibs(bolt, ne_cm3, niveis)
    if saida is not None:
        out = Path(saida)
        out.mkdir(parents=True, exist_ok=True)
        linhas.to_csv(out / "linhas_boltzmann.csv", index=False)
        pd.DataFrame([{"T_eV": bolt.T_eV, "T_K": bolt.T_K, "sigma_T_eV": bolt.sigma_T_eV,
                       "R2": bolt.r2, "ne_cm3": ne_cm3, **{f"mcwhirter_{k}": v for k, v in mcw.items()},
                       **{f"deslocamento_{k}_nm": v for k, v in deslocs.items()}}]
                     ).to_csv(out / "plasma.csv", index=False)
        comp.to_csv(out / "composicao.csv", index=False)
    return {"boltzmann": bolt, "ne_cm3": ne_cm3, "mcwhirter": mcw, "composicao": comp,
            "linhas": linhas, "deslocamento_nm": deslocs}
