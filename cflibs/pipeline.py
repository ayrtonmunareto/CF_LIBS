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

import json
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

from . import database, io, kdet, matching, peaks, preprocess, simulation
from .matching import PESOS_AMBIGUIDADE

__all__ = ["Configuracao", "analisar", "triagem", "CANDIDATOS_PADRAO", "analisar_plasma",
           "detectar", "pre_processar", "tabela_duvidas", "resumo_amostra", "CRITERIOS"]

#: Elementos testados por padrão na triagem automática: majoritários e traços
#: frequentes em solos tropicais, plantas (milho) e ligas metálicas, com linhas
#: fortes entre ~270 e ~800 nm, mais H, N e O do ar.
CANDIDATOS_PADRAO = ["Al", "Ba", "C", "Ca", "Cr", "Cu", "Fe", "H", "K", "Li", "Mg", "Mn",
                     "N", "Na", "Ni", "O", "Pb", "Si", "Sr", "Ti", "Zn"]


def _det_padrao():
    return {"janela_derivada": 13, "ordem": 3, "altura_rel": 0.005, "proeminencia_rel": 0.01,
            "largura_min": 7, "distancia": 5, "refino": 5}


def _fwhm_padrao():
    return {"fracao_fortes": 0.2, "fator_min": 0.3, "fator_max": 3.0, "intensidade_soberana": 0.05}


def _lorentz_padrao():
    return {"tolerancia_grupo": 0.5, "margem": 1.0, "desloc_max": 0.1, "amp_min": 0.5,
            "amp_max": 1.2, "hwhm_min": 0.005, "hwhm_max_abs": 0.08, "hwhm_max_rel": 1.5,
            "hwhm_padrao": 0.03}


def _wavelet_padrao():
    return {"wavelet": "sym8", "nivel_sigma": 2, "fator_limiar": 0.3, "modo": "hard"}


CRITERIOS = ("completo", "alias", "projeto")


@dataclass
class Configuracao:
    """Parâmetros do pipeline (padrões = notebook, salvo indicação).

    Attributes
    ----------
    tolerancia : float
        Casamento de linhas na 1ª passada (nm), padrão do projeto 0,2.
    fator_pchip, tamanho_tophat : int
        Pré-processamento (5x, 120 pontos do white top-hat).
    wavelet : dict
        Argumentos de :func:`preprocess.reduzir_ruido_wavelet` (sym8, hard,
        fator 0,3, nível σ 2).
    savgol_janela, savgol_ordem : int
        Polimento SG. Padrão 7/4, como no Dossiê §3.1 (notebook: 31/3).
    deteccao : dict
        Argumentos de :func:`peaks.detectar_picos` (janela e ordem da
        segunda derivada, cortes de altura e proeminência relativas, largura
        mínima, distância, refino).
    filtrar_fwhm : bool
        Aplica o filtro de largura do Dossiê §3.2.
    filtro_fwhm : dict
        Argumentos de :func:`peaks.filtrar_por_fwhm`.
    fundo_linear : bool
        Intercepto linear local no ajuste Lorentziano (Dossiê §3.2).
    lorentz : dict
        Limites do ajuste Lorentziano (:func:`peaks.ajustar_lorentzianas`;
        ``amp_min``/``amp_max`` formam ``amp_lim``).
    simulador : {'auto', 'simlibs', 'nist', 'offline'}
        ``'auto'`` tenta simLIBS, depois o cache NIST, depois a tabela offline.
    Te_eV, Ne_cm3 : float
        Condições da simulação na 1ª passada (1 eV, 1e17 cm⁻³).
    meio_espectro : {'ar', 'vacuo', 'misto'}
        Meio em que o espectro foi calibrado (:data:`atomic.MEIOS`). As
        referências são levadas a esse meio: NIST/offline já vêm em ar entre
        200 e 2000 nm; o simLIBS vem todo em vácuo e é convertido.
    resolucao_simulacao : int
        λ/Δλ passado ao simLIBS (10 000 ≈ ARYELLE; o notebook usava 100 000).
    carga_max_simulacao : int
        Carga máxima das espécies no simLIBS (1 = I e II, como o ALIAS).
    autocalibrar : bool
        Faz a 2ª passada com a calibração estimada da própria amostra
        (:mod:`cflibs.calibracao`).
    usar_T_calibrada : bool
        Na 2ª passada, simula na temperatura de Boltzmann da amostra, desde
        que haja ≥ 5 linhas e σ_T/T ≤ ``incerteza_T_max`` (20 %).
    calibracao_grau : {0, 1}
        Deslocamento constante (0) ou linear em λ (1).
    criterio_presenca : {'completo', 'alias', 'projeto'}
        Qual k_det decide ``presente`` (os três são sempre calculados).
    limiar_presenca : float
        0,5 (C_th do ALIAS) para ``completo`` e ``alias``.
    peso_compartilhado : float
        Peso de um pico disputado por dois elementos no k_completo.
    criterio_ambiguidade : str
        ``'mais_proximo'``, ``'mais_intenso'`` ou ``'pontuacao'``
        (:func:`matching.pontuar_candidatos`). Em todos, um pico explica no
        máximo uma linha do elemento (atribuição global).
    escolhas : dict
        ``{elemento: {Simulado_nm: escolha}}`` (ver
        :func:`matching.resolver_ambiguidades`). Editado pela interface.
    revisao : dict
        ``{elemento: {Simulado_nm: 'confirmado' | 'rejeitado'}}``: decisões do
        operador na tabela de dúvidas. Rejeitar descarta a linha.
    elementos_forcados : dict
        ``{elemento: True | False}``: o operador confirma ou descarta o
        elemento, sobrepondo o critério automático.
    tolerancia_razao : float
        Desvio aceito no ajuste de escala por razão de linhas (0,2).
    limiar_critico : float
        Linhas críticas para S_C (0,7).
    decisoes_banco : dict
        ``{elemento: {Experimental_nm: 'substituir' | 'manter' | 'ambos'}}``.
    perfil_instrumento : dict, optional
        :class:`cflibs.instrumento.PerfilInstrumento` em dicionário. Com ele, a
        1ª passada já usa o deslocamento e a tolerância do aparelho.
    intensidade_liquida : bool
        Compara emissividades com a altura do pico **acima do fundo**
        (``Intensidade_Liquida``: amplitude da Lorentziana, ou sinal sem fundo)
        em vez da intensidade bruta com o contínuo. ``False`` reproduz a v0.3.
    pesos_ambiguidade : dict
        Pesos do critério ``'pontuacao'`` (ver
        :data:`cflibs.matching.PESOS_AMBIGUIDADE`).
    filtro_outliers_alias : bool
        Filtro de linhas fortes demais no k_sim (ALIAS, suplementar §D).
    janela_densidade_nm : float or None
        Meia janela da densidade local de picos usada na chance de acaso do
        k_completo; ``None`` volta à densidade global.
    prior_abundancia : str or dict
        Prior P_ab do nível de confiança CL do ALIAS: ``'crosta'``,
        ``'nenhum'`` ou ``{El: P}`` por matriz.
    modelo_logistico : dict or None
        Modelo de :func:`cflibs.validacao.calibrar_logistica`; se dado, o
        resumo ganha ``prob_logistica`` (probabilidade calibrada de presença).
    """

    tolerancia: float = 0.2
    fator_pchip: int = 5
    tamanho_tophat: int = 120
    wavelet: dict = field(default_factory=_wavelet_padrao)
    savgol_janela: int = 7
    savgol_ordem: int = 4
    deteccao: dict = field(default_factory=_det_padrao)
    filtrar_fwhm: bool = True
    filtro_fwhm: dict = field(default_factory=_fwhm_padrao)
    fundo_linear: bool = True
    lorentz: dict = field(default_factory=_lorentz_padrao)
    simulador: str = "auto"
    Te_eV: float = 1.0
    Ne_cm3: float = 1e17
    meio_espectro: str = "ar"
    resolucao_simulacao: int = 10000
    carga_max_simulacao: int = 1
    autocalibrar: bool = True
    usar_T_calibrada: bool = True
    incerteza_T_max: float = 0.2
    calibracao_grau: int = 1
    criterio_presenca: str = "completo"
    limiar_presenca: float = 0.5
    peso_compartilhado: float = 0.5
    criterio_ambiguidade: str = "mais_proximo"
    escolhas: dict = field(default_factory=dict)
    revisao: dict = field(default_factory=dict)
    elementos_forcados: dict = field(default_factory=dict)
    tolerancia_razao: float = 0.2
    limiar_critico: float = 0.7
    decisoes_banco: dict = field(default_factory=dict)
    perfil_instrumento: dict | None = None
    intensidade_liquida: bool = True
    pesos_ambiguidade: dict = field(default_factory=lambda: dict(PESOS_AMBIGUIDADE))
    filtro_outliers_alias: bool = True
    janela_densidade_nm: float | None = 5.0
    prior_abundancia: str | dict = "crosta"
    modelo_logistico: dict | None = None

    # ---- persistência -------------------------------------------------
    def para_dict(self) -> dict:
        """Dicionário serializável em JSON (chaves numéricas viram texto)."""
        d = asdict(self)
        for chave in ("escolhas", "revisao", "decisoes_banco"):
            d[chave] = {el: {str(k): v for k, v in m.items()} for el, m in d[chave].items()}
        return d

    @classmethod
    def de_dict(cls, d: dict) -> "Configuracao":
        """Inverso de :meth:`para_dict`; chaves desconhecidas são ignoradas."""
        nomes = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in nomes}
        for chave in ("escolhas", "revisao", "decisoes_banco"):
            if chave in d:
                d[chave] = {el: {float(k): v for k, v in m.items()} for el, m in d[chave].items()}
        base = cls()
        for chave in ("deteccao", "filtro_fwhm", "lorentz", "wavelet"):
            if chave in d:
                d[chave] = {**getattr(base, chave), **d[chave]}
        return cls(**d)

    def salvar(self, caminho) -> None:
        """Grava a configuração em JSON."""
        Path(caminho).write_text(json.dumps(self.para_dict(), indent=2, ensure_ascii=False),
                                 encoding="utf-8")

    @classmethod
    def carregar(cls, caminho) -> "Configuracao":
        """Lê uma configuração gravada por :meth:`salvar`."""
        return cls.de_dict(json.loads(Path(caminho).read_text(encoding="utf-8")))


_CACHE_SIM: dict = {}


def _simular(elemento: str, lmin: float, lmax: float, cfg: Configuracao,
             Te_eV: float | None = None) -> pd.DataFrame:
    """Espectro teórico de ``elemento`` no meio do espectro (com cache em memória)."""
    from . import atomic

    Te = float(Te_eV if Te_eV is not None else cfg.Te_eV)
    chave = (elemento, round(Te, 3), float(cfg.Ne_cm3), round(lmin, 3), round(lmax, 3),
             cfg.simulador, cfg.meio_espectro, int(cfg.resolucao_simulacao), int(cfg.carga_max_simulacao))
    if chave in _CACHE_SIM:
        return _CACHE_SIM[chave].copy()
    sim = _simular_bruto(elemento, lmin, lmax, cfg, Te)
    meio_sim = sim.attrs.get("meio", "nist")
    sim = sim.copy()
    lam = sim["wavelength"].to_numpy(float)
    if meio_sim == "vacuo":          # simLIBS: tudo em vácuo
        sim["wavelength"] = atomic.vacuo_para_meio(lam, cfg.meio_espectro)
    else:                            # NIST ASD / tabela offline: ar entre 200 e 2000 nm
        sim["wavelength"] = atomic.referencia_para_meio(lam, cfg.meio_espectro)
    sim.attrs["meio_origem"] = meio_sim
    sim.attrs["meio"] = cfg.meio_espectro
    _CACHE_SIM[chave] = sim
    return sim.copy()


def _simular_bruto(elemento, lmin, lmax, cfg, Te):
    erros = []
    if cfg.simulador in ("auto", "simlibs"):
        try:
            return simulation.simular_simlibs(elemento, lmin, lmax, Te=Te, Ne=cfg.Ne_cm3,
                                              resolution=int(cfg.resolucao_simulacao),
                                              max_ion_charge=int(cfg.carga_max_simulacao))
        except Exception as erro:
            if cfg.simulador == "simlibs":
                raise
            erros.append(f"simLIBS: {type(erro).__name__}")
    if cfg.simulador in ("auto", "nist"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return simulation.simular_nist(elemento, lmin, lmax, Te, cfg.Ne_cm3)
        except Exception as erro:
            if cfg.simulador == "nist":
                raise
            erros.append(f"NIST: {type(erro).__name__}")
    linhas = simulation.carregar_linhas_exemplo(elemento)  # só Cu; senão ValueError
    if erros:
        warnings.warn(f"{elemento}: {'; '.join(erros)}; usando a tabela offline de teste.")
    return simulation.simular_por_linhas(linhas, lmin, lmax, Te_eV=Te)


def pre_processar(medias: pd.DataFrame, cfg: Configuracao) -> pd.DataFrame:
    """Pré-processamento com os parâmetros de ``cfg``."""
    return preprocess.pre_processar(
        medias, cfg.fator_pchip, cfg.tamanho_tophat, wavelet_kw=cfg.wavelet,
        savgol_janela=cfg.savgol_janela, savgol_ordem=cfg.savgol_ordem)


def detectar(medias: pd.DataFrame, filtrado: pd.DataFrame, cfg: Configuracao) -> dict:
    """Detecção, filtro de largura e ajuste Lorentziano com os parâmetros de ``cfg``.

    Returns
    -------
    dict
        ``picos`` (finais), ``n_detectados`` (antes do filtro) e ``ruido``.
    """
    ruido = peaks._ruido_mad(medias["Intensidade"])
    p = peaks.detectar_picos(filtrado["Wavelength"], filtrado["Intensidade_Savgol"],
                             filtrado["Intensidade_Original"], ruido=ruido, **cfg.deteccao)
    n_det = len(p)
    if cfg.filtrar_fwhm:
        p = peaks.filtrar_por_fwhm(p, **cfg.filtro_fwhm)
    lz = dict(cfg.lorentz)
    lz["amp_lim"] = (lz.pop("amp_min", 0.5), lz.pop("amp_max", 1.2))
    p = peaks.ajustar_lorentzianas(medias["Wavelength"], medias["Intensidade"], p,
                                   fundo_linear=cfg.fundo_linear, **lz)
    p["Intensidade_Liquida"] = _intensidade_liquida(p, filtrado)
    return {"picos": p, "n_detectados": n_det, "ruido": ruido}


def _intensidade_liquida(p: pd.DataFrame, filtrado: pd.DataFrame) -> np.ndarray:
    """Altura do pico acima do fundo contínuo.

    ``Intensidade`` é lida no espectro PCHIP sem filtro e inclui o contínuo
    (no cobre, em mediana 28 % do valor). Para comparar com emissividades
    (k_sim, escala, pontuação) usamos a amplitude da Lorentziana acima do
    fundo linear local (``Intensidade_Fit``) e, quando o ajuste não converge,
    o sinal sem fundo (top-hat + wavelet + SG) no índice do pico. A altura
    continua preservada: nada é achatado, só o fundo é descontado.
    """
    liq = np.full(len(p), np.nan)
    if "Intensidade_Fit" in p and "Ajuste_OK" in p:
        ok = p["Ajuste_OK"].fillna(False).to_numpy(bool) & (p["Intensidade_Fit"].to_numpy(float) > 0)
        liq[ok] = p["Intensidade_Fit"].to_numpy(float)[ok]
    if "Indice" in p and "Intensidade_Savgol" in filtrado:
        sg = filtrado["Intensidade_Savgol"].to_numpy(float)
        idx = np.clip(p["Indice"].to_numpy(int), 0, len(sg) - 1)
        falta = ~np.isfinite(liq)
        liq[falta] = sg[idx[falta]]
    falta = ~np.isfinite(liq) | (liq <= 0)
    liq[falta] = p["Intensidade"].to_numpy(float)[falta]
    return liq


def _escolhas_efetivas(el: str, cfg: Configuracao, cal=None) -> dict:
    """Escolhas do operador + linhas rejeitadas na revisão (viram ``None``).

    Comprimentos de onda digitados ficam na escala bruta do espectrômetro
    (estável entre análises) e são corrigidos aqui pela calibração, se houver.
    """
    e = {}
    for lam, v in cfg.escolhas.get(el, {}).items():
        if isinstance(v, float) and cal is not None and cal.valida:
            v = float(v - cal.deslocamento(v))
        e[lam] = v
    for lam, dec in cfg.revisao.get(el, {}).items():
        if dec == "rejeitado":
            e[float(lam)] = None
    return e


def _avaliar_elemento(el, p, medias, lmin, lmax, cfg, tol=None, Te_eV=None, cal=None):
    tol = cfg.tolerancia if tol is None else tol
    if cal is not None and cal.valida:
        medias = medias.assign(Wavelength=medias["Wavelength"] - cal.deslocamento(medias["Wavelength"]))
    sim = _simular(el, lmin, lmax, cfg, Te_eV)
    psim = simulation.picos_simulados(sim)
    p_bruto = p
    if cfg.intensidade_liquida and "Intensidade_Liquida" in p:
        p = p.assign(Intensidade=p["Intensidade_Liquida"])
        # escolhas do operador por λ também leem a intensidade sem o contínuo
        tam = max(3, int(round(cfg.tamanho_tophat / max(cfg.fator_pchip, 1))))
        medias = medias.assign(Intensidade=preprocess.remover_fundo_tophat(
            medias["Intensidade"].to_numpy(float), tam))
    pares = matching.correlacionar_picos(psim, p, tol)
    valida = cal is not None and cal.valida
    corr, amb = matching.resolver_ambiguidades(
        pares, cfg.criterio_ambiguidade, _escolhas_efetivas(el, cfg, cal), espectro=medias,
        picos_exp=p, sigma_nm=cal.sigma_nm if valida else None, pesos=cfg.pesos_ambiguidade,
        fwhm_ref=cal.fwhm_instrumental_nm if valida else None)
    bruta = dict(zip(p_bruto["Wavelength"].round(6), p_bruto["Intensidade"]))
    for df in (corr, amb):
        if not df.empty:
            df["Intensidade_Exp_Bruta"] = [bruta.get(round(float(w), 6), np.nan) for w in df["Experimental_nm"]]
    escala = matching.ajustar_escala_por_razao(corr, cfg.tolerancia_razao)
    corr["Intensidade_Sim_Ajustada"] = corr["Intensidade_Sim"] * escala["fator"]
    corr["Suspeita_Autoabsorcao"] = corr["Experimental_nm"].isin(escala["suspeitas_autoabsorcao"])
    corr["Delta_nm"] = corr["Experimental_nm"] - corr["Simulado_nm"]
    kp = kdet.kdet_projeto(corr, psim, p, tol, limiar_critico=cfg.limiar_critico)
    ka = kdet.kdet_alias(corr, psim, (lmin, lmax), tol, filtro_outliers=cfg.filtro_outliers_alias)
    kp = {("status_projeto" if k == "status" else k): v for k, v in kp.items()}
    res = {"Elemento": el,
           "presente_alias": ka["presente"], "k_det_alias": ka["k_det_alias"],
           **{k: v for k, v in ka.items() if k not in ("presente", "k_det_alias")},
           **kp, "escala": escala["fator"], "par_escala": escala["par"],
           "suspeitas_autoabsorcao": escala["suspeitas_autoabsorcao"]}
    det = {"simulado": sim, "picos_simulados": psim, "correlacao": corr, "ambiguos": amb,
           "escala": escala, "conflitos": pd.DataFrame(), "kdet": kp, "kdet_alias": ka}
    return res, det


def _avaliar_todos(elementos, p, medias, lmin, lmax, cfg, tol, Te_eV, ruido, sigma,
                   ignorar_falhas, cal=None):
    resumo, por_elemento, falhas = [], {}, []
    for el in elementos:
        try:
            res, det = _avaliar_elemento(el, p, medias, lmin, lmax, cfg, tol, Te_eV, cal)
        except Exception as erro:
            if not ignorar_falhas:
                raise
            falhas.append({"Elemento": el, "erro": f"{type(erro).__name__}: {erro}"[:300]})
            continue
        resumo.append(res)
        por_elemento[el] = det
    # picos disputados entre elementos prováveis (k_alias ≥ 0,3)
    provaveis = [r["Elemento"] for r in resumo if r["k_det_alias"] >= 0.3]
    dono: dict = {}
    for el in provaveis:
        for w in por_elemento[el]["correlacao"]["Experimental_nm"].round(6):
            dono.setdefault(float(w), set()).add(el)
    for r in resumo:
        el = r["Elemento"]
        corr = por_elemento[el]["correlacao"]
        outros = [sorted(dono.get(round(float(w), 6), set()) - {el}) for w in corr["Experimental_nm"]]
        corr["Compartilhado_com"] = [", ".join(o) for o in outros]
        comp = corr.loc[corr["Compartilhado_com"] != "", "Experimental_nm"].to_numpy()
        kc = kdet.kdet_completo(
            corr, por_elemento[el]["picos_simulados"], p, (lmin, lmax), tol, sigma, ruido,
            por_elemento[el]["escala"]["fator"] if por_elemento[el]["escala"]["encontrado"] else None,
            comp, cfg.peso_compartilhado, cfg.limiar_presenca,
            janela_densidade_nm=cfg.janela_densidade_nm, filtro_outliers=cfg.filtro_outliers_alias)
        por_elemento[el]["kdet_completo"] = kc
        r.update(kc)
        r.update(kdet.nivel_confianca_alias(
            r["k_det_alias"], kc["forte_encontrada"], kc.get("I_forte_exp", np.nan),
            3.0 * ruido if ruido else np.nan, el, cfg.prior_abundancia))
        if cfg.modelo_logistico:
            from . import validacao

            r["prob_logistica"] = validacao.aplicar_logistica(cfg.modelo_logistico, r)
        if cfg.criterio_presenca == "completo":
            r["presente"] = kc["presente_completo"]
        elif cfg.criterio_presenca == "alias":
            r["presente"] = r["presente_alias"]
        else:
            r["presente"] = r["k_det"] > 0.65
        r["decisao_operador"] = ""
        if el in cfg.elementos_forcados:
            r["presente"] = bool(cfg.elementos_forcados[el])
            r["decisao_operador"] = "confirmado" if r["presente"] else "descartado"
    resumo = pd.DataFrame(resumo)
    if not resumo.empty:
        col = {"completo": "k_completo", "alias": "k_det_alias", "projeto": "k_det"}[cfg.criterio_presenca]
        resumo = resumo.sort_values(col, ascending=False).reset_index(drop=True)
        frente = ["Elemento", "presente", "confianca", "k_completo", "k_det_alias", "k_det",
                  "decisao_operador"]
        resumo = resumo[frente + [c for c in resumo.columns if c not in frente]]
    return resumo, por_elemento, falhas


def _linhas_referencia(elementos, por_elemento, lmin, lmax, cfg, Te_eV, max_por_elemento=60):
    """Linhas de referência para a autocalibração.

    Usa o banco atômico (NIST, cache ou tabela offline) com as linhas mais
    intensas previstas em LTE; sem banco, usa os picos do espectro teórico
    (só posição, sem Boltzmann).
    """
    from . import atomic

    partes, com_atomico = [], True
    for el in elementos:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lin = atomic.carregar_linhas(el, lmin, lmax, max_ion=2).copy()
            lin["wavelength_nm"] = atomic.referencia_para_meio(lin["wavelength_nm"].to_numpy(float),
                                                               cfg.meio_espectro)
            lin["_I"] = lin["gk"] * lin["Aki"] / lin["wavelength_nm"] * np.exp(-lin["Ek_eV"] / Te_eV)
            lin = lin.nlargest(max_por_elemento, "_I").drop(columns="_I")
        except Exception:
            com_atomico = False
            ps = por_elemento[el]["picos_simulados"]
            ps = ps.nlargest(max_por_elemento, "intensity")
            lin = pd.DataFrame({"wavelength_nm": ps["wavelength"], "Aki": ps["intensity"],
                                "gk": 1.0, "Ek_eV": np.nan, "Ei_eV": np.nan,
                                "especie": f"{el} ?"})
        partes.append(lin)
    if not partes:
        return pd.DataFrame(), False
    return pd.concat(partes, ignore_index=True), com_atomico


def tabela_duvidas(resumo: pd.DataFrame, por_elemento: dict, cfg: Configuracao,
                   sigma_nm: float | None, tolerancia: float) -> pd.DataFrame:
    """Picos cuja atribuição merece confirmação do operador.

    Motivos: ``ambíguo`` (mais de um pico candidato, resolvido por regra; no
    critério ``'pontuacao'`` só entra quando a melhor pontuação é menos de 3×
    a segunda),
    ``compartilhado`` (o pico também explica linha de outro elemento
    provável), ``autoabsorção`` (razão de linhas fora do esperado),
    ``deslocamento alto`` (|Δλ| > 2,5σ após a calibração) e ``elemento
    duvidoso`` (confiança baixa: k entre limiar − 0,2 e o limiar).
    Elementos ausentes não entram. A coluna ``Decisao`` traz o que já foi
    decidido em ``cfg.revisao`` (ou ``'pendente'``).
    """
    linhas = []
    sig = max(sigma_nm if sigma_nm and np.isfinite(sigma_nm) else tolerancia / 2, tolerancia / 4)
    for _, r in resumo.iterrows():
        el = r["Elemento"]
        if r.get("confianca", "ausente") == "ausente" and not r["presente"]:
            continue
        d = por_elemento[el]
        corr = d["correlacao"]
        amb = set(d["ambiguos"]["Simulado_nm"].round(6)) if not d["ambiguos"].empty else set()
        duvidoso = r.get("confianca") == "baixa"
        rev = {round(float(k), 6): v for k, v in cfg.revisao.get(el, {}).items()}
        for _, c in corr.iterrows():
            mot = []
            if round(float(c["Simulado_nm"]), 6) in amb and c.get("Origem") != "operador":
                marg = c.get("Margem", np.nan)
                if pd.isna(marg):
                    mot.append("ambíguo")
                elif marg < 1.5:
                    mot.append(f"ambíguo (pontuação apertada, {marg:.2f}×)")
                elif marg < 3.0:
                    mot.append(f"ambíguo (margem {marg:.1f}×)")
                # margem ≥ 3: a pontuação separou bem os candidatos
            if c.get("Compartilhado_com", ""):
                mot.append(f"compartilhado com {c['Compartilhado_com']}")
            if bool(c.get("Suspeita_Autoabsorcao", False)):
                mot.append("autoabsorção suspeita")
            if abs(c["Delta_nm"]) > 2.5 * sig:
                mot.append("deslocamento alto")
            if duvidoso:
                mot.append("elemento duvidoso")
            if mot:
                linhas.append({"Elemento": el, "Simulado_nm": c["Simulado_nm"],
                               "Experimental_nm": c["Experimental_nm"],
                               "Delta_nm": c["Delta_nm"], "Intensidade_Sim": c["Intensidade_Sim"],
                               "Intensidade_Exp": c["Intensidade_Exp"],
                               "Intensidade_Exp_Bruta": c.get("Intensidade_Exp_Bruta", c["Intensidade_Exp"]),
                               "Motivos": "; ".join(mot),
                               "Decisao": rev.get(round(float(c["Simulado_nm"]), 6), "pendente")})
        for lam, dec in rev.items():   # linhas já rejeitadas continuam visíveis
            if dec == "rejeitado" and not any(abs(x["Simulado_nm"] - lam) < 1e-6 and x["Elemento"] == el
                                              for x in linhas):
                linhas.append({"Elemento": el, "Simulado_nm": lam, "Experimental_nm": np.nan,
                               "Delta_nm": np.nan, "Intensidade_Sim": np.nan,
                               "Intensidade_Exp": np.nan, "Intensidade_Exp_Bruta": np.nan,
                               "Motivos": "rejeitada pelo operador",
                               "Decisao": "rejeitado"})
    cols = ["Elemento", "Simulado_nm", "Experimental_nm", "Delta_nm", "Intensidade_Sim",
            "Intensidade_Exp", "Intensidade_Exp_Bruta", "Motivos", "Decisao"]
    return pd.DataFrame(linhas, columns=cols)


def analisar(
    entrada,
    elementos: list[str],
    saida=None,
    cfg: Configuracao | None = None,
    banco_existente=None,
    ignorar_falhas: bool = False,
    banco_somente_presentes: bool = False,
    medias: pd.DataFrame | None = None,
    configuracoes: pd.DataFrame | None = None,
) -> dict:
    """Executa o pipeline completo, com autocalibração por amostra.

    1. Lê e faz a média dos espectros; pré-processa; detecta e ajusta picos.
    2. **1ª passada**: simula e correlaciona cada elemento com tolerância
       ``cfg.tolerancia`` e ``cfg.Te_eV``.
    3. **Autocalibração** (``cfg.autocalibrar``): com as linhas dos elementos
       presentes na 1ª passada (critério ALIAS), estima deslocamento de λ,
       σ_λ, resolução e temperatura da própria amostra
       (:func:`calibracao.estimar_calibracao`).
    4. **2ª passada**: corrige as posições dos picos, usa a tolerância
       adaptada (≈ 4σ_λ) e a temperatura estimada, e recalcula os k_det.
    5. Monta a tabela de dúvidas e grava o banco.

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
        Elemento sem dados de simulação vai para ``falhas`` em vez de parar.
    banco_somente_presentes : bool, default False
        Grava no banco só os elementos presentes.
    medias, configuracoes : pandas.DataFrame, optional
        Espectro médio já lido (a interface evita reler o .rar).

    Returns
    -------
    dict
        ``medias``, ``configuracoes``, ``filtrado``, ``picos``, ``banco``,
        ``resumo`` (``presente`` segue ``cfg.criterio_presenca``),
        ``resumo_passada1``, ``por_elemento``, ``falhas``, ``calibracao``
        (:class:`calibracao.Calibracao` ou ``None``), ``duvidas``,
        ``tolerancia_usada``, ``Te_usada``, ``ruido`` e ``n_detectados``.
    """
    from . import calibracao as calib

    cfg = cfg or Configuracao()
    if cfg.criterio_presenca not in CRITERIOS:
        raise ValueError(f"criterio_presenca deve ser um de {CRITERIOS}")
    out_dir = Path(saida) if saida is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def gravar(df: pd.DataFrame, nome: str):
        if out_dir is not None and df is not None:
            df.to_csv(out_dir / nome, index=False)

    if medias is None:
        if isinstance(entrada, pd.DataFrame):
            medias, configuracoes = entrada, pd.DataFrame()
        else:
            _, medias, configuracoes = io.processar_espectros(entrada)
    configuracoes = configuracoes if configuracoes is not None else pd.DataFrame()
    gravar(medias, "medias.csv")
    gravar(configuracoes, "configuracoes.csv")
    if not configuracoes.empty:
        gravar(io.resumo_configuracoes(configuracoes), "configuracoes_resumo.csv")

    filtrado = pre_processar(medias, cfg)
    gravar(filtrado, "espectro_filtrado.csv")
    dt = detectar(medias, filtrado, cfg)
    p, ruido = dt["picos"], dt["ruido"]

    lmin, lmax = float(medias["Wavelength"].min()), float(medias["Wavelength"].max())
    tol, Te = cfg.tolerancia, cfg.Te_eV
    # perfil do aparelho: a 1ª passada já começa corrigida e com tolerância justa
    perfil, cal_perfil = None, None
    if cfg.perfil_instrumento:
        from .instrumento import PerfilInstrumento

        perfil = PerfilInstrumento.de_dict(cfg.perfil_instrumento)
        if perfil.valido:
            cal_perfil = perfil.como_calibracao()
            tol = float(min(cfg.tolerancia, perfil.tolerancia(0.5 * (lmin + lmax))))
    p1 = calib.aplicar_calibracao(p, cal_perfil) if cal_perfil is not None else p
    resumo, por_elemento, falhas = _avaliar_todos(
        elementos, p1, medias, lmin, lmax, cfg, tol, Te, ruido,
        cal_perfil.sigma_nm if cal_perfil is not None else None, ignorar_falhas, cal_perfil)
    resumo1, cal = resumo.copy(), None
    p_final = p1 if cal_perfil is not None else p.assign(Wavelength_bruto=p["Wavelength"])

    if cfg.autocalibrar and not resumo.empty:
        refs = resumo.loc[resumo["presente_alias"], "Elemento"].tolist()
        refs = [e for e in refs if cfg.elementos_forcados.get(e, True)]
        refs += [e for e, v in cfg.elementos_forcados.items() if v and e in por_elemento and e not in refs]
        if refs:
            lin_ref, com_atomico = _linhas_referencia(refs, por_elemento, lmin, lmax, cfg, Te)
            cal = calib.estimar_calibracao(p, lin_ref, cfg.tolerancia, ruido,
                                           grau=cfg.calibracao_grau, boltzmann=com_atomico)
        else:
            cal = calib.Calibracao(ruido=ruido, observacao="nenhum elemento presente na 1ª passada")
        if cal.valida:
            p_final = calib.aplicar_calibracao(p, cal)
            tol = calib.tolerancia_adaptada(cal, cfg.tolerancia)
            # só troca a T da simulação se o Boltzmann da amostra for confiável
            if (cfg.usar_T_calibrada and np.isfinite(cal.T_eV) and cal.n_linhas_boltzmann >= 5
                    and cal.sigma_T_eV / cal.T_eV <= cfg.incerteza_T_max):
                Te = cal.T_eV
            resumo, por_elemento, falhas = _avaliar_todos(
                elementos, p_final, medias, lmin, lmax, cfg, tol, Te, ruido, cal.sigma_nm,
                ignorar_falhas, cal)
    gravar(p_final, "picos.csv")
    for el, det in por_elemento.items():
        gravar(det["simulado"], f"simulado_{el}.csv")
        gravar(det["picos_simulados"], f"picos_simulados_{el}.csv")
        gravar(det["correlacao"], f"correlacao_picos_{el}.csv")
        gravar(det["ambiguos"], f"ambiguos_{el}.csv")

    banco = database.carregar_banco(banco_existente) if banco_existente else database._vazio()
    if not resumo.empty:
        # o banco recebe primeiro os elementos mais prováveis
        for el in resumo["Elemento"]:
            pres = bool(resumo.loc[resumo["Elemento"] == el, "presente"].iloc[0])
            if (banco_somente_presentes or cfg.elementos_forcados.get(el) is False) and not pres:
                por_elemento[el]["conflitos"] = pd.DataFrame()
                continue
            banco, conf = database.salvar_confirmados(
                banco, por_elemento[el]["correlacao"], el, tol, cfg.decisoes_banco.get(el))
            por_elemento[el]["conflitos"] = conf
    banco = database.adicionar_desconhecidos(banco, p_final, tol)
    duvidas = (tabela_duvidas(resumo, por_elemento, cfg, cal.sigma_nm if cal and cal.valida else None, tol)
               if not resumo.empty else tabela_duvidas(pd.DataFrame(columns=["Elemento"]), {}, cfg, None, tol))
    gravar(banco, "banco_picos_identificados.csv")
    gravar(resumo, "resumo_kdet.csv")
    gravar(resumo1, "resumo_kdet_passada1.csv")
    gravar(duvidas, "picos_duvidosos.csv")
    if cal is not None:
        gravar(cal.como_tabela(), "calibracao.csv")
    if out_dir is not None:
        cfg.salvar(out_dir / "configuracao.json")
    falhas = pd.DataFrame(falhas, columns=["Elemento", "erro"])
    if not falhas.empty:
        gravar(falhas, "elementos_nao_testados.csv")
    return {"medias": medias, "configuracoes": configuracoes, "filtrado": filtrado,
            "picos": p_final, "banco": banco, "resumo": resumo, "resumo_passada1": resumo1,
            "por_elemento": por_elemento, "falhas": falhas, "calibracao": cal,
            "duvidas": duvidas, "tolerancia_usada": tol, "Te_usada": Te, "ruido": ruido,
            "n_detectados": dt["n_detectados"], "perfil": perfil}


def resumo_amostra(r: dict) -> pd.DataFrame:
    """Valores calculados da amostra (somente leitura na interface)."""
    m, p, banco, cal = r["medias"], r["picos"], r["banco"], r.get("calibracao")
    passo = float(np.median(np.diff(m["Wavelength"]))) if len(m) > 1 else np.nan
    n_esf = (int(r["configuracoes"].shape[0]) if r.get("configuracoes") is not None
             and not r["configuracoes"].empty else np.nan)
    ident = banco[banco["Elemento"] != database.DESCONHECIDO] if not banco.empty else banco
    pres = r["resumo"].loc[r["resumo"]["presente"], "Elemento"].tolist() if not r["resumo"].empty else []
    duv = r.get("duvidas")
    itens = [
        ("Espectros (.esf) na média", n_esf, ""),
        ("λ mínimo", float(m["Wavelength"].min()), "nm"),
        ("λ máximo", float(m["Wavelength"].max()), "nm"),
        ("Pontos do espectro", len(m), ""),
        ("Passo médio", passo, "nm"),
        ("Intensidade máxima", float(m["Intensidade"].max()), "u.a."),
        ("Ruído da linha de base (σ, MAD)", r.get("ruido", np.nan), "u.a."),
        ("Picos detectados (antes do filtro de largura)", r.get("n_detectados", len(p)), ""),
        ("Picos após o filtro de largura", len(p), ""),
        ("Ajustes Lorentzianos convergidos",
         int(p["Ajuste_OK"].sum()) if "Ajuste_OK" in p else np.nan, ""),
        ("SNR mediano dos picos", float(p["SNR"].median()) if "SNR" in p and len(p) else np.nan, ""),
        ("Picos identificados no banco", len(ident), ""),
        ("Picos desconhecidos", len(banco) - len(ident), ""),
        ("Elementos testados", len(r["resumo"]), ""),
        ("Elementos presentes", ", ".join(pres) or "nenhum", ""),
        ("Picos com dúvida pendentes",
         int((duv["Decisao"] == "pendente").sum()) if duv is not None and len(duv) else 0, ""),
        ("Tolerância de casamento usada", r.get("tolerancia_usada", np.nan), "nm"),
        ("Temperatura usada na simulação", r.get("Te_usada", np.nan), "eV"),
    ]
    if cal is not None:
        itens += [("Autocalibração", "válida" if cal.valida else f"não aplicada ({cal.observacao})", ""),
                  ("Deslocamento de λ em λ_c", cal.a_nm, "nm"),
                  ("Incerteza de posição σ_λ", cal.sigma_nm, "nm"),
                  ("FWHM instrumental", cal.fwhm_instrumental_nm, "nm"),
                  ("Poder de resolução λ/Δλ", cal.poder_resolucao, "")]
    return pd.DataFrame(itens, columns=["Parametro", "Valor", "Unidade"])


def triagem(
    entrada,
    candidatos: list[str] | None = None,
    saida=None,
    cfg: Configuracao | None = None,
    banco_existente=None,
    medias: pd.DataFrame | None = None,
    configuracoes: pd.DataFrame | None = None,
) -> dict:
    """Testa automaticamente uma lista de elementos candidatos.

    Roda :func:`analisar` para todos os ``candidatos`` (padrão
    :data:`CANDIDATOS_PADRAO`), ordena pelo k_det do critério escolhido e
    grava no banco só os elementos presentes. Elementos sem dados de
    simulação aparecem em ``falhas`` / ``elementos_nao_testados.csv``.

    Returns
    -------
    dict
        O mesmo de :func:`analisar`, com ``presentes`` (lista ordenada).
    """
    r = analisar(entrada, candidatos or CANDIDATOS_PADRAO, saida=saida, cfg=cfg,
                 banco_existente=banco_existente, ignorar_falhas=True,
                 banco_somente_presentes=True, medias=medias, configuracoes=configuracoes)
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
    resposta=None,
    tabela_stark=None,
    atraso_s: float | None = None,
    escala_comprimento_mm: float = 1.0,
) -> dict:
    """Fase B: temperatura, densidade eletrônica, LTE e composição CF-LIBS.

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
    resposta : resposta.RespostaEspectral, optional
        Eficiência do espectrômetro; as áreas são divididas por ε(λ) antes do
        Boltzmann e linhas onde ε não é confiável ficam de fora.
    tabela_stark : pandas.DataFrame, optional
        Tabela de :func:`stark.carregar_tabela_stark`. Usada quando ``stark``
        e ``ne_cm3`` não são dados: toda linha casada com w (ou Hα) entra, e
        n_e é a mediana.
    atraso_s : float, optional
        Atraso de aquisição; escala de tempo do critério temporal de LTE.
    escala_comprimento_mm : float, default 1
        Escala espacial do critério de difusão (tamanho do plasma).

    Returns
    -------
    dict
        ``boltzmann`` (:class:`plasma.ResultadoBoltzmann`), ``ne_cm3``,
        ``mcwhirter``, ``lte`` (por elemento), ``ne_por_linha``,
        ``composicao``, ``linhas`` e ``deslocamento_nm``.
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
    if resposta is not None:
        linhas["Eficiencia"] = resposta.avaliar(linhas["wavelength_nm"])
        linhas["Area_Lorentziana"] = linhas["Area_Lorentziana_exp"] / linhas["Eficiencia"]
    usar = linhas["Area_Lorentziana"].fillna(0) > 0
    if excluir_ressonantes and "Ei_eV" in linhas:
        usar &= linhas["Ei_eV"].fillna(1) > 1e-3
    if excluir_nm:
        usar &= ~linhas["wavelength_nm"].round(3).isin([round(w, 3) for w in excluir_nm])
    linhas["Usada_Boltzmann"] = usar
    bolt = plasma.ajuste_boltzmann(linhas[usar])

    ne_linhas = pd.DataFrame()
    if ne_cm3 is None and not stark and tabela_stark is not None:
        from . import stark as _stark

        ne_linhas = _stark.densidades_por_linha(linhas, tabela_stark, bolt.T_K, fwhm_instrumental_nm)
        ne_linhas = ne_linhas[np.isfinite(ne_linhas["ne_cm3"])]
        if ne_linhas.empty:
            raise ValueError("Nenhuma linha casada tem w na tabela de Stark (preencha w_nm).")
        # linhas ressonantes alargam por autoabsorção e superestimam n_e: só entram
        # se não houver outra (El Sherbini et al., 2005)
        nao_res = ne_linhas[~ne_linhas["ressonante"]]
        ne_linhas["Usada"] = ~ne_linhas["ressonante"] if not nao_res.empty else True
        if nao_res.empty:
            warnings.warn("Só linhas ressonantes têm w: n_e pode estar superestimada por autoabsorção.")
        ne_cm3 = float(ne_linhas.loc[ne_linhas["Usada"], "ne_cm3"].median())
    if ne_cm3 is None:
        if not stark:
            raise ValueError("Informe ne_cm3, o dicionário 'stark' {λ: w} ou a tabela_stark.")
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
    lte = []
    for el in elementos:
        lin_el = linhas[linhas["especie"].astype(str).str.split().str[0] == el]
        neutras = lin_el[lin_el["especie"].astype(str).str.endswith(" I")]
        tr = plasma.transicao_lenta(neutras if not neutras.empty else lin_el, niveis[(el, 1)])
        if tr is None:
            continue
        c = plasma.criterios_lte(ne_cm3, bolt.T_eV, tr["delta_E_eV"], tr["f"],
                                 plasma.MASSA_ATOMICA.get(el, np.nan), escala_tempo_s=atraso_s,
                                 escala_comprimento_mm=escala_comprimento_mm)
        lte.append({"Elemento": el, "linha_nm": tr["lambda_nm"], **c})
    lte = pd.DataFrame(lte)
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
        if not lte.empty:
            lte.to_csv(out / "criterios_lte.csv", index=False)
        if not ne_linhas.empty:
            ne_linhas.to_csv(out / "ne_por_linha.csv", index=False)
    return {"boltzmann": bolt, "ne_cm3": ne_cm3, "mcwhirter": mcw, "lte": lte,
            "ne_por_linha": ne_linhas, "composicao": comp,
            "linhas": linhas, "deslocamento_nm": deslocs}
