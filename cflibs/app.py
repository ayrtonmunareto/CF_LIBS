"""Interface gráfica (Streamlit) do pipeline CF-LIBS.

Abrir com::

    cflibs interface                      # ou
    streamlit run cflibs/app.py -- <pasta ou .rar>

Abas
----
Amostra · Pré-processamento (WTH) · Detecção de picos · Lorentzianas ·
Identificação (NIST) · Dúvidas · Calibração · Exportar.

Toda a lógica está no pacote (:mod:`cflibs.pipeline` etc.); aqui só ficam os
controles e as tabelas editáveis, que viram ``Configuracao.escolhas``,
``revisao`` e ``elementos_forcados`` e disparam uma nova análise.
"""
from __future__ import annotations

import io as _io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from cflibs import atomic, io, pipeline, plots
from cflibs.pipeline import CANDIDATOS_PADRAO, Configuracao

st.set_page_config(page_title="CF-LIBS", layout="wide", page_icon="🔬")

# --------------------------------------------------------------------------
# estado
# --------------------------------------------------------------------------
ss = st.session_state
if "cfg" not in ss:
    ss.cfg = Configuracao()
if "entrada_txt" not in ss:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    ss.entrada_txt = args[0] if args else ""
ss.entrada = ss.entrada_txt
ss.setdefault("resultado", None)
ss.setdefault("elementos_ms", ["Cu"])
ss.setdefault("elementos", ss.elementos_ms)
ss.setdefault("amostra_info", {"nome": "", "matriz": "", "observacoes": ""})
ss.setdefault("mensagens", [])


@st.cache_data(show_spinner="Lendo os espectros...")
def _ler(caminho: str):
    individuais, medias, conf = io.processar_espectros(caminho)
    return medias, conf


def _escolher_com_tk(pasta: bool) -> str:
    """Abre a janela nativa do sistema (só funciona com o app rodando local)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        raiz = tk.Tk()
        raiz.withdraw()
        raiz.wm_attributes("-topmost", 1)
        if pasta:
            r = filedialog.askdirectory(title="Pasta com os arquivos .esf")
        else:
            r = filedialog.askopenfilename(title="Arquivo .rar",
                                           filetypes=[("RAR", "*.rar"), ("ESF", "*.esf"), ("Todos", "*.*")])
        raiz.destroy()
        return r or ""
    except Exception as erro:  # sem display (servidor) ou sem tkinter
        st.sidebar.warning(f"Janela de seleção indisponível ({type(erro).__name__}). "
                           "Cole o caminho ou use o envio de arquivos.")
        return ""


def _rodar():
    """Executa a análise com o estado atual e guarda o resultado."""
    if not ss.entrada:
        st.error("Escolha primeiro a pasta ou o arquivo com os dados.")
        return
    try:
        medias, conf = _ler(ss.entrada)
    except Exception as erro:
        st.error(f"Não consegui ler os dados: {erro}")
        return
    with st.spinner("Analisando (as simulações ficam em cache após a primeira vez)..."):
        try:
            r = pipeline.analisar(None, ss.elementos, cfg=ss.cfg, ignorar_falhas=True,
                                  medias=medias, configuracoes=conf)
        except Exception as erro:
            st.exception(erro)
            return
    ss.resultado = r


def _w(widget, rotulo, obj, campo, conv=None, **kw):
    """Widget ligado a um campo da configuração (``obj`` é ``cfg`` ou um dict dela).

    O valor fica em ``st.session_state['cfg.<campo>']``; :func:`_reiniciar_widgets`
    apaga essas chaves quando a configuração é trocada inteira.
    """
    nome = kw.pop("chave", campo)
    k = f"cfg.{nome}"
    atual = obj[campo] if isinstance(obj, dict) else getattr(obj, campo)
    if k not in ss:
        ss[k] = conv(atual) if conv else atual
    v = widget(rotulo, key=k, **kw)
    if isinstance(obj, dict):
        obj[campo] = v
    else:
        setattr(obj, campo, v)
    return v


def _reiniciar_widgets():
    for k in [k for k in ss.keys() if str(k).startswith("cfg.")]:
        del ss[k]


# --------------------------------------------------------------------------
# barra lateral: entrada de dados, elementos, configuração
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 CF-LIBS")
    st.subheader("1. Dados")
    c1, c2 = st.columns(2)
    if c1.button("📁 Pasta", width="stretch"):
        r = _escolher_com_tk(True)
        if r:
            ss.entrada_txt = r
    if c2.button("🗜️ Arquivo", width="stretch"):
        r = _escolher_com_tk(False)
        if r:
            ss.entrada_txt = r
    ss.entrada = st.text_input("Caminho da pasta ou do .rar", key="entrada_txt",
                               help="Pasta com arquivos .esf, ou um arquivo .rar com eles.")
    enviados = st.file_uploader("...ou envie os arquivos (.rar ou vários .esf)",
                                type=["rar", "esf"], accept_multiple_files=True)
    if enviados:
        destino = Path(tempfile.gettempdir()) / "cflibs_envio" / enviados[0].name.rsplit(".", 1)[0]
        destino.mkdir(parents=True, exist_ok=True)
        for f in enviados:
            (destino / f.name).write_bytes(f.getbuffer())
        alvo = destino / enviados[0].name if enviados[0].name.lower().endswith(".rar") else destino
        if str(alvo) != ss.entrada:
            ss.entrada = str(alvo)
            st.success(f"Arquivos recebidos em {destino}")
            st.caption("Usando os arquivos enviados (o campo de caminho é ignorado enquanto houver envio).")

    st.subheader("2. Elementos")
    modo = st.radio("Modo", ["Escolher elementos", "Triagem automática (21 candidatos)"],
                    horizontal=False)
    if modo.startswith("Triagem"):
        ss.elementos = list(CANDIDATOS_PADRAO)
        st.caption(", ".join(CANDIDATOS_PADRAO))
    else:
        opcoes = sorted(set(CANDIDATOS_PADRAO) | set(ss.elementos_ms) | set(atomic.IONIZACAO_EV))
        ss.elementos = st.multiselect("Elementos", opcoes, key="elementos_ms")

    st.subheader("3. Configuração")
    cfg_arq = st.file_uploader("Carregar configuração (.json)", type=["json"])
    if cfg_arq is not None and st.button("Aplicar configuração carregada"):
        ss.cfg = Configuracao.de_dict(json.loads(cfg_arq.getvalue().decode("utf-8")))
        _reiniciar_widgets()
        st.success("Configuração carregada.")
    st.download_button("Salvar configuração atual (.json)",
                       json.dumps(ss.cfg.para_dict(), indent=2, ensure_ascii=False),
                       file_name="configuracao_cflibs.json", mime="application/json")
    if st.button("Restaurar padrões"):
        ss.cfg = Configuracao()
        _reiniciar_widgets()
        st.rerun()

    st.divider()
    if st.button("▶️ Rodar / atualizar análise", type="primary", width="stretch"):
        _rodar()

cfg: Configuracao = ss.cfg
r = ss.resultado

abas = st.tabs(["Amostra", "Pré-processamento (WTH)", "Detecção de picos", "Lorentzianas",
                "Identificação (NIST)", "Dúvidas", "Calibração", "Exportar"])

# --------------------------------------------------------------------------
# Amostra
# --------------------------------------------------------------------------
with abas[0]:
    st.header("Amostra")
    if r is None:
        st.info("Escolha os dados na barra lateral e clique em **Rodar / atualizar análise**.")
    else:
        m = r["medias"]
        res = r["resumo"]
        pres = res.loc[res["presente"], "Elemento"].tolist() if not res.empty else []
        k = st.columns(6)
        k[0].metric("λ mínimo (nm)", f"{m['Wavelength'].min():.3f}")
        k[1].metric("λ máximo (nm)", f"{m['Wavelength'].max():.3f}")
        k[2].metric("Picos", len(r["picos"]))
        n_id = int((r["banco"]["Elemento"] != "Desconhecido").sum()) if not r["banco"].empty else 0
        k[3].metric("Picos identificados", n_id)
        k[4].metric("Elementos presentes", len(pres), help=", ".join(pres))
        pend = int((r["duvidas"]["Decisao"] == "pendente").sum()) if len(r["duvidas"]) else 0
        k[5].metric("Dúvidas pendentes", pend)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("Informações editáveis")
        info = ss.amostra_info
        if r is not None and not info["nome"]:
            info["nome"] = Path(ss.entrada).stem
        info["nome"] = st.text_input("Nome da amostra", info["nome"])
        matrizes = ["não informada", "metal", "solo", "planta (milho)", "outra"]
        info["matriz"] = st.selectbox("Matriz", matrizes,
                                      index=matrizes.index(info["matriz"]) if info["matriz"] in matrizes else 0)
        info["observacoes"] = st.text_area("Observações", info["observacoes"])
        st.markdown("**Configurações da análise**")
        c = st.columns(2)
        _w(c[0].radio, "Meio do espectro", cfg, "meio_espectro", options=list(atomic.MEIOS),
           horizontal=True,
           help="ar: espectro calibrado em ar; vacuo: em vácuo; misto: vácuo < 200 nm e ar acima "
                "(convenção do NIST). Pela regra do projeto, a conversão Edlén/Birch-Downs "
                "só é aplicada acima de 200 nm.")
        _w(c[1].selectbox, "Espectro teórico", cfg, "simulador",
           options=["auto", "simlibs", "nist", "offline"],
           help="auto: simLIBS → cache NIST → tabela offline (só Cu).")
        c = st.columns(3)
        _w(c[0].number_input, "Tolerância 1ª passada (nm)", cfg, "tolerancia", float,
           min_value=0.01, max_value=1.0, step=0.01)
        _w(c[1].number_input, "T inicial da simulação (eV)", cfg, "Te_eV", float,
           min_value=0.2, max_value=5.0, step=0.05)
        try:
            cfg.Ne_cm3 = float(c[2].text_input("n_e da simulação (cm⁻³)", f"{cfg.Ne_cm3:.2e}"))
        except ValueError:
            c[2].error("Use um número, ex.: 1e17")
        c = st.columns(3)
        _w(c[0].checkbox, "Autocalibração por amostra", cfg, "autocalibrar",
           help="2ª passada com Δλ, σ_λ e T estimados da própria amostra.")
        _w(c[1].checkbox, "Usar T da amostra na 2ª passada", cfg, "usar_T_calibrada",
           help="Só se o Boltzmann da amostra tiver ≥ 5 linhas e σ_T/T ≤ 20 %.")
        _w(c[2].selectbox, "Δλ(λ)", cfg, "calibracao_grau", int, options=[1, 0],
           format_func=lambda g: "linear" if g else "constante")
        c = st.columns(3)
        _w(c[0].selectbox, "Critério de presença", cfg, "criterio_presenca",
           options=list(pipeline.CRITERIOS),
           help="completo: ALIAS + autocalibração (padrão); alias: Noël et al. 2025; projeto: k_det do notebook.")
        _w(c[1].number_input, "Limiar de presença", cfg, "limiar_presenca", float,
           min_value=0.1, max_value=0.95, step=0.05)
        _w(c[2].selectbox, "Ambiguidade automática", cfg, "criterio_ambiguidade",
           options=["mais_proximo", "mais_intenso"])
        if st.button("Aplicar e reanalisar", key="ap_amostra"):
            _rodar()
            st.rerun()
    with col_b:
        if r is not None:
            st.subheader("Valores calculados (somente leitura)")
            st.dataframe(pipeline.resumo_amostra(r).astype({"Valor": str}), hide_index=True,
                         width="stretch")
            if not r["configuracoes"].empty:
                st.subheader("Configurações de aquisição (arquivo .esf)")
                st.dataframe(io.resumo_configuracoes(r["configuracoes"]).astype({"Valor": str}),
                             hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Pré-processamento
# --------------------------------------------------------------------------
with abas[1]:
    st.header("Pré-processamento")
    st.caption("PCHIP → remoção de fundo white top-hat (WTH) → wavelet → Savitzky-Golay.")
    c = st.columns(4)
    _w(c[0].number_input, "Fator PCHIP", cfg, "fator_pchip", int, min_value=1, max_value=20)
    _w(c[1].number_input, "Tamanho do WTH (pontos)", cfg, "tamanho_tophat", int, min_value=5,
       max_value=2000, step=5, help="Maior que a largura das linhas em pontos da grade PCHIP.")
    _w(c[2].number_input, "Janela SG", cfg, "savgol_janela", int, min_value=3, max_value=101, step=2)
    _w(c[3].number_input, "Ordem SG", cfg, "savgol_ordem", int, min_value=1, max_value=8)
    w = cfg.wavelet
    c = st.columns(4)
    _w(c[0].selectbox, "Wavelet", w, "wavelet", chave="wavelet.nome",
       options=sorted({"sym8", "sym4", "db4", "db8", "coif3", "bior3.5", w["wavelet"]}))
    _w(c[1].selectbox, "Limiar", w, "modo", chave="wavelet.modo", options=["hard", "soft"])
    _w(c[2].number_input, "Fator do limiar", w, "fator_limiar", float, chave="wavelet.fator",
       min_value=0.0, max_value=3.0, step=0.05)
    _w(c[3].number_input, "Nível para σ", w, "nivel_sigma", int, chave="wavelet.nivel",
       min_value=1, max_value=10)
    if cfg.savgol_ordem >= cfg.savgol_janela:
        st.warning("A ordem do Savitzky-Golay precisa ser menor que a janela.")
    if st.button("Aplicar e reanalisar", key="ap_pre"):
        _rodar()
        st.rerun()
    if r is not None:
        f = r["filtrado"]
        lo, hi = float(f["Wavelength"].min()), float(f["Wavelength"].max())
        jan = st.slider("Trecho exibido (nm)", lo, hi, (lo, min(hi, lo + 60.0)), key="jan_pre")
        st.plotly_chart(plots.figura_filtros(f[f["Wavelength"].between(*jan)]), width="stretch")

# --------------------------------------------------------------------------
# Detecção de picos
# --------------------------------------------------------------------------
with abas[2]:
    st.header("Detecção de picos")
    st.caption("Máximos de −d²I/dλ² (Savitzky-Golay). Os padrões vêm do notebook; mude só se quiser.")
    d = cfg.deteccao
    if st.toggle("Personalizar a detecção", key="pers_det"):
        c = st.columns(4)
        _w(c[0].number_input, "Janela da derivada", d, "janela_derivada", int, chave="det.janela",
           min_value=5, max_value=101, step=2)
        _w(c[1].number_input, "Ordem do polinômio", d, "ordem", int, chave="det.ordem",
           min_value=2, max_value=8)
        _w(c[2].number_input, "Corte de altura (fração do máx.)", d, "altura_rel", float,
           chave="det.altura", min_value=0.0, max_value=0.5, step=0.001, format="%.4f")
        _w(c[3].number_input, "Corte de proeminência (fração)", d, "proeminencia_rel", float,
           chave="det.prom", min_value=0.0, max_value=0.5, step=0.001, format="%.4f")
        c = st.columns(4)
        _w(c[0].number_input, "Largura mínima (pontos)", d, "largura_min", lambda v: int(v or 0),
           chave="det.largura", min_value=0, max_value=200)
        _w(c[1].number_input, "Distância mínima (pontos)", d, "distancia", int, chave="det.dist",
           min_value=1, max_value=200)
        _w(c[2].number_input, "Raio do refino do máximo", d, "refino", int, chave="det.refino",
           min_value=0, max_value=50)
        _w(c[3].checkbox, "Filtro de largura (Dossiê §3.2)", cfg, "filtrar_fwhm")
        if cfg.filtrar_fwhm:
            ff = cfg.filtro_fwhm
            c = st.columns(4)
            _w(c[0].number_input, "Fração de picos fortes", ff, "fracao_fortes", float, chave="ff.frac",
               min_value=0.05, max_value=1.0, step=0.05)
            _w(c[1].number_input, "FWHM mín. (× ref.)", ff, "fator_min", float, chave="ff.min",
               min_value=0.0, max_value=1.0, step=0.05)
            _w(c[2].number_input, "FWHM máx. (× ref.)", ff, "fator_max", float, chave="ff.max",
               min_value=1.0, max_value=20.0, step=0.5)
            _w(c[3].number_input, "Intensidade soberana (fração)", ff, "intensidade_soberana", float,
               chave="ff.sob", min_value=0.0, max_value=1.0, step=0.01)
        c = st.columns(2)
        if c[0].button("Aplicar e reanalisar", key="ap_det"):
            _rodar()
            st.rerun()
        if c[1].button("Voltar aos padrões da detecção"):
            cfg.deteccao = pipeline._det_padrao()
            cfg.filtro_fwhm = pipeline._fwhm_padrao()
            _reiniciar_widgets()
            st.rerun()
    if r is not None:
        f, p = r["filtrado"], r["picos"]
        st.write(f"**{r['n_detectados']}** picos detectados, **{len(p)}** após o filtro de largura.")
        lo, hi = float(f["Wavelength"].min()), float(f["Wavelength"].max())
        jan = st.slider("Trecho exibido (nm)", lo, hi, (lo, hi), key="jan_det")
        pv = p.assign(Wavelength=p["Wavelength_bruto"]) if "Wavelength_bruto" in p else p
        st.plotly_chart(plots.figura_picos(f[f["Wavelength"].between(*jan)], pv[pv["Wavelength"].between(*jan)]),
                        width="stretch")
        st.dataframe(p, width="stretch", height=300)

# --------------------------------------------------------------------------
# Lorentzianas
# --------------------------------------------------------------------------
with abas[3]:
    st.header("Ajuste Lorentziano")
    st.caption("L(λ) = A·γ²/((λ−λ₀)²+γ²), área = π·A·γ, com fundo linear local; picos a menos de "
               "'tolerância de grupo' são ajustados juntos (ombros).")
    lz = cfg.lorentz
    if st.toggle("Personalizar as Lorentzianas", key="pers_lz"):
        c = st.columns(4)
        _w(c[0].number_input, "Tolerância de grupo (nm)", lz, "tolerancia_grupo", float, chave="lz.grupo",
           min_value=0.05, max_value=3.0, step=0.05)
        _w(c[1].number_input, "Margem da janela (nm)", lz, "margem", float, chave="lz.margem",
           min_value=0.1, max_value=5.0, step=0.1)
        _w(c[2].number_input, "Deslocamento máx. do centro (nm)", lz, "desloc_max", float,
           chave="lz.desloc", min_value=0.005, max_value=1.0, step=0.005, format="%.3f")
        _w(c[3].checkbox, "Fundo linear local", cfg, "fundo_linear")
        c = st.columns(5)
        _w(c[0].number_input, "Amplitude mín. (× pico)", lz, "amp_min", float, chave="lz.amin",
           min_value=0.0, max_value=1.0, step=0.05)
        _w(c[1].number_input, "Amplitude máx. (× pico)", lz, "amp_max", float, chave="lz.amax",
           min_value=1.0, max_value=5.0, step=0.05)
        _w(c[2].number_input, "HWHM mín. (nm)", lz, "hwhm_min", float, chave="lz.hmin",
           min_value=0.0005, max_value=0.5, step=0.001, format="%.4f")
        _w(c[3].number_input, "HWHM máx. (nm)", lz, "hwhm_max_abs", float, chave="lz.hmax",
           min_value=0.005, max_value=2.0, step=0.005, format="%.3f")
        _w(c[4].number_input, "HWHM máx. (× FWHM medido)", lz, "hwhm_max_rel", float, chave="lz.hrel",
           min_value=0.5, max_value=10.0, step=0.1)
        c = st.columns(2)
        if c[0].button("Aplicar e reanalisar", key="ap_lz"):
            _rodar()
            st.rerun()
        if c[1].button("Voltar aos padrões das Lorentzianas"):
            cfg.lorentz = pipeline._lorentz_padrao()
            _reiniciar_widgets()
            st.rerun()
    if r is not None:
        p = r["picos"]
        ok = int(p["Ajuste_OK"].sum()) if "Ajuste_OK" in p else len(p)
        st.write(f"**{ok} de {len(p)}** ajustes convergiram.")
        opc = p.sort_values("Intensidade", ascending=False)
        centro = st.selectbox("Pico para inspecionar", opc["Wavelength_bruto" if "Wavelength_bruto" in p else "Wavelength"],
                              format_func=lambda v: f"{v:.3f} nm")
        larg = st.slider("Meia-largura da janela (nm)", 0.1, 3.0, 0.6, 0.1)
        st.plotly_chart(plots.figura_lorentzianas(r["medias"], p, centro - larg, centro + larg),
                        width="stretch")
        cols = [c for c in ["Wavelength", "Wavelength_bruto", "Intensidade", "Intensidade_Fit", "Centro_Fit",
                            "FWHM_nm", "FWHM_Fit", "Area_Lorentziana", "SNR", "Ajuste_OK"] if c in p]
        st.dataframe(p[cols], width="stretch", height=300)

# --------------------------------------------------------------------------
# Identificação
# --------------------------------------------------------------------------
with abas[4]:
    st.header("Identificação (referência NIST)")
    if r is None:
        st.info("Rode a análise primeiro.")
    elif r["resumo"].empty:
        st.warning("Nenhum elemento pôde ser testado.")
        if not r["falhas"].empty:
            st.dataframe(r["falhas"], hide_index=True)
    else:
        res = r["resumo"]
        st.caption(f"Critério de presença: **{cfg.criterio_presenca}** (limiar {cfg.limiar_presenca}). "
                   f"Tolerância usada: {r['tolerancia_usada']:.3f} nm; T da simulação: {r['Te_usada']:.3f} eV.")
        cols = ["Elemento", "presente", "confianca", "k_completo", "k_det_alias", "k_det", "N_casadas",
                "N_detectaveis", "k_rate_det", "p_acaso", "k_shift_g", "k_sim_sa", "k_rank", "k_int",
                "decisao_operador"]

        def _cor(row):
            cor = {"alta": "#d4efdf", "media": "#e8f6f3", "baixa": "#fcf3cf"}.get(row["confianca"], "")
            return [f"background-color: {cor}" if cor else ""] * len(row)

        st.dataframe(res[[c for c in cols if c in res]].style.apply(_cor, axis=1).format(precision=3),
                     hide_index=True, width="stretch")
        if not r["falhas"].empty:
            with st.expander(f"{len(r['falhas'])} elemento(s) não testado(s)"):
                st.dataframe(r["falhas"], hide_index=True)
        todos = st.checkbox("Mostrar também os elementos não presentes no gráfico")
        els = st.multiselect("Elementos no gráfico",
                             res["Elemento"].tolist(),
                             default=res.loc[res["presente"], "Elemento"].tolist() if not todos
                             else res["Elemento"].tolist())
        st.plotly_chart(plots.figura_identificacao(r["medias"], res, r["por_elemento"], r["duvidas"],
                                                   elementos=els, calibracao=r["calibracao"]),
                        width="stretch")

        st.subheader("Editar identificações de um elemento")
        el = st.selectbox("Elemento", res["Elemento"].tolist())
        c = st.columns(3)
        atual = {True: "Confirmar presença", False: "Descartar"}.get(cfg.elementos_forcados.get(el), "Automático")
        dec = c[0].radio("Decisão sobre o elemento", ["Automático", "Confirmar presença", "Descartar"],
                         index=["Automático", "Confirmar presença", "Descartar"].index(atual), horizontal=True)
        corr = r["por_elemento"][el]["correlacao"].copy()
        st.caption("Desmarque **Aceitar** para descartar a linha, ou digite outro **Experimental_nm** "
                   "para atribuir a linha a outro pico. Depois clique em Aplicar.")
        ed_cols = ["Simulado_nm", "Experimental_nm", "Delta_nm", "Intensidade_Sim", "Intensidade_Exp",
                   "Origem", "Suspeita_Autoabsorcao", "Compartilhado_com"]
        tab = corr[[x for x in ed_cols if x in corr]].copy()
        tab.insert(0, "Aceitar", True)
        rej = {round(float(k), 6) for k, v in cfg.escolhas.get(el, {}).items() if v is None}
        rej |= {round(float(k), 6) for k, v in cfg.revisao.get(el, {}).items() if v == "rejeitado"}
        if rej:
            extra = pd.DataFrame({"Aceitar": False, "Simulado_nm": sorted(rej)})
            tab = pd.concat([tab, extra], ignore_index=True)
        editada = st.data_editor(
            tab, hide_index=True, width="stretch", key=f"ed_{el}",
            disabled=[x for x in tab.columns if x not in ("Aceitar", "Experimental_nm")],
            column_config={"Aceitar": st.column_config.CheckboxColumn(),
                           "Experimental_nm": st.column_config.NumberColumn(format="%.4f")})
        if st.button("Aplicar edições e reanalisar", type="primary", key="ap_id"):
            esc = dict(cfg.escolhas.get(el, {}))
            rev = dict(cfg.revisao.get(el, {}))
            for i, row in editada.iterrows():
                lam = round(float(row["Simulado_nm"]), 6)
                if not row["Aceitar"]:
                    esc[lam] = None
                    continue
                if rev.get(lam) == "rejeitado":
                    rev.pop(lam)
                if esc.get(lam, 0) is None:
                    esc.pop(lam)
                orig = tab.loc[i, "Experimental_nm"] if i < len(tab) else np.nan
                novo = row.get("Experimental_nm")
                if pd.notna(novo) and (pd.isna(orig) or abs(float(novo) - float(orig)) > 1e-6):
                    # a escolha é na escala bruta do espectro: desfaz a calibração
                    cal = r["calibracao"]
                    bruto = float(novo) + (float(cal.deslocamento(novo)) if cal is not None and cal.valida else 0.0)
                    esc[lam] = bruto
            cfg.escolhas[el], cfg.revisao[el] = esc, rev
            if dec == "Automático":
                cfg.elementos_forcados.pop(el, None)
            else:
                cfg.elementos_forcados[el] = dec == "Confirmar presença"
            _rodar()
            st.rerun()
        amb = r["por_elemento"][el]["ambiguos"]
        if not amb.empty:
            with st.expander(f"{amb['Simulado_nm'].nunique()} linha(s) com mais de um candidato"):
                lam = st.selectbox("Linha teórica", sorted(amb["Simulado_nm"].unique()),
                                   format_func=lambda v: f"{v:.3f} nm")
                g = amb[amb["Simulado_nm"] == lam]
                st.plotly_chart(plots.figura_inspecao(r["medias"], g, lam, float(g["Intensidade_Sim"].iloc[0])))
                st.dataframe(g, hide_index=True)

# --------------------------------------------------------------------------
# Dúvidas
# --------------------------------------------------------------------------
with abas[5]:
    st.header("Picos com dúvida")
    st.caption("Linhas atribuídas que merecem confirmação: ambíguas, compartilhadas com outro elemento, "
               "com suspeita de autoabsorção, com deslocamento alto ou de elemento com confiança baixa.")
    if r is None:
        st.info("Rode a análise primeiro.")
    elif r["duvidas"].empty:
        st.success("Nenhum pico duvidoso nesta análise.")
    else:
        dv = r["duvidas"].copy()
        so_pend = st.checkbox("Mostrar só os pendentes", True)
        if so_pend:
            dv = dv[dv["Decisao"] == "pendente"]
        if dv.empty:
            st.success("Todas as dúvidas já foram decididas.")
        else:
            editada = st.data_editor(
                dv, hide_index=True, width="stretch", key="ed_duvidas",
                disabled=[c for c in dv.columns if c != "Decisao"],
                column_config={"Decisao": st.column_config.SelectboxColumn(
                    options=["pendente", "confirmado", "rejeitado"], required=True)})
            if st.button("Aplicar decisões e reanalisar", type="primary"):
                for _, row in editada.iterrows():
                    if row["Decisao"] != "pendente":
                        cfg.revisao.setdefault(row["Elemento"], {})[round(float(row["Simulado_nm"]), 6)] = row["Decisao"]
                _rodar()
                st.rerun()
            st.subheader("Inspecionar")
            i = st.selectbox("Linha", range(len(dv)),
                             format_func=lambda j: f"{dv.iloc[j]['Elemento']} {dv.iloc[j]['Simulado_nm']:.3f} nm "
                                                   f"({dv.iloc[j]['Motivos']})")
            row = dv.iloc[i]
            cal = r["calibracao"]
            m = r["medias"].copy()
            if cal is not None and cal.valida:
                m["Wavelength"] = m["Wavelength"] - cal.deslocamento(m["Wavelength"])
            cand = pd.DataFrame([{"Experimental_nm": row["Experimental_nm"],
                                  "Intensidade_Exp": row["Intensidade_Exp"]}]).dropna()
            st.plotly_chart(plots.figura_inspecao(m, cand, float(row["Simulado_nm"]),
                                                  float(row["Intensidade_Sim"]) if pd.notna(row["Intensidade_Sim"]) else 1.0))

# --------------------------------------------------------------------------
# Calibração
# --------------------------------------------------------------------------
with abas[6]:
    st.header("Autocalibração da amostra")
    st.caption("Estimada das linhas dos elementos presentes na 1ª passada (CF-LIBS: sem curva externa). "
               "Corrige o deslocamento de λ, adapta a tolerância (≈ 4σ_λ) e a temperatura da simulação.")
    if r is None:
        st.info("Rode a análise primeiro.")
    elif r["calibracao"] is None:
        st.info("Autocalibração desligada (aba Amostra).")
    else:
        cal = r["calibracao"]
        if not cal.valida:
            st.warning(f"Calibração não aplicada: {cal.observacao}")
        c = st.columns(5)
        c[0].metric("Δλ em λ_c (nm)", f"{cal.a_nm:+.4f}")
        c[1].metric("σ_λ (nm)", f"{cal.sigma_nm:.4f}")
        c[2].metric("Tolerância usada (nm)", f"{r['tolerancia_usada']:.3f}")
        c[3].metric("FWHM instrumental (nm)", f"{cal.fwhm_instrumental_nm:.4f}")
        c[4].metric("T (eV)", f"{cal.T_eV:.3f} ± {cal.sigma_T_eV:.3f}" if np.isfinite(cal.T_eV) else "—")
        dif = float(atomic.ar_para_vacuo(cal.lambda_c_nm) - cal.lambda_c_nm)
        if cal.valida and abs(abs(cal.a_nm) - dif) < 0.3 * dif:
            st.warning(f"O deslocamento ({cal.a_nm:+.3f} nm) é parecido com a diferença ar-vácuo em "
                       f"λ_c ({dif:.3f} nm): confira o **meio do espectro** na aba Amostra.")
        st.plotly_chart(plots.figura_calibracao(cal), width="stretch")
        if cal.boltzmann is not None:
            st.plotly_chart(plots.figura_boltzmann(cal.boltzmann), width="stretch")
        st.dataframe(cal.como_tabela().astype({"Valor": str}), hide_index=True, width="stretch")
        if cal.pontos is not None:
            with st.expander("Linhas de referência"):
                st.dataframe(cal.pontos, width="stretch")
        with st.expander("Comparar com a 1ª passada (sem calibração)"):
            st.dataframe(r["resumo_passada1"][["Elemento", "presente", "k_completo", "k_det_alias", "k_det"]],
                         hide_index=True)

# --------------------------------------------------------------------------
# Exportar
# --------------------------------------------------------------------------
with abas[7]:
    st.header("Exportar")
    if r is None:
        st.info("Rode a análise primeiro.")
    else:
        nome = ss.amostra_info.get("nome") or Path(ss.entrada).stem or "amostra"
        pasta = st.text_input("Pasta de saída", str(Path(ss.entrada).parent / "resultados" / nome)
                              if ss.entrada else f"resultados/{nome}")
        if st.button("Gravar todos os CSVs, a configuração e os gráficos nessa pasta", type="primary"):
            with st.spinner("Gravando..."):
                pipeline.analisar(None, ss.elementos, saida=pasta, cfg=cfg, ignorar_falhas=True,
                                  medias=r["medias"], configuracoes=r["configuracoes"])
                out = Path(pasta)
                (out / "amostra.json").write_text(json.dumps(ss.amostra_info, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
                plots.figura_identificacao(r["medias"], r["resumo"], r["por_elemento"], r["duvidas"],
                                           calibracao=r["calibracao"]).write_html(out / "identificacao.html")
                if r["calibracao"] is not None:
                    plots.figura_calibracao(r["calibracao"]).write_html(out / "calibracao.html")
            st.success(f"Gravado em {pasta}")
        buf = _io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for nome_arq, df in [("resumo_kdet.csv", r["resumo"]), ("picos.csv", r["picos"]),
                                 ("banco_picos_identificados.csv", r["banco"]),
                                 ("picos_duvidosos.csv", r["duvidas"])]:
                z.writestr(nome_arq, df.to_csv(index=False))
            if r["calibracao"] is not None:
                z.writestr("calibracao.csv", r["calibracao"].como_tabela().to_csv(index=False))
            z.writestr("configuracao.json", json.dumps(cfg.para_dict(), indent=2, ensure_ascii=False))
        st.download_button("Baixar resultados principais (.zip)", buf.getvalue(), file_name=f"{nome}_cflibs.zip")
