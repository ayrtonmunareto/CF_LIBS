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

Os textos passam por :func:`cflibs.i18n.traduzir` (português ou inglês,
escolhido no topo da barra lateral).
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

from cflibs import atomic, i18n, io, pipeline, plots
from cflibs import resposta as resp_mod
from cflibs import stark as stark_mod
from cflibs.instrumento import PerfilInstrumento
from cflibs.matching import CRITERIOS_AMBIGUIDADE, PESOS_AMBIGUIDADE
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
ss.setdefault("idioma", "pt")
ss.setdefault("plasma", None)


_IDIOMA = ss.idioma


def _t(texto: str, **kw) -> str:
    """Traduz ``texto`` para o idioma escolhido e preenche ``{campos}``.

    Usa a variável do módulo (e não ``session_state``) porque os
    ``format_func`` dos widgets também são chamados fora da execução do script.
    """
    return i18n.traduzir(texto, _IDIOMA, **kw)


@st.cache_data(show_spinner=False)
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
            r = filedialog.askdirectory(title=_t("Pasta com os arquivos .esf"))
        else:
            r = filedialog.askopenfilename(title=_t("Arquivo .rar"),
                                           filetypes=[("RAR", "*.rar"), ("ESF", "*.esf"), ("*", "*.*")])
        raiz.destroy()
        return r or ""
    except Exception as erro:  # sem display (servidor) ou sem tkinter
        st.sidebar.warning(_t("Janela de seleção indisponível ({erro}). Cole o caminho ou use o envio de arquivos.",
                              erro=type(erro).__name__))
        return ""


def _rodar():
    """Executa a análise com o estado atual e guarda o resultado."""
    if not ss.entrada:
        st.error(_t("Escolha primeiro a pasta ou o arquivo com os dados."))
        return
    try:
        with st.spinner(_t("Lendo os espectros...")):
            medias, conf = _ler(ss.entrada)
    except Exception as erro:
        st.error(_t("Não consegui ler os dados: {erro}", erro=erro))
        return
    with st.spinner(_t("Analisando (as simulações ficam em cache após a primeira vez)...")):
        try:
            r = pipeline.analisar(None, ss.elementos, cfg=ss.cfg, ignorar_falhas=True,
                                  medias=medias, configuracoes=conf)
        except Exception as erro:
            st.exception(erro)
            return
    ss.resultado = r
    ss.plasma = None


def _w(widget, rotulo, obj, campo, conv=None, **kw):
    """Widget ligado a um campo da configuração (``obj`` é ``cfg`` ou um dict dela).

    O valor fica em ``st.session_state['cfg.<campo>']``; :func:`_reiniciar_widgets`
    apaga essas chaves quando a configuração é trocada inteira. ``rotulo`` e
    ``help`` são traduzidos aqui.
    """
    nome = kw.pop("chave", campo)
    k = f"cfg.{nome}"
    atual = obj[campo] if isinstance(obj, dict) else getattr(obj, campo)
    if k not in ss:
        ss[k] = conv(atual) if conv else atual
    if "help" in kw and kw["help"]:
        kw["help"] = _t(kw["help"])
    v = widget(_t(rotulo), key=k, **kw)
    if isinstance(obj, dict):
        obj[campo] = v
    else:
        setattr(obj, campo, v)
    return v


def _reiniciar_widgets():
    for k in [k for k in ss.keys() if str(k).startswith("cfg.")]:
        del ss[k]


def _df(df: pd.DataFrame) -> pd.DataFrame:
    """Cabeçalhos traduzidos (só para exibir; os CSVs gravados não mudam)."""
    return i18n.traduzir_colunas(df, _IDIOMA)


def _grafico(fig, **kw):
    """``st.plotly_chart`` com títulos, eixos e legendas no idioma escolhido."""
    return st.plotly_chart(i18n.traduzir_figura(fig, _IDIOMA), **kw)


def _tabela_valores(df: pd.DataFrame) -> pd.DataFrame:
    """Tabela Parametro/Valor/Unidade com os nomes dos parâmetros traduzidos."""
    d = df.astype({"Valor": str}).copy()
    d["Parametro"] = [_t(x) for x in d["Parametro"]]
    return _df(d)


#: Cor de fundo, ícone e texto de cada nível de confiança. O texto fica
#: sempre preto: o fundo é claro e, no tema escuro do Streamlit, a letra
#: branca sobre ele ficava ilegível.
NIVEIS = {
    "alta": ("#c8ecd4", "🟢", "alta"),
    "media": ("#fff1b8", "🟡", "média"),
    "baixa": ("#ffd9b3", "🟠", "baixa"),
    "ausente": ("", "⚪", "ausente"),
}


def _nivel(c: str) -> str:
    cor, icone, txt = NIVEIS.get(str(c), ("", "⚪", str(c)))
    return f"{icone} {_t(txt)}"


# --------------------------------------------------------------------------
# barra lateral: idioma, entrada de dados, elementos, configuração, aparelho
# --------------------------------------------------------------------------
with st.sidebar:
    ss.idioma = st.radio("Idioma / Language", list(i18n.IDIOMAS), key="idioma_radio",
                         format_func=lambda c: i18n.IDIOMAS[c], horizontal=True,
                         index=list(i18n.IDIOMAS).index(ss.idioma))
    if ss.idioma != _IDIOMA:      # troca de idioma: redesenha tudo já traduzido
        st.rerun()
    st.title("🔬 CF-LIBS")
    st.subheader(_t("1. Dados"))
    c1, c2 = st.columns(2)
    if c1.button(_t("📁 Pasta"), width="stretch"):
        r = _escolher_com_tk(True)
        if r:
            ss.entrada_txt = r
    if c2.button(_t("🗜️ Arquivo"), width="stretch"):
        r = _escolher_com_tk(False)
        if r:
            ss.entrada_txt = r
    ss.entrada = st.text_input(_t("Caminho da pasta ou do .rar"), key="entrada_txt",
                               help=_t("Pasta com arquivos .esf, ou um arquivo .rar com eles."))
    enviados = st.file_uploader(_t("...ou envie os arquivos (.rar, .esf, .csv ou .txt)"),
                                type=["rar", "esf", "csv", "txt"], accept_multiple_files=True)
    if enviados:
        destino = Path(tempfile.gettempdir()) / "cflibs_envio" / enviados[0].name.rsplit(".", 1)[0]
        destino.mkdir(parents=True, exist_ok=True)
        for f in enviados:
            (destino / f.name).write_bytes(f.getbuffer())
        alvo = (destino / enviados[0].name
                if enviados[0].name.lower().endswith((".rar", ".csv", ".txt")) and len(enviados) == 1
                else destino)
        if str(alvo) != ss.entrada:
            ss.entrada = str(alvo)
            st.success(_t("Arquivos recebidos em {destino}", destino=destino))
            st.caption(_t("Usando os arquivos enviados (o campo de caminho é ignorado enquanto houver envio)."))

    st.subheader(_t("2. Elementos"))
    modos = ["escolher", "triagem"]
    # sem key: ao trocar o idioma o rótulo muda e o widget é recriado com o índice salvo
    modo = st.radio(_t("Modo"), modos, horizontal=False, index=modos.index(ss.get("modo_atual", "escolher")),
                    format_func=lambda m: _t("Escolher elementos") if m == "escolher"
                    else _t("Triagem automática ({n} candidatos)", n=len(CANDIDATOS_PADRAO)))
    ss.modo_atual = modo
    if modo == "triagem":
        ss.elementos = list(CANDIDATOS_PADRAO)
        st.caption(", ".join(CANDIDATOS_PADRAO))
    else:
        opcoes = sorted(set(CANDIDATOS_PADRAO) | set(ss.elementos_ms) | set(atomic.IONIZACAO_EV))
        ss.elementos = st.multiselect(_t("Elementos"), opcoes, key="elementos_ms")

    st.subheader(_t("3. Configuração"))
    cfg_arq = st.file_uploader(_t("Carregar configuração (.json)"), type=["json"])
    if cfg_arq is not None and st.button(_t("Aplicar configuração carregada")):
        ss.cfg = Configuracao.de_dict(json.loads(cfg_arq.getvalue().decode("utf-8")))
        _reiniciar_widgets()
        st.success(_t("Configuração carregada."))
    st.download_button(_t("Salvar configuração atual (.json)"),
                       json.dumps(ss.cfg.para_dict(), indent=2, ensure_ascii=False),
                       file_name="configuracao_cflibs.json", mime="application/json")
    if st.button(_t("Restaurar padrões")):
        perfil_atual = ss.cfg.perfil_instrumento
        ss.cfg = Configuracao(perfil_instrumento=perfil_atual)
        _reiniciar_widgets()
        st.rerun()

    st.subheader(_t("4. Perfil do aparelho"))
    perf_arq = st.file_uploader(_t("Carregar perfil do aparelho (.json)"), type=["json"], key="perfil_up")
    if perf_arq is not None and st.button(_t("Usar este perfil")):
        try:
            pf = PerfilInstrumento.de_dict(json.loads(perf_arq.getvalue().decode("utf-8")))
            ss.cfg.perfil_instrumento = pf.para_dict()
            st.success(_t("Perfil '{nome}' carregado.", nome=pf.nome))
        except Exception as erro:
            st.error(_t("Perfil inválido: {erro}", erro=erro))
    if ss.cfg.perfil_instrumento:
        pf = PerfilInstrumento.de_dict(ss.cfg.perfil_instrumento)
        st.caption(_t("Em uso: **{nome}** ({n} calibração(ões)); Δλ = {a:+.4f} nm em {lc:.0f} nm; "
                      "tolerância ≈ {tol:.3f} nm.", nome=pf.nome, n=pf.n_calibracoes, a=pf.a_nm,
                      lc=pf.lambda_c_nm, tol=pf.tolerancia()))
        if st.button(_t("Não usar perfil")):
            ss.cfg.perfil_instrumento = None
            st.rerun()
    else:
        st.caption(_t("Nenhum perfil em uso: a 1ª passada usa a tolerância fixa. "
                      "Crie um perfil na aba Calibração."))

    st.divider()
    if st.button(_t("▶️ Rodar / atualizar análise"), type="primary", width="stretch"):
        _rodar()

cfg: Configuracao = ss.cfg
r = ss.resultado

abas = st.tabs([_t("Amostra"), _t("Pré-processamento (WTH)"), _t("Detecção de picos"), _t("Lorentzianas"),
                _t("Identificação (NIST)"), _t("Dúvidas"), _t("Calibração"), _t("Plasma (CF-LIBS)"),
                _t("Exportar")])


def _quadro_meios(lmin: float, lmax: float, meio: str):
    """Explica onde a referência está em ar e onde em vácuo para este espectro."""
    d = atomic.descrever_meios(lmin, lmax, meio)
    linhas = [_t("**Referência (NIST ASD):** vácuo abaixo de {a:.0f} nm, ar padrão (15 °C, 101 325 Pa) "
                 "de {a:.0f} a {b:.0f} nm e vácuo acima de {b:.0f} nm.",
                 a=atomic.LIMITE_VACUO_AR_NM, b=atomic.LIMITE_AR_VACUO_NM)]
    trechos = []
    for lo, hi in d["trecho_vacuo"]:
        trechos.append(_t("{lo:.1f}–{hi:.1f} nm em **vácuo**", lo=lo, hi=hi))
    if d["trecho_ar"] is not None:
        trechos.append(_t("{lo:.1f}–{hi:.1f} nm em **ar**", lo=d["trecho_ar"][0], hi=d["trecho_ar"][1]))
    linhas.append(_t("**Este espectro ({lo:.1f}–{hi:.1f} nm):** ", lo=lmin, hi=lmax) + "; ".join(trechos) + ".")
    if d["correcao_nm"]:
        c = d["correcao_nm"]
        linhas.append(_t("Diferença vácuo − ar no trecho em ar: {i:.3f} nm em {li:.0f} nm, {f:.3f} nm em {lf:.0f} nm.",
                         i=c["inicio"][1], li=c["inicio"][0], f=c["fim"][1], lf=c["fim"][0]))
    if meio == "vacuo":
        linhas.append(_t("Meio escolhido **vácuo**: as linhas de referência em ar são convertidas para vácuo "
                         "(Edlén / Birch & Downs)."))
    else:
        linhas.append(_t("Meio escolhido **{meio}**: o espectro segue a convenção do NIST; o simLIBS, que entrega "
                         "tudo em vácuo, é convertido para ar entre 200 e 2000 nm.", meio=_t(meio)))
    st.info("\n\n".join(linhas))


# --------------------------------------------------------------------------
# Amostra
# --------------------------------------------------------------------------
with abas[0]:
    st.header(_t("Amostra"))
    if r is None:
        st.info(_t("Escolha os dados na barra lateral e clique em **Rodar / atualizar análise**."))
    else:
        m = r["medias"]
        res = r["resumo"]
        pres = res.loc[res["presente"], "Elemento"].tolist() if not res.empty else []
        k = st.columns(6)
        k[0].metric(_t("λ mínimo (nm)"), f"{m['Wavelength'].min():.3f}")
        k[1].metric(_t("λ máximo (nm)"), f"{m['Wavelength'].max():.3f}")
        k[2].metric(_t("Picos"), len(r["picos"]))
        n_id = int((r["banco"]["Elemento"] != "Desconhecido").sum()) if not r["banco"].empty else 0
        k[3].metric(_t("Picos identificados"), n_id)
        k[4].metric(_t("Elementos presentes"), len(pres), help=", ".join(pres))
        pend = int((r["duvidas"]["Decisao"] == "pendente").sum()) if len(r["duvidas"]) else 0
        k[5].metric(_t("Dúvidas pendentes"), pend)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader(_t("Informações editáveis"))
        info = ss.amostra_info
        if r is not None and not info["nome"]:
            info["nome"] = Path(ss.entrada).stem
        info["nome"] = st.text_input(_t("Nome da amostra"), info["nome"])
        matrizes = ["não informada", "metal", "solo", "planta (milho)", "outra"]
        info["matriz"] = st.selectbox(_t("Matriz"), matrizes, format_func=_t,
                                      index=matrizes.index(info["matriz"]) if info["matriz"] in matrizes else 0)
        info["observacoes"] = st.text_area(_t("Observações"), info["observacoes"])
        st.markdown(_t("**Configurações da análise**"))
        _w(st.radio, "Meio do espectro", cfg, "meio_espectro", options=list(atomic.MEIOS),
           horizontal=False, captions=[_t(i18n.ROTULOS_MEIO[v]) for v in atomic.MEIOS],
           help="Em que meio o espectrômetro foi calibrado. O NIST tabela vácuo abaixo de 200 nm e ar "
                "de 200 a 2000 nm; 'ar' e 'misto' seguem essa convenção. A conversão Edlén/Birch-Downs "
                "só é aplicada acima de 200 nm.")
        if r is not None:
            _quadro_meios(float(r["medias"]["Wavelength"].min()), float(r["medias"]["Wavelength"].max()),
                          cfg.meio_espectro)
        c = st.columns(3)
        _w(c[0].selectbox, "Espectro teórico", cfg, "simulador",
           options=["auto", "simlibs", "nist", "offline"],
           help="auto: simLIBS → cache NIST → tabela offline (só Cu).")
        _w(c[1].number_input, "Resolução da simulação (λ/Δλ)", cfg, "resolucao_simulacao", int,
           min_value=500, max_value=200000, step=500,
           help="Poder de resolução passado ao simLIBS. Use o do espectrômetro (~10 000 no ARYELLE).")
        _w(c[2].selectbox, "Espécies simuladas", cfg, "carga_max_simulacao", int, options=[1, 2, 3],
           format_func=lambda q: {1: "I + II", 2: "I – III", 3: "I – IV"}[q],
           help="Carga máxima no simLIBS. O ALIAS usa só I e II.")
        c = st.columns(3)
        _w(c[0].number_input, "Tolerância 1ª passada (nm)", cfg, "tolerancia", float,
           min_value=0.01, max_value=1.0, step=0.01)
        _w(c[1].number_input, "T inicial da simulação (eV)", cfg, "Te_eV", float,
           min_value=0.2, max_value=5.0, step=0.05)
        try:
            cfg.Ne_cm3 = float(c[2].text_input(_t("n_e da simulação (cm⁻³)"), f"{cfg.Ne_cm3:.2e}"))
        except ValueError:
            c[2].error(_t("Use um número, ex.: 1e17"))
        c = st.columns(3)
        _w(c[0].checkbox, "Autocalibração por amostra", cfg, "autocalibrar",
           help="2ª passada com Δλ, σ_λ e T estimados da própria amostra.")
        _w(c[1].checkbox, "Usar T da amostra na 2ª passada", cfg, "usar_T_calibrada",
           help="Só se o Boltzmann da amostra tiver ≥ 5 linhas e σ_T/T ≤ 20 %.")
        _w(c[2].selectbox, "Δλ(λ)", cfg, "calibracao_grau", int, options=[1, 0],
           format_func=lambda g: _t("linear") if g else _t("constante"))
        c = st.columns(3)
        _w(c[0].selectbox, "Critério de presença", cfg, "criterio_presenca",
           options=list(pipeline.CRITERIOS),
           help="completo: ALIAS + autocalibração (padrão); alias: Noël et al. 2025; projeto: k_det do notebook.")
        _w(c[1].number_input, "Limiar de presença", cfg, "limiar_presenca", float,
           min_value=0.1, max_value=0.95, step=0.05)
        _w(c[2].selectbox, "Ambiguidade automática", cfg, "criterio_ambiguidade",
           options=list(CRITERIOS_AMBIGUIDADE), format_func=lambda v: _t(i18n.ROTULOS_AMBIGUIDADE[v]),
           help="Como escolher o pico quando há mais de um candidato na tolerância. 'Pontuação' compara "
                "posição (corrigida pelo deslocamento do próprio elemento), intensidade esperada, largura e "
                "sinal/ruído. Em todos os critérios um pico explica no máximo uma linha do elemento.")
        if cfg.criterio_ambiguidade == "pontuacao":
            with st.expander(_t("Pesos da pontuação de ambiguidade")):
                st.caption(_t("Média geométrica ponderada das sub-pontuações (0 a 1). Peso 0 desliga o critério."))
                pw = cfg.pesos_ambiguidade
                for chave in PESOS_AMBIGUIDADE:
                    pw.setdefault(chave, PESOS_AMBIGUIDADE[chave])
                c = st.columns(4)
                for i, (chave, rot) in enumerate([("posicao", "Posição"), ("intensidade", "Intensidade"),
                                                  ("largura", "Largura"), ("snr", "Sinal/ruído")]):
                    _w(c[i].number_input, rot, pw, chave, float, chave=f"amb.{chave}",
                       min_value=0.0, max_value=5.0, step=0.25)
        if st.button(_t("Aplicar e reanalisar"), key="ap_amostra"):
            _rodar()
            st.rerun()
    with col_b:
        if r is not None:
            st.subheader(_t("Valores calculados (somente leitura)"))
            st.dataframe(_tabela_valores(pipeline.resumo_amostra(r)), hide_index=True, width="stretch")
            if not r["configuracoes"].empty:
                st.subheader(_t("Configurações de aquisição (arquivo .esf)"))
                st.dataframe(_tabela_valores(io.resumo_configuracoes(r["configuracoes"])),
                             hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Pré-processamento
# --------------------------------------------------------------------------
with abas[1]:
    st.header(_t("Pré-processamento"))
    st.caption(_t("PCHIP → remoção de fundo white top-hat (WTH) → wavelet → Savitzky-Golay."))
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
        st.warning(_t("A ordem do Savitzky-Golay precisa ser menor que a janela."))
    if st.button(_t("Aplicar e reanalisar"), key="ap_pre"):
        _rodar()
        st.rerun()
    if r is not None:
        f = r["filtrado"]
        lo, hi = float(f["Wavelength"].min()), float(f["Wavelength"].max())
        jan = st.slider(_t("Trecho exibido (nm)"), lo, hi, (lo, min(hi, lo + 60.0)), key="jan_pre")
        _grafico(plots.figura_filtros(f[f["Wavelength"].between(*jan)]), width="stretch")

# --------------------------------------------------------------------------
# Detecção de picos
# --------------------------------------------------------------------------
with abas[2]:
    st.header(_t("Detecção de picos"))
    st.caption(_t("Máximos de −d²I/dλ² (Savitzky-Golay). Os padrões vêm do notebook; mude só se quiser."))
    d = cfg.deteccao
    if st.toggle(_t("Personalizar a detecção"), key="pers_det"):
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
        if c[0].button(_t("Aplicar e reanalisar"), key="ap_det"):
            _rodar()
            st.rerun()
        if c[1].button(_t("Voltar aos padrões da detecção")):
            cfg.deteccao = pipeline._det_padrao()
            cfg.filtro_fwhm = pipeline._fwhm_padrao()
            _reiniciar_widgets()
            st.rerun()
    if r is not None:
        f, p = r["filtrado"], r["picos"]
        st.write(_t("**{n}** picos detectados, **{m}** após o filtro de largura.", n=r["n_detectados"], m=len(p)))
        lo, hi = float(f["Wavelength"].min()), float(f["Wavelength"].max())
        jan = st.slider(_t("Trecho exibido (nm)"), lo, hi, (lo, hi), key="jan_det")
        pv = p.assign(Wavelength=p["Wavelength_bruto"]) if "Wavelength_bruto" in p else p
        _grafico(plots.figura_picos(f[f["Wavelength"].between(*jan)], pv[pv["Wavelength"].between(*jan)]),
                        width="stretch")
        st.dataframe(_df(p), width="stretch", height=300)

# --------------------------------------------------------------------------
# Lorentzianas
# --------------------------------------------------------------------------
with abas[3]:
    st.header(_t("Ajuste Lorentziano"))
    st.caption(_t("L(λ) = A·γ²/((λ−λ₀)²+γ²), área = π·A·γ, com fundo linear local; picos a menos de "
                  "'tolerância de grupo' são ajustados juntos (ombros)."))
    lz = cfg.lorentz
    if st.toggle(_t("Personalizar as Lorentzianas"), key="pers_lz"):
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
        if c[0].button(_t("Aplicar e reanalisar"), key="ap_lz"):
            _rodar()
            st.rerun()
        if c[1].button(_t("Voltar aos padrões das Lorentzianas")):
            cfg.lorentz = pipeline._lorentz_padrao()
            _reiniciar_widgets()
            st.rerun()
    if r is not None:
        p = r["picos"]
        ok = int(p["Ajuste_OK"].sum()) if "Ajuste_OK" in p else len(p)
        st.write(_t("**{ok} de {n}** ajustes convergiram.", ok=ok, n=len(p)))
        opc = p.sort_values("Intensidade", ascending=False)
        centro = st.selectbox(_t("Pico para inspecionar"),
                              opc["Wavelength_bruto" if "Wavelength_bruto" in p else "Wavelength"],
                              format_func=lambda v: f"{v:.3f} nm")
        larg = st.slider(_t("Meia-largura da janela (nm)"), 0.1, 3.0, 0.6, 0.1)
        _grafico(plots.figura_lorentzianas(r["medias"], p, centro - larg, centro + larg),
                        width="stretch")
        cols = [c for c in ["Wavelength", "Wavelength_bruto", "Intensidade", "Intensidade_Fit", "Centro_Fit",
                            "FWHM_nm", "FWHM_Fit", "Area_Lorentziana", "SNR", "Ajuste_OK"] if c in p]
        st.dataframe(_df(p[cols]), width="stretch", height=300)

# --------------------------------------------------------------------------
# Identificação
# --------------------------------------------------------------------------
with abas[4]:
    st.header(_t("Identificação (referência NIST)"))
    if r is None:
        st.info(_t("Rode a análise primeiro."))
    elif r["resumo"].empty:
        st.warning(_t("Nenhum elemento pôde ser testado."))
        if not r["falhas"].empty:
            st.dataframe(_df(r["falhas"]), hide_index=True)
    else:
        res = r["resumo"]
        lo_m, hi_m = float(r["medias"]["Wavelength"].min()), float(r["medias"]["Wavelength"].max())
        st.caption(_t("Critério de presença: **{crit}** (limiar {lim}). Tolerância usada: {tol:.3f} nm; "
                      "T da simulação: {T:.3f} eV; ambiguidade: {amb}.",
                      crit=cfg.criterio_presenca, lim=cfg.limiar_presenca, tol=r["tolerancia_usada"],
                      T=r["Te_usada"], amb=_t(i18n.ROTULOS_AMBIGUIDADE[cfg.criterio_ambiguidade])))
        dm = atomic.descrever_meios(lo_m, hi_m, cfg.meio_espectro)
        partes = [_t("{lo:.0f}–{hi:.0f} nm em vácuo", lo=a, hi=b) for a, b in dm["trecho_vacuo"]]
        if dm["trecho_ar"] is not None:
            partes.append(_t("{lo:.0f}–{hi:.0f} nm em ar", lo=dm["trecho_ar"][0], hi=dm["trecho_ar"][1]))
        st.caption(_t("Meio das referências (convenção NIST, fronteira em 200 nm): ") + "; ".join(partes)
                   + (_t(" — convertidas para vácuo (meio do espectro).") if cfg.meio_espectro == "vacuo" else "."))
        st.markdown(_t("Nível de confiança: 🟢 alta · 🟡 média · 🟠 baixa (pede confirmação) · ⚪ ausente"))
        cols = ["Elemento", "presente", "confianca", "k_completo", "k_det_alias", "k_det", "N_casadas",
                "N_detectaveis", "k_rate_det", "p_acaso", "k_shift_g", "k_sim_sa", "k_rank", "k_int",
                "decisao_operador"]
        tab = res[[c for c in cols if c in res]].copy()
        niv = tab["confianca"].copy() if "confianca" in tab else pd.Series([""] * len(tab))
        if "confianca" in tab:
            tab["confianca"] = [_nivel(c) for c in tab["confianca"]]
        tab = _df(tab)

        def _cor(row):
            cor = NIVEIS.get(str(niv.loc[row.name]), ("",))[0]
            return [f"background-color: {cor}; color: #000000" if cor else ""] * len(row)

        st.dataframe(tab.style.apply(_cor, axis=1).format(precision=3), hide_index=True, width="stretch")
        if not r["falhas"].empty:
            with st.expander(_t("{n} elemento(s) não testado(s)", n=len(r["falhas"]))):
                st.dataframe(_df(r["falhas"]), hide_index=True)
        todos = st.checkbox(_t("Mostrar também os elementos não presentes no gráfico"))
        els = st.multiselect(_t("Elementos no gráfico"),
                             res["Elemento"].tolist(),
                             default=res.loc[res["presente"], "Elemento"].tolist() if not todos
                             else res["Elemento"].tolist())
        fig = plots.figura_identificacao(r["medias"], res, r["por_elemento"], r["duvidas"],
                                         elementos=els, calibracao=r["calibracao"])
        if lo_m < atomic.LIMITE_VACUO_AR_NM < hi_m:
            fig.add_vline(x=atomic.LIMITE_VACUO_AR_NM, line_dash="dash", line_color="#7f8c8d",
                          annotation_text=_t("200 nm: vácuo ← | → ar"))
        _grafico(fig, width="stretch")

        st.subheader(_t("Editar identificações de um elemento"))
        el = st.selectbox(_t("Elemento"), res["Elemento"].tolist())
        c = st.columns(3)
        decisoes = ["auto", "confirmar", "descartar"]
        atual = {True: "confirmar", False: "descartar"}.get(cfg.elementos_forcados.get(el), "auto")
        dec = c[0].radio(_t("Decisão sobre o elemento"), decisoes, index=decisoes.index(atual), horizontal=True,
                         format_func=lambda v: _t({"auto": "Automático", "confirmar": "Confirmar presença",
                                                   "descartar": "Descartar"}[v]))
        corr = r["por_elemento"][el]["correlacao"].copy()
        st.caption(_t("Desmarque **Aceitar** para descartar a linha, ou digite outro **Experimental_nm** "
                      "para atribuir a linha a outro pico. Depois clique em Aplicar."))
        ed_cols = ["Simulado_nm", "Experimental_nm", "Delta_nm", "Intensidade_Sim", "Intensidade_Exp",
                   "Origem", "Pontuacao", "Margem", "Suspeita_Autoabsorcao", "Compartilhado_com"]
        tab = corr[[x for x in ed_cols if x in corr]].copy()
        tab.insert(1, "Meio_ref", atomic.meio_da_referencia(tab["Simulado_nm"].to_numpy(float))
                   if cfg.meio_espectro != "vacuo" else "vacuo")
        tab.insert(0, "Aceitar", True)
        rej = {round(float(k), 6) for k, v in cfg.escolhas.get(el, {}).items() if v is None}
        rej |= {round(float(k), 6) for k, v in cfg.revisao.get(el, {}).items() if v == "rejeitado"}
        if rej:
            extra = pd.DataFrame({"Aceitar": False, "Simulado_nm": sorted(rej)})
            tab = pd.concat([tab, extra], ignore_index=True)
        editada = st.data_editor(
            tab, hide_index=True, width="stretch", key=f"ed_{el}",
            disabled=[x for x in tab.columns if x not in ("Aceitar", "Experimental_nm")],
            column_config={"Aceitar": st.column_config.CheckboxColumn(_t("Aceitar")),
                           "Experimental_nm": st.column_config.NumberColumn(format="%.4f"),
                           "Meio_ref": st.column_config.TextColumn(
                               _t("Meio da referência"),
                               help=_t("vácuo abaixo de 200 nm; ar de 200 a 2000 nm (convenção NIST)"))})
        if st.button(_t("Aplicar edições e reanalisar"), type="primary", key="ap_id"):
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
            if dec == "auto":
                cfg.elementos_forcados.pop(el, None)
            else:
                cfg.elementos_forcados[el] = dec == "confirmar"
            _rodar()
            st.rerun()
        amb = r["por_elemento"][el]["ambiguos"]
        if not amb.empty:
            with st.expander(_t("{n} linha(s) com mais de um candidato", n=amb["Simulado_nm"].nunique())):
                lam = st.selectbox(_t("Linha teórica"), sorted(amb["Simulado_nm"].unique()),
                                   format_func=lambda v: f"{v:.3f} nm")
                g = amb[amb["Simulado_nm"] == lam]
                escolhido = corr.loc[np.isclose(corr["Simulado_nm"], lam), "Experimental_nm"]
                g = g.assign(Escolhido=g["Experimental_nm"].isin(escolhido.to_numpy()))
                _grafico(plots.figura_inspecao(r["medias"], g, lam, float(g["Intensidade_Sim"].iloc[0])))
                if "Pontuacao" in g:
                    st.caption(_t("S_pos: posição corrigida pelo deslocamento do elemento; S_int: intensidade "
                                  "medida ÷ esperada (fator 3 = 1σ); S_larg: largura ÷ típica (fator 2 = 1σ); "
                                  "S_snr: sinal/ruído. Pontuação = média geométrica ponderada."))
                vis = [c for c in ["Candidato", "Escolhido", "Experimental_nm", "Delta_nm", "Erro_Absoluto",
                                   "Intensidade_Exp", "FWHM_Exp", "SNR_Exp", "S_pos", "S_int", "S_larg", "S_snr",
                                   "Pontuacao"] if c in g]
                st.dataframe(_df(g[vis]), hide_index=True)

# --------------------------------------------------------------------------
# Dúvidas
# --------------------------------------------------------------------------
with abas[5]:
    st.header(_t("Picos com dúvida"))
    st.caption(_t("Linhas atribuídas que merecem confirmação: ambíguas, compartilhadas com outro elemento, "
                  "com suspeita de autoabsorção, com deslocamento alto ou de elemento com confiança baixa."))
    if r is None:
        st.info(_t("Rode a análise primeiro."))
    elif r["duvidas"].empty:
        st.success(_t("Nenhum pico duvidoso nesta análise."))
    else:
        dv = r["duvidas"].copy()
        so_pend = st.checkbox(_t("Mostrar só os pendentes"), True)
        if so_pend:
            dv = dv[dv["Decisao"] == "pendente"]
        if dv.empty:
            st.success(_t("Todas as dúvidas já foram decididas."))
        else:
            editada = st.data_editor(
                dv, hide_index=True, width="stretch", key="ed_duvidas",
                disabled=[c for c in dv.columns if c != "Decisao"],
                column_config={"Decisao": st.column_config.SelectboxColumn(
                    _t("Decisão"), options=["pendente", "confirmado", "rejeitado"], required=True)})
            if st.button(_t("Aplicar decisões e reanalisar"), type="primary"):
                for _, row in editada.iterrows():
                    if row["Decisao"] != "pendente":
                        cfg.revisao.setdefault(row["Elemento"], {})[round(float(row["Simulado_nm"]), 6)] = row["Decisao"]
                _rodar()
                st.rerun()
            st.subheader(_t("Inspecionar"))
            i = st.selectbox(_t("Linha"), range(len(dv)),
                             format_func=lambda j: f"{dv.iloc[j]['Elemento']} {dv.iloc[j]['Simulado_nm']:.3f} nm "
                                                   f"({dv.iloc[j]['Motivos']})")
            row = dv.iloc[i]
            cal = r["calibracao"]
            m = r["medias"].copy()
            if cal is not None and cal.valida:
                m["Wavelength"] = m["Wavelength"] - cal.deslocamento(m["Wavelength"])
            cand = pd.DataFrame([{"Experimental_nm": row["Experimental_nm"],
                                  "Intensidade_Exp": row["Intensidade_Exp"]}]).dropna()
            _grafico(plots.figura_inspecao(m, cand, float(row["Simulado_nm"]),
                                                  float(row["Intensidade_Sim"]) if pd.notna(row["Intensidade_Sim"]) else 1.0))

# --------------------------------------------------------------------------
# Calibração e perfil do aparelho
# --------------------------------------------------------------------------
with abas[6]:
    st.header(_t("Autocalibração da amostra"))
    st.caption(_t("Estimada das linhas dos elementos presentes na 1ª passada (CF-LIBS: sem curva externa). "
                  "Corrige o deslocamento de λ, adapta a tolerância (≈ 4σ_λ) e a temperatura da simulação."))
    cal = r["calibracao"] if r is not None else None
    if r is None:
        st.info(_t("Rode a análise primeiro."))
    elif cal is None:
        st.info(_t("Autocalibração desligada (aba Amostra)."))
    else:
        if not cal.valida:
            st.warning(_t("Calibração não aplicada: {obs}", obs=cal.observacao))
        c = st.columns(5)
        c[0].metric(_t("Δλ em λ_c (nm)"), f"{cal.a_nm:+.4f}")
        c[1].metric(_t("σ_λ (nm)"), f"{cal.sigma_nm:.4f}")
        c[2].metric(_t("Tolerância usada (nm)"), f"{r['tolerancia_usada']:.3f}")
        c[3].metric(_t("FWHM instrumental (nm)"), f"{cal.fwhm_instrumental_nm:.4f}")
        c[4].metric(_t("T (eV)"), f"{cal.T_eV:.3f} ± {cal.sigma_T_eV:.3f}" if np.isfinite(cal.T_eV) else "—")
        dif = float(atomic.ar_para_vacuo(cal.lambda_c_nm) - cal.lambda_c_nm)
        if cal.valida and abs(abs(cal.a_nm) - dif) < 0.3 * dif:
            st.warning(_t("O deslocamento ({a:+.3f} nm) é parecido com a diferença ar-vácuo em λ_c ({d:.3f} nm): "
                          "confira o **meio do espectro** na aba Amostra.", a=cal.a_nm, d=dif))
        _grafico(plots.figura_calibracao(cal), width="stretch")
        if cal.boltzmann is not None:
            _grafico(plots.figura_boltzmann(cal.boltzmann), width="stretch")
        st.dataframe(_tabela_valores(cal.como_tabela()), hide_index=True, width="stretch")
        if cal.pontos is not None:
            with st.expander(_t("Linhas de referência")):
                st.dataframe(_df(cal.pontos), width="stretch")
        with st.expander(_t("Comparar com a 1ª passada (sem calibração)")):
            st.dataframe(_df(r["resumo_passada1"][["Elemento", "presente", "k_completo", "k_det_alias", "k_det"]]),
                         hide_index=True)

    # ---- perfil do aparelho ----------------------------------------------
    st.divider()
    st.header(_t("Perfil do aparelho (margem de erro de λ)"))
    st.caption(_t("Cada espectrômetro tem um erro próprio em relação ao NIST: um deslocamento Δλ(λ) que muda devagar "
                  "e uma dispersão σ. O perfil junta as autocalibrações de amostras de referência (cobre, lâmpada "
                  "Hg-Ar) e passa a corrigir a 1ª passada das amostras novas, com tolerância "
                  "max(k·√(σ_dentro² + σ_entre²), λ/2RP)."))
    perfil = PerfilInstrumento.de_dict(cfg.perfil_instrumento) if cfg.perfil_instrumento else None
    if perfil is not None:
        st.dataframe(_tabela_valores(perfil.como_tabela()), hide_index=True, width="stretch")
        if perfil.calibracoes:
            st.dataframe(_df(pd.DataFrame(perfil.calibracoes)), hide_index=True, width="stretch")
        if cal is not None and cal.valida and perfil.valido:
            dif_p = float(cal.deslocamento(perfil.lambda_c_nm) - perfil.deslocamento(perfil.lambda_c_nm))
            lim = 3 * perfil.sigma_total_nm()
            if abs(dif_p) > lim:
                st.warning(_t("Esta amostra está {d:+.3f} nm fora do perfil (limite ±{l:.3f} nm): o aparelho pode "
                              "ter mudado; considere adicionar uma nova referência.", d=dif_p, l=lim))
            else:
                st.success(_t("Esta amostra concorda com o perfil ({d:+.3f} nm; limite ±{l:.3f} nm).",
                              d=dif_p, l=lim))
    c = st.columns(3)
    nome_ap = c[0].text_input(_t("Nome do aparelho"), perfil.nome if perfil else "ARYELLE")
    k_sig = c[1].number_input(_t("k (desvios-padrão na tolerância)"), 1.0, 6.0,
                              float(perfil.k_sigma) if perfil else 3.0, 0.5)
    amostra_ref = c[2].text_input(_t("Amostra de referência"), ss.amostra_info.get("nome") or "")
    pode = cal is not None and cal.valida
    c = st.columns(3)
    if c[0].button(_t("Criar perfil com esta amostra"), disabled=not pode):
        pf = PerfilInstrumento(nome=nome_ap, meio=cfg.meio_espectro, k_sigma=k_sig)
        pf.adicionar(cal, amostra_ref)
        cfg.perfil_instrumento = pf.para_dict()
        st.rerun()
    if c[1].button(_t("Adicionar esta amostra ao perfil"), disabled=not (pode and perfil is not None)):
        perfil.nome, perfil.k_sigma = nome_ap, k_sig
        perfil.adicionar(cal, amostra_ref)
        cfg.perfil_instrumento = perfil.para_dict()
        st.rerun()
    if perfil is not None:
        c[2].download_button(_t("Baixar perfil (.json)"),
                             json.dumps(perfil.para_dict(), indent=2, ensure_ascii=False),
                             file_name=f"perfil_{perfil.nome}.json", mime="application/json")
    if not pode:
        st.caption(_t("Para criar ou ampliar o perfil, rode uma amostra de referência com a autocalibração "
                      "válida."))

    # ---- resposta espectral ------------------------------------------------
    st.divider()
    st.header(_t("Resposta espectral (eficiência por λ)"))
    st.caption(_t("Meça uma lâmpada de irradiância calibrada (deutério no UV, tungstênio-halogênio no visível) "
                  "com a mesma fibra e geometria. ε(λ) = (lâmpada − escuro) / (t_int · irradiância certificada); "
                  "a análise de plasma divide as áreas por ε(λ) antes do gráfico de Boltzmann."))
    if perfil is None:
        st.info(_t("Crie o perfil do aparelho primeiro: a resposta fica guardada nele."))
    else:
        rp = perfil.obter_resposta()
        if rp is not None:
            st.success(_t("Resposta no perfil: {a:.0f}–{b:.0f} nm ({fonte}).", a=rp.faixa_nm[0],
                          b=rp.faixa_nm[1], fonte=rp.fonte or "—"))
            _grafico(plots.figura_resposta(rp), width="stretch")
        c = st.columns(3)
        f_med = c[0].file_uploader(_t("Espectro da lâmpada medido (2 colunas: λ, contagens)"),
                                   type=["csv", "txt", "tsv", "dat"], key="up_lampada")
        f_cert = c[1].file_uploader(_t("Certificado da lâmpada (2 colunas: λ, irradiância)"),
                                    type=["csv", "txt", "tsv", "dat"], key="up_certificado")
        f_esc = c[2].file_uploader(_t("Escuro (opcional, 2 colunas)"), type=["csv", "txt", "tsv", "dat"],
                                   key="up_escuro")
        c = st.columns(3)
        t_int = c[0].number_input(_t("Tempo de integração (s)"), 1e-6, 1e4, 1.0, format="%.4g")
        suav = c[1].number_input(_t("Suavização (nm)"), 0.0, 50.0, 2.0, 0.5)
        fonte_l = c[2].text_input(_t("Lâmpada e certificado"), "")
        c = st.columns(2)
        if c[0].button(_t("Calcular e guardar no perfil"), disabled=not (f_med and f_cert)):
            try:
                med = resp_mod.ler_tabela_dois_campos(f_med, ("Wavelength", "Intensidade"))
                cert = resp_mod.ler_tabela_dois_campos(f_cert)
                esc = resp_mod.ler_tabela_dois_campos(f_esc, ("Wavelength", "Intensidade")) if f_esc else None
                nova = resp_mod.resposta_por_lampada(med, cert, esc, t_int, suav, fonte_l)
                perfil.definir_resposta(nova)
                cfg.perfil_instrumento = perfil.para_dict()
                st.rerun()
            except Exception as erro:  # noqa: BLE001
                st.error(_t("Não foi possível calcular a resposta: {e}", e=erro))
        if rp is not None and c[1].button(_t("Remover resposta do perfil")):
            perfil.definir_resposta(None)
            cfg.perfil_instrumento = perfil.para_dict()
            st.rerun()

# --------------------------------------------------------------------------
# Plasma (Fase B)
# --------------------------------------------------------------------------
with abas[7]:
    st.header(_t("Plasma: temperatura, densidade eletrônica, LTE e composição"))
    st.caption(_t("Boltzmann/Saha-Boltzmann com as linhas do NIST dos elementos presentes, n_e por alargamento "
                  "Stark, critérios de LTE (McWhirter; tempo de relaxação e difusão de Cristoforetti et al., "
                  "2010) e composição normalizada (Ciucci et al., 1999)."))
    if r is None:
        st.info(_t("Rode a análise primeiro."))
    else:
        presentes = r["resumo"].loc[r["resumo"]["presente"], "Elemento"].tolist() if not r["resumo"].empty else []
        els_p = st.multiselect(_t("Elementos do plasma"), presentes, presentes, key="plasma_elementos")
        c = st.columns(3)
        modo_ne = c[0].radio(_t("Densidade eletrônica"), ["stark", "fixa"],
                             format_func=lambda m: _t({"stark": "Tabela de Stark", "fixa": "Valor fixo"}[m]),
                             key="plasma_modo_ne")
        ne_fixa = c[1].number_input(_t("n_e fixa (cm⁻³)"), 1e13, 1e20, 1e17, format="%.3e",
                                    disabled=modo_ne != "fixa")
        f_stark = c[2].file_uploader(_t("Tabela de Stark preenchida (CSV)"), type=["csv"], key="up_stark")
        st.download_button(_t("Baixar modelo da tabela de Stark (.csv)"),
                           (Path(stark_mod.__file__).parent / "data" / "stark.csv").read_bytes(),
                           file_name="stark_modelo.csv", mime="text/csv")
        c = st.columns(3)
        cal = r["calibracao"]
        fw_ini = float(cal.fwhm_instrumental_nm) if cal is not None and np.isfinite(cal.fwhm_instrumental_nm) else 0.0
        fw_inst = c[0].number_input(_t("FWHM instrumental (nm)"), 0.0, 1.0, fw_ini, 0.001, format="%.4f")
        atraso = c[1].number_input(_t("Atraso de aquisição (µs)"), 0.0, 1000.0, 0.5, 0.1)
        tam = c[2].number_input(_t("Tamanho do plasma (mm)"), 0.01, 100.0, 1.0, 0.1)
        perfil_p = PerfilInstrumento.de_dict(cfg.perfil_instrumento) if cfg.perfil_instrumento else None
        rp = perfil_p.obter_resposta() if perfil_p is not None else None
        st.caption(_t("Resposta espectral: {s}.", s=_t("usando a do perfil") if rp is not None
                      else _t("não corrigida (meça uma lâmpada na aba Calibração)")))
        if st.button(_t("Calcular plasma"), type="primary", disabled=not els_p):
            try:
                tab = None
                if modo_ne == "stark":
                    tab = stark_mod.carregar_tabela_stark(pd.read_csv(f_stark, comment="#")) if f_stark \
                        else stark_mod.carregar_tabela_stark()
                with st.spinner(_t("Calculando...")):
                    ss.plasma = pipeline.analisar_plasma(
                        r["picos"], els_p, ne_cm3=ne_fixa if modo_ne == "fixa" else None,
                        fwhm_instrumental_nm=fw_inst, resposta=rp, tabela_stark=tab,
                        atraso_s=atraso * 1e-6 if atraso > 0 else None, escala_comprimento_mm=tam)
            except Exception as erro:  # noqa: BLE001
                ss.plasma = None
                st.error(_t("Não foi possível calcular o plasma: {e}", e=erro))
        pr = ss.get("plasma")
        if pr:
            b = pr["boltzmann"]
            c = st.columns(4)
            c[0].metric(_t("T (eV)"), f"{b.T_eV:.3f} ± {b.sigma_T_eV:.3f}")
            c[1].metric("T (K)", f"{b.T_K:,.0f}")
            c[2].metric(_t("n_e (cm⁻³)"), f"{pr['ne_cm3']:.2e}")
            c[3].metric("R²", f"{b.r2:.3f}")
            _grafico(plots.figura_boltzmann(b), width="stretch", key="graf_boltzmann_plasma")
            st.subheader(_t("Critérios de LTE"))
            m = pr["mcwhirter"]
            (st.success if m["passa"] else st.error)(
                _t("McWhirter: n_e = {ne:.2e} cm⁻³, mínimo {mn:.2e} cm⁻³.", ne=m["ne"], mn=m["ne_minimo"]))
            if not pr["lte"].empty:
                st.dataframe(_df(pr["lte"]), hide_index=True, width="stretch")
                st.caption(_t("Temporal: τ_rel / atraso ≤ 0,1. Espacial: λ_difusão / tamanho do plasma ≤ 0,1. "
                              "São estimativas de ordem de grandeza (⟨g⟩ = 0,2)."))
            if not pr["ne_por_linha"].empty:
                st.subheader(_t("n_e por linha"))
                st.dataframe(_df(pr["ne_por_linha"]), hide_index=True, width="stretch")
            st.subheader(_t("Composição"))
            st.dataframe(_df(pr["composicao"]), hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Exportar
# --------------------------------------------------------------------------
with abas[8]:
    st.header(_t("Exportar"))
    if r is None:
        st.info(_t("Rode a análise primeiro."))
    else:
        nome = ss.amostra_info.get("nome") or Path(ss.entrada).stem or "amostra"
        pasta = st.text_input(_t("Pasta de saída"), str(Path(ss.entrada).parent / "resultados" / nome)
                              if ss.entrada else f"resultados/{nome}")
        if st.button(_t("Gravar todos os CSVs, a configuração e os gráficos nessa pasta"), type="primary"):
            with st.spinner(_t("Gravando...")):
                pipeline.analisar(None, ss.elementos, saida=pasta, cfg=cfg, ignorar_falhas=True,
                                  medias=r["medias"], configuracoes=r["configuracoes"])
                out = Path(pasta)
                (out / "amostra.json").write_text(json.dumps(ss.amostra_info, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
                plots.figura_identificacao(r["medias"], r["resumo"], r["por_elemento"], r["duvidas"],
                                           calibracao=r["calibracao"]).write_html(out / "identificacao.html")
                if r["calibracao"] is not None:
                    plots.figura_calibracao(r["calibracao"]).write_html(out / "calibracao.html")
            st.success(_t("Gravado em {pasta}", pasta=pasta))
        buf = _io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for nome_arq, df in [("resumo_kdet.csv", r["resumo"]), ("picos.csv", r["picos"]),
                                 ("banco_picos_identificados.csv", r["banco"]),
                                 ("picos_duvidosos.csv", r["duvidas"])]:
                z.writestr(nome_arq, df.to_csv(index=False))
            if r["calibracao"] is not None:
                z.writestr("calibracao.csv", r["calibracao"].como_tabela().to_csv(index=False))
            z.writestr("configuracao.json", json.dumps(cfg.para_dict(), indent=2, ensure_ascii=False))
        st.download_button(_t("Baixar resultados principais (.zip)"), buf.getvalue(), file_name=f"{nome}_cflibs.zip")
