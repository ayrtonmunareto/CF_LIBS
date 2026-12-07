"""Leitura de espectros .esf (espectrômetro echelle ARYELLE / LTB) e médias.

Corresponde à etapa "Pré processamento" do notebook ``CF-LIBS_pipeline_limpo``
(função ``processar_espectros_v3``). Diferenças em relação ao notebook:

* o cabeçalho é lido até ``[data section]`` em vez de ``skiprows=40`` fixo,
  e as configurações de aquisição (atraso, largura de porta, ganho do ICCD,
  data...) são devolvidas como metadados;
* a média é feita com ``DataFrame.mean(axis=1)``; o ``groupby(axis=1)`` do
  notebook não existe mais no pandas 3;
* aceita tanto um ``.rar`` (via :mod:`rarfile`) quanto uma pasta já extraída.

Formato .esf
------------
Cabeçalho ``chave=valor`` terminado por ``[data section]``; cada linha de dados
tem ``comprimento_de_onda;pixel;intensidade;ordem_de_difração``. Os comprimentos
de onda das ordens echelle vizinhas se sobrepõem, por isso o mesmo intervalo
espectral aparece em mais de uma ordem.
"""
from __future__ import annotations

import io as _io
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

__all__ = [
    "ler_esf",
    "ler_conjunto",
    "media_espectros",
    "resumo_configuracoes",
    "processar_espectros",
]

# Chaves do cabeçalho que são numéricas (o resto fica como texto).
_CHAVES_NUMERICAS = {
    "Number of averaged spectra", "exposure time", "Laser frequency",
    "pixel clock time", "VSSpeed", "HSSpeed", "PreAmpGain", "ADCBitDepth",
    "delay time", "Laser qswitch delay", "ICCD gate width", "ICCD gain",
    "ICCD gate mode", "vertical binning", "horizontal binning", "pixel size",
    "number of datapoints", "Raman exitation wavelength",
}


def _parse_esf(texto: str, nome: str = "") -> tuple[dict, pd.DataFrame]:
    linhas = texto.splitlines()
    meta: dict = {"arquivo": nome}
    inicio = None
    for i, linha in enumerate(linhas):
        s = linha.strip()
        if s.lower() == "[data section]":
            inicio = i + 1
            break
        if "=" in s:
            chave, valor = s.split("=", 1)
            chave, valor = chave.strip(), valor.strip()
            if chave in _CHAVES_NUMERICAS:
                try:
                    valor = float(valor.replace(",", "."))
                except ValueError:
                    pass
            meta.setdefault(chave, valor)
    if inicio is None:
        raise ValueError(f"{nome}: marcador '[data section]' não encontrado")
    dados = pd.read_csv(
        _io.StringIO("\n".join(linhas[inicio:])),
        sep=";",
        header=None,
        names=["Wavelength", "Pixel", "Intensidade", "Ordem"],
    ).dropna(subset=["Wavelength", "Intensidade"])
    return meta, dados


def ler_esf(fonte, nome: str | None = None) -> tuple[dict, pd.DataFrame]:
    """Lê um arquivo .esf.

    Parameters
    ----------
    fonte : str, Path ou objeto com ``read()``
        Caminho do arquivo ou arquivo aberto (bytes ou texto).
    nome : str, optional
        Nome usado nas mensagens e nos metadados.

    Returns
    -------
    meta : dict
        Configurações do cabeçalho (ex.: ``'delay time'`` em ns,
        ``'ICCD gate width'`` em ns, ``'ICCD gain'``, ``'date of measurement'``).
    dados : pandas.DataFrame
        Colunas ``Wavelength`` (nm), ``Pixel``, ``Intensidade`` e ``Ordem``.
    """
    if hasattr(fonte, "read"):
        bruto = fonte.read()
        nome = nome or getattr(fonte, "name", "")
    else:
        nome = nome or str(fonte)
        bruto = Path(fonte).read_bytes()
    texto = bruto.decode("latin-1") if isinstance(bruto, bytes) else bruto
    return _parse_esf(texto, nome)


def _iterar_esf(caminho) -> Iterable[tuple[str, str, bytes]]:
    """Gera (amostra, nome_arquivo, conteúdo) para cada .esf do .rar ou da pasta."""
    caminho = Path(caminho)
    if caminho.is_dir():
        for p in sorted(caminho.rglob("*.esf")):
            amostra = p.parent.name if p.parent != caminho else "Raiz"
            yield amostra, p.stem, p.read_bytes()
        return
    if caminho.suffix.lower() == ".esf":
        yield "Raiz", caminho.stem, caminho.read_bytes()
        return
    try:
        yield from _iterar_rar(caminho)
    except Exception as erro:  # rarfile ausente, sem backend ou backend bsdtar falho
        import shutil
        import subprocess
        import tempfile

        comandos = [("unrar", ["x", "-o+", "-inul"]), ("unar", ["-q", "-f", "-o"]),
                    ("bsdtar", ["-xf"]), ("7z", ["x", "-y"])]
        for nome, args in comandos:
            exe = shutil.which(nome)
            if not exe:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                if nome == "unrar":
                    cmd = [exe, *args, str(caminho), tmp + os.sep]
                elif nome == "unar":
                    cmd = [exe, *args, tmp, str(caminho)]
                elif nome == "bsdtar":
                    cmd = [exe, *args, str(caminho), "-C", tmp]
                else:
                    cmd = [exe, *args, f"-o{tmp}", str(caminho)]
                if subprocess.run(cmd, capture_output=True).returncode == 0:
                    yield from _iterar_esf(tmp)
                    return
        raise RuntimeError(
            f"Não foi possível abrir {caminho}: instale 'unrar' (ou 'unar'/'bsdtar') "
            "ou extraia o .rar e passe a pasta."
        ) from erro


def _iterar_rar(caminho: Path):
    import rarfile

    itens = []
    with rarfile.RarFile(str(caminho)) as rf:
        for info in sorted(rf.infolist(), key=lambda i: i.filename):
            nome = info.filename.replace("\\", "/")
            if info.is_dir() or not nome.lower().endswith(".esf"):
                continue
            partes = nome.split("/")
            amostra = partes[-2] if len(partes) > 1 else "Raiz"
            itens.append((amostra, os.path.splitext(partes[-1])[0], rf.read(info)))
    # Lê tudo antes de devolver: se algum arquivo falhar, nada foi entregue
    # e o caminho alternativo (extração por linha de comando) assume.
    yield from itens


def ler_conjunto(caminho) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê todos os .esf de um .rar, de uma pasta ou um único .esf.

    Parameters
    ----------
    caminho : str or Path
        ``.rar`` (precisa de ``unrar``, ``unar`` ou ``bsdtar`` instalado),
        pasta com subpastas de amostras, ou arquivo ``.esf``.

    Returns
    -------
    individuais : pandas.DataFrame
        ``Wavelength`` + uma coluna por arquivo, nomeada ``<amostra>_<arquivo>``
        (mesmo formato de ``individuais.csv`` do notebook).
    configuracoes : pandas.DataFrame
        Uma linha por arquivo com os metadados do cabeçalho.
    """
    series, metas = [], []
    for amostra, nome, conteudo in _iterar_esf(caminho):
        id_coluna = f"{amostra}_{nome}"
        meta, dados = _parse_esf(conteudo.decode("latin-1"), id_coluna)
        meta["amostra"] = amostra
        s = dados.set_index("Wavelength")["Intensidade"]
        s = s[~s.index.duplicated(keep="first")]
        s.name = id_coluna
        series.append(s)
        metas.append(meta)
    if not series:
        raise FileNotFoundError(f"Nenhum arquivo .esf encontrado em {caminho}")
    individuais = pd.concat(series, axis=1).sort_index()
    individuais.index.name = "Wavelength"
    return individuais.reset_index(), pd.DataFrame(metas)


def media_espectros(individuais: pd.DataFrame, por_amostra: bool = False) -> pd.DataFrame:
    """Média dos espectros individuais (``medias.csv``).

    Parameters
    ----------
    individuais : pandas.DataFrame
        Saída de :func:`ler_conjunto`.
    por_amostra : bool, default False
        Se ``False`` (comportamento do notebook), faz uma única média de todas as
        colunas, na coluna ``Intensidade``. Se ``True``, uma coluna por amostra
        (prefixo antes do último ``_``).

    Returns
    -------
    pandas.DataFrame
        ``Wavelength`` + ``Intensidade`` (ou uma coluna por amostra).
    """
    df = individuais.set_index("Wavelength")
    if por_amostra:
        grupos = [c.rsplit("_", 2)[0] for c in df.columns]
        medias = df.T.groupby(grupos).mean().T
    else:
        medias = df.mean(axis=1, skipna=True).to_frame("Intensidade")
    return medias.sort_index().reset_index()


def resumo_configuracoes(configuracoes: pd.DataFrame) -> pd.DataFrame:
    """Resume as configurações de aquisição de um conjunto de arquivos.

    Para cada parâmetro relevante devolve o valor (ou a faixa, se variar entre
    os arquivos). Os tempos do ICCD (``delay time``, ``ICCD gate width``)
    são gravados sem unidade; o SDK da Andor usa picossegundos, então eles são
    convertidos de ps para µs. **Confirmar a unidade com o laboratório.**

    Parameters
    ----------
    configuracoes : pandas.DataFrame
        Segunda saída de :func:`ler_conjunto`.

    Returns
    -------
    pandas.DataFrame
        Colunas ``Parametro``, ``Valor`` e ``Unidade``.
    """
    campos = [
        ("spectrometer name", "Espectrômetro", "", 1),
        ("detector type", "Detector", "", 1),
        ("is ICCD", "ICCD", "", 1),
        ("delay time", "Atraso do ICCD (delay time)", "µs (assumindo ps no arquivo)", 1e-6),
        ("ICCD gate width", "Largura da porta (gate width)", "µs (assumindo ps no arquivo)", 1e-6),
        ("ICCD gain", "Ganho do ICCD", "", 1),
        ("ICCD gate mode", "Modo da porta", "", 1),
        ("exposure time", "Tempo de exposição", "ms", 1),
        ("Laser frequency", "Frequência do laser", "Hz", 1),
        ("Number of averaged spectra", "Espectros acumulados por arquivo", "", 1),
        ("ADCBitDepth", "Profundidade do ADC", "bits", 1),
        ("number of datapoints", "Pontos por espectro", "", 1),
        ("date of measurement", "Data da medida", "", 1),
    ]
    linhas = []
    for chave, rotulo, unidade, fator in campos:
        if chave not in configuracoes:
            continue
        col = configuracoes[chave].dropna()
        if col.empty:
            continue
        if pd.api.types.is_numeric_dtype(col):
            col = col * fator
            vmin, vmax = col.min(), col.max()
            valor = f"{vmin:g}" if np.isclose(vmin, vmax) else f"{vmin:g} a {vmax:g}"
        else:
            unicos = sorted(set(map(str, col)))
            valor = ", ".join(unicos)
        linhas.append({"Parametro": rotulo, "Valor": valor, "Unidade": unidade})
    if "time of measurement" in configuracoes:
        t = configuracoes["time of measurement"].dropna().astype(str)
        if not t.empty:
            linhas.append({"Parametro": "Horário (primeiro a último)",
                           "Valor": f"{t.min()} a {t.max()}", "Unidade": ""})
    linhas.append({"Parametro": "Arquivos lidos", "Valor": str(len(configuracoes)),
                   "Unidade": ""})
    return pd.DataFrame(linhas)


def processar_espectros(caminho) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Equivalente a ``processar_espectros_v3`` do notebook, com metadados.

    Returns
    -------
    individuais, medias, configuracoes : pandas.DataFrame
    """
    individuais, configuracoes = ler_conjunto(caminho)
    return individuais, media_espectros(individuais), configuracoes


def nome_amostra_da_pasta(nome: str) -> dict:
    """Extrai o atraso entre pulsos de nomes de pasta como ``'t 0,5 us'``.

    Returns
    -------
    dict
        ``{'interpulso_us': float}`` quando reconhecido, senão ``{}``.
    """
    m = re.search(r"t\s*([\d.,]+)\s*us", nome, re.I)
    return {"interpulso_us": float(m.group(1).replace(",", "."))} if m else {}
