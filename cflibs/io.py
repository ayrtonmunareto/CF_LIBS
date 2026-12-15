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
        import subprocess
        import tempfile

        for nome, exe in _extratores():
            with tempfile.TemporaryDirectory() as tmp:
                if nome == "unrar":
                    cmd = [exe, "x", "-o+", "-inul", str(caminho), tmp + os.sep]
                elif nome == "unar":
                    cmd = [exe, "-q", "-f", "-o", tmp, str(caminho)]
                elif nome == "tar":
                    cmd = [exe, "-xf", str(caminho), "-C", tmp]
                else:  # 7z
                    cmd = [exe, "x", "-y", f"-o{tmp}", str(caminho)]
                try:
                    ok = subprocess.run(cmd, capture_output=True).returncode == 0
                except OSError:
                    ok = False
                if ok and any(Path(tmp).rglob("*.esf")):
                    yield from _iterar_esf(tmp)
                    return
        raise RuntimeError(
            f"Não foi possível abrir {caminho}: nenhum extrator de .rar funcionou. "
            "Instale o 7-Zip (https://www.7-zip.org) ou o WinRAR, ou extraia o .rar "
            "(clique direito > Extrair) e passe a pasta no lugar do arquivo."
        ) from erro


def _extratores() -> list[tuple[str, str]]:
    """Extratores de .rar disponíveis: PATH e locais de instalação comuns no Windows.

    No Windows 11 o ``tar.exe`` do sistema (libarchive) já extrai .rar; no
    Windows 10 ele não suporta RAR, e entram o 7-Zip ou o WinRAR.
    """
    import shutil

    achados = []
    for nome, exes in [("unrar", ["unrar", "UnRAR"]), ("unar", ["unar"]),
                       ("7z", ["7z", "7za"]), ("tar", ["bsdtar", "tar"])]:
        for e in exes:
            caminho = shutil.which(e)
            if caminho:
                achados.append((nome, caminho))
                break
    if os.name == "nt":
        for base in filter(None, [os.environ.get("ProgramFiles"),
                                  os.environ.get("ProgramFiles(x86)"),
                                  os.environ.get("ProgramW6432")]):
            for nome, rel in [("unrar", r"WinRAR\UnRAR.exe"), ("7z", r"7-Zip\7z.exe")]:
                p = Path(base) / rel
                if p.exists() and (nome, str(p)) not in achados:
                    achados.append((nome, str(p)))
        tar_sis = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
        if tar_sis.exists() and not any(n == "tar" for n, _ in achados):
            achados.append(("tar", str(tar_sis)))
    return achados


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


#: Extensões de espectros em texto (bases abertas: PDS, Zenodo...).
EXTENSOES_TEXTO = (".csv", ".txt", ".tsv", ".dat")


def ler_espectro_texto(fonte, nome: str | None = None) -> pd.DataFrame:
    """Lê um espectro em texto: 1ª coluna λ (nm), demais colunas intensidades.

    Aceita vírgula, ponto e vírgula, tabulação ou espaços como separador
    (com ``;`` ou tabulação, a vírgula é decimal). Linhas de cabeçalho e
    comentários (não numéricas) são ignoradas. Cada coluna de intensidade
    vira um espectro (ex.: vários tiros num arquivo do PDS ou do Zenodo).

    Returns
    -------
    pandas.DataFrame
        ``Wavelength`` + colunas ``<nome>_1``, ``<nome>_2``...
    """
    if isinstance(fonte, (bytes, bytearray)):
        texto = bytes(fonte).decode("utf-8", errors="replace")
    else:
        nome = nome or Path(fonte).stem
        texto = Path(fonte).read_bytes().decode("utf-8", errors="replace")
    nome = nome or "espectro"
    linhas = []
    for ln in texto.splitlines():
        if ";" in ln or "\t" in ln:
            ln = ln.replace(",", ".").replace(";", " ")
        else:
            ln = ln.replace(",", " ")
        partes = ln.split()
        try:
            valores = [float(x) for x in partes]
        except ValueError:
            continue
        if len(valores) >= 2:
            linhas.append(valores)
    if len(linhas) < 10:
        raise ValueError(f"{nome}: menos de 10 linhas numéricas com λ e intensidade.")
    n = min(len(v) for v in linhas)
    arr = np.array([v[:n] for v in linhas], float)
    df = pd.DataFrame(arr[:, 1:], columns=[f"{nome}_{i + 1}" for i in range(n - 1)])
    df.insert(0, "Wavelength", arr[:, 0])
    if df["Wavelength"].max() > 5000:   # em Å
        df["Wavelength"] /= 10.0
    return df.sort_values("Wavelength").drop_duplicates("Wavelength").reset_index(drop=True)


def _ler_conjunto_texto(caminho: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    arquivos = ([caminho] if caminho.is_file() else
                sorted(p for p in caminho.rglob("*") if p.suffix.lower() in EXTENSOES_TEXTO))
    blocos, metas = [], []
    for p in arquivos:
        try:
            d = ler_espectro_texto(p)
        except ValueError:
            continue
        amostra = p.parent.name if caminho.is_dir() and p.parent != caminho else p.stem
        blocos.append(d.set_index("Wavelength"))
        for c in d.columns[1:]:
            metas.append({"arquivo": c, "amostra": amostra, "formato": "texto",
                          "number of datapoints": len(d)})
    if not blocos:
        raise FileNotFoundError(f"Nenhum espectro .esf, .csv ou .txt encontrado em {caminho}")
    individuais = pd.concat(blocos, axis=1).sort_index()
    individuais = individuais.interpolate(method="index", limit_area="inside")
    individuais.index.name = "Wavelength"
    return individuais.reset_index(), pd.DataFrame(metas)


def ler_conjunto(caminho) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê todos os .esf de um .rar, de uma pasta ou um único .esf.

    Também aceita espectros em texto (``.csv``, ``.txt``: λ + intensidades,
    como nas bases abertas), em arquivo único ou numa pasta sem ``.esf``.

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
    caminho_p = Path(caminho)
    if caminho_p.suffix.lower() in EXTENSOES_TEXTO or (
            caminho_p.is_dir() and not any(caminho_p.rglob("*.esf"))
            and any(p.suffix.lower() in EXTENSOES_TEXTO for p in caminho_p.rglob("*"))):
        return _ler_conjunto_texto(caminho_p)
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
