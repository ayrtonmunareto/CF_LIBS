# Como rodar o cflibs no seu computador

Funciona em Windows, Linux e macOS. Leva uns 10 minutos na primeira vez.

## Jeito mais fácil no Windows: arquivos .bat

1. Instale o Python (python.org, marque **"Add python.exe to PATH"**) e baixe o projeto
   (Git ou *Code → Download ZIP*, depois extraia).
2. Dê dois cliques em **`instalar.bat`** (de dentro da pasta `windows/` do projeto ou de qualquer outra pasta: se ele não achar o projeto ao lado, baixa o CF_LIBS do GitHub para `C:\Users\<você>\CF_LIBS`). Ele cria o ambiente,
   instala tudo e roda os testes. Só precisa fazer isso uma vez.
3. Para usar a **interface gráfica**, dê dois cliques em **`abrir_interface.bat`**. O
   navegador abre o cflibs; na barra lateral, clique em **📁 Pasta** ou **🗜️ Arquivo**
   para escolher os dados (ou cole o caminho, ou arraste os arquivos para a área de envio),
   escolha os elementos ou a triagem automática e clique em **Rodar / atualizar análise**.
   Também dá para arrastar o `.rar` ou a pasta sobre o `.bat`.
   Se você já tinha instalado a versão anterior, rode **`atualizar.bat`** uma vez: ele
   baixa o código novo e instala o Streamlit.
4. Para a triagem sem interface, **arraste o `.rar`** (ou a pasta com os `.esf`) **sobre
   `rodar_triagem.bat`**, ou dê dois cliques nele e cole o caminho. Ele pergunta quais
   elementos testar (Enter = lista padrão de 21), roda a triagem, gera os gráficos HTML
   do elemento mais provável e abre a pasta `resultados\<nome do arquivo>`.

5. Para pegar uma versão nova do código, dê dois cliques em **`atualizar.bat`** (mantém o ambiente e os resultados).

Os passos abaixo fazem o mesmo pela linha de comando.

## 1. Instale o que é preciso (uma vez só)

| Programa | Onde baixar | Observação |
|---|---|---|
| Python 3.10 ou mais novo | https://www.python.org/downloads/ | No Windows, marque **"Add python.exe to PATH"** na primeira tela do instalador |
| Git | https://git-scm.com/downloads | Opcional: dá para baixar o ZIP do GitHub (botão *Code → Download ZIP*) |
| 7-Zip ou WinRAR (Windows 10) | https://www.7-zip.org/ | Só para ler `.rar` direto. O cflibs acha o 7-Zip e o WinRAR na pasta padrão de instalação; no Windows 11 o `tar` do sistema costuma bastar. Sem ele, extraia o `.rar` (clique direito → Extrair) e passe a pasta no lugar do arquivo |

No Linux: `sudo apt install python3-venv git unrar` (ou `unar`).
No macOS: `brew install python git unar`.

## 2. Baixe o projeto e crie um ambiente

Abra o **Prompt de Comando** (Windows) ou o **Terminal** (Linux/macOS):

```bash
git clone https://github.com/ayrtonmunareto/CF_LIBS.git
cd CF_LIBS
python -m venv .venv
```

Ative o ambiente (repita isso sempre que abrir um terminal novo):

```bash
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
```

Instale o pacote com o simLIBS e as ferramentas de teste:

```bash
pip install -e ".[sim,dev]"
```

## 3. Confira se está tudo certo

```bash
pytest
```

Deve terminar com algo como `47 passed`. Para o teste com os dados reais, defina
o caminho do arquivo antes (senão ele é só pulado):

```bash
set CFLIBS_DADOS_COBRE=C:\dados\Cobre_amostra.rar        # Windows
export CFLIBS_DADOS_COBRE=~/dados/Cobre_amostra.rar      # Linux / macOS
```

## 4. Use

```bash
# interface gráfica (abre no navegador)
cflibs interface
cflibs interface C:\dados\Cobre_amostra.rar

# configurações de aquisição gravadas nos .esf
cflibs configuracoes C:\dados\Cobre_amostra.rar

# triagem automática: testa ~20 elementos e diz quais estão presentes
cflibs triagem C:\dados\Cobre_amostra.rar -o resultados

# só alguns elementos
cflibs triagem C:\dados\Cobre_amostra.rar -c Cu Fe Ca Na Al -o resultados

# análise de um elemento, com gráficos HTML
cflibs analisar C:\dados\Cobre_amostra.rar -e Cu --html -o resultados

# opções novas: meio do espectro, critério, sem autocalibração, configuração salva
cflibs analisar C:\dados\Cobre_amostra.rar -e Cu --meio vacuo --criterio alias
cflibs triagem C:\dados\Cobre_amostra.rar --config resultados\configuracao.json

# Fase B: temperatura, McWhirter e composição
cflibs plasma resultados\picos.csv -e Cu --ne 1e17 -o resultados
```

Se o comando `cflibs` não for encontrado, use `python -m cflibs ...` no lugar.

Os resultados (CSVs e, com `--html`, gráficos interativos) ficam na pasta indicada em `-o`.
Abra os `.csv` no Excel e os `.html` no navegador.

## 5. Internet e o cache do NIST

A triagem precisa do espectro teórico de cada elemento. Ele vem do simLIBS ou do NIST
ASD, então **a primeira rodada precisa de internet**. As linhas e níveis do NIST ficam
guardados em `~/.cache/cflibs` (no Windows, `C:\Users\<você>\.cache\cflibs`) e, a partir
daí, a triagem também funciona offline. Elementos sem dados aparecem em
`elementos_nao_testados.csv` em vez de interromper a análise.

## 6. Jupyter (opcional)

```bash
pip install jupyterlab
jupyter lab notebooks/exemplo_cflibs.ipynb
```

O notebook mostra cada etapa com os gráficos Plotly do notebook original.
