"""Textos da interface em português (padrão) e inglês.

Os textos são escritos em português no código e traduzidos aqui por
dicionário: :func:`traduzir` devolve o próprio texto quando não há tradução,
então uma frase nova nunca quebra a interface, só aparece em português.
Campos entre chaves (``{n}``, ``{tol:.3f}``) são preenchidos depois da
tradução, com ``str.format``.

Os nomes das colunas dos CSVs **não** mudam com o idioma (os arquivos
continuam compatíveis); só os cabeçalhos exibidos são traduzidos por
:func:`traduzir_colunas`.
"""
from __future__ import annotations

import pandas as pd

__all__ = ["IDIOMAS", "traduzir", "traduzir_colunas", "traduzir_figura", "ROTULOS_MEIO",
           "ROTULOS_AMBIGUIDADE", "EN"]

IDIOMAS = {"pt": "Português", "en": "English"}

#: Rótulos (em português) das opções de meio do espectro.
ROTULOS_MEIO = {
    "ar": "ar — convenção NIST: vácuo < 200 nm, ar de 200 a 2000 nm",
    "misto": "misto — igual a 'ar' (vácuo < 200 nm, ar ≥ 200 nm)",
    "vacuo": "vácuo — espectro todo em vácuo",
}

#: Rótulos (em português) dos critérios de ambiguidade.
ROTULOS_AMBIGUIDADE = {
    "mais_proximo": "mais próximo",
    "mais_intenso": "mais intenso",
    "pontuacao": "pontuação (posição + intensidade + largura + SNR)",
}

EN = {
    # ---- barra lateral ----
    "1. Dados": "1. Data",
    "2. Elementos": "2. Elements",
    "3. Configuração": "3. Settings",
    "4. Perfil do aparelho": "4. Instrument profile",
    "📁 Pasta": "📁 Folder",
    "🗜️ Arquivo": "🗜️ File",
    "Pasta com os arquivos .esf": "Folder with the .esf files",
    "Arquivo .rar": ".rar file",
    "Caminho da pasta ou do .rar": "Path to the folder or .rar",
    "Pasta com arquivos .esf, ou um arquivo .rar com eles.": "Folder with .esf files, or a .rar file containing them.",
    "...ou envie os arquivos (.rar, .esf, .csv ou .txt)": "...or upload the files (.rar, .esf, .csv or .txt)",
    "Arquivos recebidos em {destino}": "Files received in {destino}",
    "Usando os arquivos enviados (o campo de caminho é ignorado enquanto houver envio).":
        "Using the uploaded files (the path field is ignored while there is an upload).",
    "Janela de seleção indisponível ({erro}). Cole o caminho ou use o envio de arquivos.":
        "File dialog unavailable ({erro}). Paste the path or upload the files.",
    "Modo": "Mode",
    "Escolher elementos": "Choose elements",
    "Triagem automática ({n} candidatos)": "Automatic screening ({n} candidates)",
    "Elementos": "Elements",
    "Carregar configuração (.json)": "Load settings (.json)",
    "Aplicar configuração carregada": "Apply loaded settings",
    "Configuração carregada.": "Settings loaded.",
    "Salvar configuração atual (.json)": "Save current settings (.json)",
    "Restaurar padrões": "Restore defaults",
    "Carregar perfil do aparelho (.json)": "Load instrument profile (.json)",
    "Usar este perfil": "Use this profile",
    "Perfil '{nome}' carregado.": "Profile '{nome}' loaded.",
    "Perfil inválido: {erro}": "Invalid profile: {erro}",
    "Em uso: **{nome}** ({n} calibração(ões)); Δλ = {a:+.4f} nm em {lc:.0f} nm; tolerância ≈ {tol:.3f} nm.":
        "In use: **{nome}** ({n} calibration(s)); Δλ = {a:+.4f} nm at {lc:.0f} nm; tolerance ≈ {tol:.3f} nm.",
    "Não usar perfil": "Stop using profile",
    "Nenhum perfil em uso: a 1ª passada usa a tolerância fixa. Crie um perfil na aba Calibração.":
        "No profile in use: the 1st pass uses the fixed tolerance. Create a profile in the Calibration tab.",
    "▶️ Rodar / atualizar análise": "▶️ Run / update analysis",
    "Escolha primeiro a pasta ou o arquivo com os dados.": "First choose the folder or file with the data.",
    "Lendo os espectros...": "Reading the spectra...",
    "Não consegui ler os dados: {erro}": "Could not read the data: {erro}",
    "Analisando (as simulações ficam em cache após a primeira vez)...":
        "Analysing (simulations are cached after the first run)...",
    # ---- abas ----
    "Amostra": "Sample",
    "Pré-processamento (WTH)": "Preprocessing (WTH)",
    "Detecção de picos": "Peak detection",
    "Lorentzianas": "Lorentzians",
    "Identificação (NIST)": "Identification (NIST)",
    "Dúvidas": "Doubts",
    "Calibração": "Calibration",
    "Exportar": "Export",
    # ---- amostra ----
    "Escolha os dados na barra lateral e clique em **Rodar / atualizar análise**.":
        "Choose the data in the sidebar and click **Run / update analysis**.",
    "λ mínimo (nm)": "λ min (nm)",
    "λ máximo (nm)": "λ max (nm)",
    "Picos": "Peaks",
    "Picos identificados": "Identified peaks",
    "Elementos presentes": "Elements present",
    "Dúvidas pendentes": "Pending doubts",
    "Informações editáveis": "Editable information",
    "Nome da amostra": "Sample name",
    "Matriz": "Matrix",
    "não informada": "not given", "metal": "metal", "solo": "soil", "planta (milho)": "plant (maize)",
    "outra": "other",
    "Observações": "Notes",
    "**Configurações da análise**": "**Analysis settings**",
    "Meio do espectro": "Spectrum medium",
    ROTULOS_MEIO["ar"]: "air — NIST convention: vacuum < 200 nm, air from 200 to 2000 nm",
    ROTULOS_MEIO["misto"]: "mixed — same as 'air' (vacuum < 200 nm, air ≥ 200 nm)",
    ROTULOS_MEIO["vacuo"]: "vacuum — whole spectrum in vacuum",
    "ar": "air", "vacuo": "vacuum", "misto": "mixed",
    "Em que meio o espectrômetro foi calibrado. O NIST tabela vácuo abaixo de 200 nm e ar de 200 a 2000 nm; "
    "'ar' e 'misto' seguem essa convenção. A conversão Edlén/Birch-Downs só é aplicada acima de 200 nm.":
        "Medium in which the spectrometer was calibrated. NIST lists vacuum below 200 nm and air from 200 to "
        "2000 nm; 'air' and 'mixed' follow that convention. The Edlén/Birch-Downs conversion is only applied "
        "above 200 nm.",
    "**Referência (NIST ASD):** vácuo abaixo de {a:.0f} nm, ar padrão (15 °C, 101 325 Pa) de {a:.0f} a {b:.0f} nm "
    "e vácuo acima de {b:.0f} nm.":
        "**Reference (NIST ASD):** vacuum below {a:.0f} nm, standard air (15 °C, 101 325 Pa) from {a:.0f} to "
        "{b:.0f} nm and vacuum above {b:.0f} nm.",
    "**Este espectro ({lo:.1f}–{hi:.1f} nm):** ": "**This spectrum ({lo:.1f}–{hi:.1f} nm):** ",
    "{lo:.1f}–{hi:.1f} nm em **vácuo**": "{lo:.1f}–{hi:.1f} nm in **vacuum**",
    "{lo:.1f}–{hi:.1f} nm em **ar**": "{lo:.1f}–{hi:.1f} nm in **air**",
    "Diferença vácuo − ar no trecho em ar: {i:.3f} nm em {li:.0f} nm, {f:.3f} nm em {lf:.0f} nm.":
        "Vacuum − air difference in the air range: {i:.3f} nm at {li:.0f} nm, {f:.3f} nm at {lf:.0f} nm.",
    "Meio escolhido **vácuo**: as linhas de referência em ar são convertidas para vácuo (Edlén / Birch & Downs).":
        "Chosen medium **vacuum**: reference lines in air are converted to vacuum (Edlén / Birch & Downs).",
    "Meio escolhido **{meio}**: o espectro segue a convenção do NIST; o simLIBS, que entrega tudo em vácuo, é "
    "convertido para ar entre 200 e 2000 nm.":
        "Chosen medium **{meio}**: the spectrum follows the NIST convention; simLIBS, which returns everything "
        "in vacuum, is converted to air between 200 and 2000 nm.",
    "Espectro teórico": "Theoretical spectrum",
    "auto: simLIBS → cache NIST → tabela offline (só Cu).": "auto: simLIBS → NIST cache → offline table (Cu only).",
    "Resolução da simulação (λ/Δλ)": "Simulation resolving power (λ/Δλ)",
    "Poder de resolução passado ao simLIBS. Use o do espectrômetro (~10 000 no ARYELLE).":
        "Resolving power passed to simLIBS. Use the spectrometer's (~10 000 for the ARYELLE).",
    "Espécies simuladas": "Simulated species",
    "Carga máxima no simLIBS. O ALIAS usa só I e II.": "Maximum charge in simLIBS. ALIAS uses only I and II.",
    "Tolerância 1ª passada (nm)": "1st-pass tolerance (nm)",
    "T inicial da simulação (eV)": "Initial simulation T (eV)",
    "n_e da simulação (cm⁻³)": "Simulation n_e (cm⁻³)",
    "Use um número, ex.: 1e17": "Use a number, e.g. 1e17",
    "Autocalibração por amostra": "Per-sample self-calibration",
    "2ª passada com Δλ, σ_λ e T estimados da própria amostra.":
        "2nd pass with Δλ, σ_λ and T estimated from the sample itself.",
    "Usar T da amostra na 2ª passada": "Use the sample T in the 2nd pass",
    "Só se o Boltzmann da amostra tiver ≥ 5 linhas e σ_T/T ≤ 20 %.":
        "Only if the sample Boltzmann plot has ≥ 5 lines and σ_T/T ≤ 20 %.",
    "linear": "linear", "constante": "constant",
    "Critério de presença": "Presence criterion",
    "completo: ALIAS + autocalibração (padrão); alias: Noël et al. 2025; projeto: k_det do notebook.":
        "completo: ALIAS + self-calibration (default); alias: Noël et al. 2025; projeto: notebook k_det.",
    "Limiar de presença": "Presence threshold",
    "Ambiguidade automática": "Automatic ambiguity rule",
    ROTULOS_AMBIGUIDADE["mais_proximo"]: "closest",
    ROTULOS_AMBIGUIDADE["mais_intenso"]: "most intense",
    ROTULOS_AMBIGUIDADE["pontuacao"]: "score (position + intensity + width + SNR)",
    "Como escolher o pico quando há mais de um candidato na tolerância. 'Pontuação' compara posição (corrigida "
    "pelo deslocamento do próprio elemento), intensidade esperada, largura e sinal/ruído. Em todos os critérios "
    "um pico explica no máximo uma linha do elemento.":
        "How to choose the peak when there is more than one candidate within the tolerance. 'Score' compares "
        "position (corrected by the element's own shift), expected intensity, width and signal-to-noise. In all "
        "rules a peak explains at most one line of the element.",
    "Pesos da pontuação de ambiguidade": "Ambiguity score weights",
    "Média geométrica ponderada das sub-pontuações (0 a 1). Peso 0 desliga o critério.":
        "Weighted geometric mean of the sub-scores (0 to 1). Weight 0 turns a criterion off.",
    "Posição": "Position", "Intensidade": "Intensity", "Largura": "Width", "Sinal/ruído": "Signal/noise",
    "Aplicar e reanalisar": "Apply and re-analyse",
    "Valores calculados (somente leitura)": "Computed values (read-only)",
    "Configurações de aquisição (arquivo .esf)": "Acquisition settings (.esf file)",
    # ---- pré-processamento, detecção, Lorentz ----
    "Pré-processamento": "Preprocessing",
    "PCHIP → remoção de fundo white top-hat (WTH) → wavelet → Savitzky-Golay.":
        "PCHIP → white top-hat (WTH) background removal → wavelet → Savitzky-Golay.",
    "Fator PCHIP": "PCHIP factor",
    "Tamanho do WTH (pontos)": "WTH size (points)",
    "Maior que a largura das linhas em pontos da grade PCHIP.": "Larger than the line width in PCHIP-grid points.",
    "Janela SG": "SG window", "Ordem SG": "SG order", "Wavelet": "Wavelet", "Limiar": "Threshold",
    "Fator do limiar": "Threshold factor", "Nível para σ": "Level for σ",
    "A ordem do Savitzky-Golay precisa ser menor que a janela.": "The Savitzky-Golay order must be below the window.",
    "Trecho exibido (nm)": "Displayed range (nm)",
    "Máximos de −d²I/dλ² (Savitzky-Golay). Os padrões vêm do notebook; mude só se quiser.":
        "Maxima of −d²I/dλ² (Savitzky-Golay). Defaults come from the notebook; change only if you want.",
    "Personalizar a detecção": "Customise detection",
    "Janela da derivada": "Derivative window", "Ordem do polinômio": "Polynomial order",
    "Corte de altura (fração do máx.)": "Height cut (fraction of max.)",
    "Corte de proeminência (fração)": "Prominence cut (fraction)",
    "Largura mínima (pontos)": "Minimum width (points)",
    "Distância mínima (pontos)": "Minimum distance (points)",
    "Raio do refino do máximo": "Maximum refinement radius",
    "Filtro de largura (Dossiê §3.2)": "Width filter (Dossier §3.2)",
    "Fração de picos fortes": "Fraction of strong peaks",
    "FWHM mín. (× ref.)": "FWHM min. (× ref.)", "FWHM máx. (× ref.)": "FWHM max. (× ref.)",
    "Intensidade soberana (fração)": "Sovereign intensity (fraction)",
    "Voltar aos padrões da detecção": "Back to detection defaults",
    "**{n}** picos detectados, **{m}** após o filtro de largura.":
        "**{n}** peaks detected, **{m}** after the width filter.",
    "Ajuste Lorentziano": "Lorentzian fit",
    "L(λ) = A·γ²/((λ−λ₀)²+γ²), área = π·A·γ, com fundo linear local; picos a menos de 'tolerância de grupo' são "
    "ajustados juntos (ombros).":
        "L(λ) = A·γ²/((λ−λ₀)²+γ²), area = π·A·γ, with a local linear background; peaks closer than the "
        "'group tolerance' are fitted together (shoulders).",
    "Personalizar as Lorentzianas": "Customise the Lorentzians",
    "Tolerância de grupo (nm)": "Group tolerance (nm)", "Margem da janela (nm)": "Window margin (nm)",
    "Deslocamento máx. do centro (nm)": "Max. centre shift (nm)", "Fundo linear local": "Local linear background",
    "Amplitude mín. (× pico)": "Min. amplitude (× peak)", "Amplitude máx. (× pico)": "Max. amplitude (× peak)",
    "HWHM mín. (nm)": "HWHM min. (nm)", "HWHM máx. (nm)": "HWHM max. (nm)",
    "HWHM máx. (× FWHM medido)": "HWHM max. (× measured FWHM)",
    "Voltar aos padrões das Lorentzianas": "Back to Lorentzian defaults",
    "**{ok} de {n}** ajustes convergiram.": "**{ok} of {n}** fits converged.",
    "Pico para inspecionar": "Peak to inspect", "Meia-largura da janela (nm)": "Window half-width (nm)",
    # ---- identificação ----
    "Identificação (referência NIST)": "Identification (NIST reference)",
    "Rode a análise primeiro.": "Run the analysis first.",
    "Nenhum elemento pôde ser testado.": "No element could be tested.",
    "Critério de presença: **{crit}** (limiar {lim}). Tolerância usada: {tol:.3f} nm; T da simulação: {T:.3f} eV; "
    "ambiguidade: {amb}.":
        "Presence criterion: **{crit}** (threshold {lim}). Tolerance used: {tol:.3f} nm; simulation T: "
        "{T:.3f} eV; ambiguity: {amb}.",
    "{lo:.0f}–{hi:.0f} nm em vácuo": "{lo:.0f}–{hi:.0f} nm in vacuum",
    "{lo:.0f}–{hi:.0f} nm em ar": "{lo:.0f}–{hi:.0f} nm in air",
    "Meio das referências (convenção NIST, fronteira em 200 nm): ":
        "Medium of the references (NIST convention, boundary at 200 nm): ",
    " — convertidas para vácuo (meio do espectro).": " — converted to vacuum (spectrum medium).",
    "Nível de confiança: 🟢 alta · 🟡 média · 🟠 baixa (pede confirmação) · ⚪ ausente":
        "Confidence level: 🟢 high · 🟡 medium · 🟠 low (needs confirmation) · ⚪ absent",
    "alta": "high", "média": "medium", "baixa": "low", "ausente": "absent",
    "{n} elemento(s) não testado(s)": "{n} element(s) not tested",
    "Mostrar também os elementos não presentes no gráfico": "Also show absent elements in the plot",
    "Elementos no gráfico": "Elements in the plot",
    "200 nm: vácuo ← | → ar": "200 nm: vacuum ← | → air",
    "Editar identificações de um elemento": "Edit the identifications of an element",
    "Elemento": "Element",
    "Decisão sobre o elemento": "Decision on the element",
    "Automático": "Automatic", "Confirmar presença": "Confirm presence", "Descartar": "Discard",
    "Desmarque **Aceitar** para descartar a linha, ou digite outro **Experimental_nm** para atribuir a linha a "
    "outro pico. Depois clique em Aplicar.":
        "Untick **Accept** to discard the line, or type another **Experimental_nm** to assign the line to another "
        "peak. Then click Apply.",
    "Aceitar": "Accept",
    "Meio da referência": "Reference medium",
    "vácuo abaixo de 200 nm; ar de 200 a 2000 nm (convenção NIST)":
        "vacuum below 200 nm; air from 200 to 2000 nm (NIST convention)",
    "Aplicar edições e reanalisar": "Apply edits and re-analyse",
    "{n} linha(s) com mais de um candidato": "{n} line(s) with more than one candidate",
    "Linha teórica": "Theoretical line",
    "S_pos: posição corrigida pelo deslocamento do elemento; S_int: intensidade medida ÷ esperada (fator 3 = 1σ); "
    "S_larg: largura ÷ típica (fator 2 = 1σ); S_snr: sinal/ruído. Pontuação = média geométrica ponderada.":
        "S_pos: position corrected by the element's shift; S_int: measured ÷ expected intensity (factor 3 = 1σ); "
        "S_larg: width ÷ typical (factor 2 = 1σ); S_snr: signal/noise. Score = weighted geometric mean.",
    # ---- dúvidas ----
    "Picos com dúvida": "Doubtful peaks",
    "Linhas atribuídas que merecem confirmação: ambíguas, compartilhadas com outro elemento, com suspeita de "
    "autoabsorção, com deslocamento alto ou de elemento com confiança baixa.":
        "Assigned lines that deserve confirmation: ambiguous, shared with another element, suspected of "
        "self-absorption, with a large shift, or from a low-confidence element.",
    "Nenhum pico duvidoso nesta análise.": "No doubtful peak in this analysis.",
    "Mostrar só os pendentes": "Show only pending",
    "Todas as dúvidas já foram decididas.": "All doubts have been decided.",
    "Decisão": "Decision",
    "Aplicar decisões e reanalisar": "Apply decisions and re-analyse",
    "Inspecionar": "Inspect", "Linha": "Line",
    # ---- calibração e perfil ----
    "Autocalibração da amostra": "Sample self-calibration",
    "Estimada das linhas dos elementos presentes na 1ª passada (CF-LIBS: sem curva externa). Corrige o "
    "deslocamento de λ, adapta a tolerância (≈ 4σ_λ) e a temperatura da simulação.":
        "Estimated from the lines of the elements present in the 1st pass (CF-LIBS: no external curve). Corrects "
        "the λ shift and adapts the tolerance (≈ 4σ_λ) and the simulation temperature.",
    "Autocalibração desligada (aba Amostra).": "Self-calibration is off (Sample tab).",
    "Calibração não aplicada: {obs}": "Calibration not applied: {obs}",
    "Δλ em λ_c (nm)": "Δλ at λ_c (nm)", "σ_λ (nm)": "σ_λ (nm)", "Tolerância usada (nm)": "Tolerance used (nm)",
    "FWHM instrumental (nm)": "Instrumental FWHM (nm)", "T (eV)": "T (eV)", "Δλ(λ)": "Δλ(λ)",
    "O deslocamento ({a:+.3f} nm) é parecido com a diferença ar-vácuo em λ_c ({d:.3f} nm): confira o **meio do "
    "espectro** na aba Amostra.":
        "The shift ({a:+.3f} nm) is similar to the air-vacuum difference at λ_c ({d:.3f} nm): check the "
        "**spectrum medium** in the Sample tab.",
    "Linhas de referência": "Reference lines",
    "Comparar com a 1ª passada (sem calibração)": "Compare with the 1st pass (no calibration)",
    "Perfil do aparelho (margem de erro de λ)": "Instrument profile (λ error margin)",
    "Cada espectrômetro tem um erro próprio em relação ao NIST: um deslocamento Δλ(λ) que muda devagar e uma "
    "dispersão σ. O perfil junta as autocalibrações de amostras de referência (cobre, lâmpada Hg-Ar) e passa a "
    "corrigir a 1ª passada das amostras novas, com tolerância max(k·√(σ_dentro² + σ_entre²), λ/2RP).":
        "Each spectrometer has its own error relative to NIST: a slowly varying shift Δλ(λ) and a scatter σ. The "
        "profile pools the self-calibrations of reference samples (copper, Hg-Ar lamp) and corrects the 1st pass "
        "of new samples, with tolerance max(k·√(σ_within² + σ_between²), λ/2RP).",
    "Esta amostra está {d:+.3f} nm fora do perfil (limite ±{l:.3f} nm): o aparelho pode ter mudado; considere "
    "adicionar uma nova referência.":
        "This sample is {d:+.3f} nm off the profile (limit ±{l:.3f} nm): the instrument may have changed; consider "
        "adding a new reference.",
    "Esta amostra concorda com o perfil ({d:+.3f} nm; limite ±{l:.3f} nm).":
        "This sample agrees with the profile ({d:+.3f} nm; limit ±{l:.3f} nm).",
    "Nome do aparelho": "Instrument name",
    "k (desvios-padrão na tolerância)": "k (standard deviations in the tolerance)",
    "Amostra de referência": "Reference sample",
    "Criar perfil com esta amostra": "Create profile from this sample",
    "Adicionar esta amostra ao perfil": "Add this sample to the profile",
    "Baixar perfil (.json)": "Download profile (.json)",
    "Para criar ou ampliar o perfil, rode uma amostra de referência com a autocalibração válida.":
        "To create or extend the profile, run a reference sample with a valid self-calibration.",
    # ---- exportar ----
    "Pasta de saída": "Output folder",
    "Gravar todos os CSVs, a configuração e os gráficos nessa pasta":
        "Write all CSVs, the settings and the plots to that folder",
    "Gravando...": "Writing...",
    "Gravado em {pasta}": "Written to {pasta}",
    "Baixar resultados principais (.zip)": "Download main results (.zip)",
    # ---- nomes de parâmetros das tabelas Parametro/Valor ----
    "Espectros (.esf) na média": "Spectra (.esf) in the average",
    "λ mínimo": "λ min", "λ máximo": "λ max", "Pontos do espectro": "Spectrum points", "Passo médio": "Mean step",
    "Intensidade máxima": "Maximum intensity", "Ruído da linha de base (σ, MAD)": "Baseline noise (σ, MAD)",
    "Picos detectados (antes do filtro de largura)": "Peaks detected (before the width filter)",
    "Picos após o filtro de largura": "Peaks after the width filter",
    "Ajustes Lorentzianos convergidos": "Converged Lorentzian fits", "SNR mediano dos picos": "Median peak SNR",
    "Picos identificados no banco": "Identified peaks in the database", "Picos desconhecidos": "Unknown peaks",
    "Elementos testados": "Elements tested", "Picos com dúvida pendentes": "Pending doubtful peaks",
    "Tolerância de casamento usada": "Matching tolerance used",
    "Temperatura usada na simulação": "Temperature used in the simulation",
    "Autocalibração": "Self-calibration", "Deslocamento de λ em λ_c": "λ shift at λ_c",
    "Incerteza de posição σ_λ": "Position uncertainty σ_λ", "FWHM instrumental": "Instrumental FWHM",
    "Poder de resolução λ/Δλ": "Resolving power λ/Δλ", "Deslocamento em λ_c": "Shift at λ_c",
    "Inclinação do deslocamento": "Shift slope", "λ_c (centro do ajuste)": "λ_c (fit centre)",
    "Linhas de referência": "Reference lines", "Ruído da linha de base": "Baseline noise",
    "Temperatura de excitação": "Excitation temperature", "Incerteza de T": "T uncertainty",
    "Linhas no Boltzmann": "Lines in the Boltzmann plot", "Elementos de referência": "Reference elements",
    "Calibração válida": "Valid calibration", "Observação": "Note",
    "Aparelho": "Instrument", "Meio": "Medium", "Calibrações no perfil": "Calibrations in the profile",
    "Deslocamento Δλ em λ_c": "Shift Δλ at λ_c", "Inclinação": "Slope", "λ_c": "λ_c",
    "σ dentro da amostra": "σ within sample", "σ entre amostras/dias": "σ between samples/days",
    "Tolerância em λ_c": "Tolerance at λ_c", "Poder de resolução": "Resolving power",
    "Espectrômetro": "Spectrometer", "Detector": "Detector", "ICCD": "ICCD",
    "Atraso do ICCD (delay time)": "ICCD delay time", "Largura da porta (gate width)": "Gate width",
    "Ganho do ICCD": "ICCD gain", "Modo da porta": "Gate mode", "Tempo de exposição": "Exposure time",
    "Frequência do laser": "Laser frequency", "Espectros acumulados por arquivo": "Accumulated spectra per file",
    "Profundidade do ADC": "ADC bit depth", "Pontos por espectro": "Points per spectrum",
    "Data da medida": "Measurement date",
    # v0.5: resposta espectral e plasma
    "Atraso de aquisição (µs)": "Acquisition delay (µs)",
    "Baixar modelo da tabela de Stark (.csv)": "Download Stark table template (.csv)",
    "Boltzmann/Saha-Boltzmann com as linhas do NIST dos elementos presentes, n_e por alargamento Stark, critérios de LTE (McWhirter; tempo de relaxação e difusão de Cristoforetti et al., 2010) e composição normalizada (Ciucci et al., 1999).": "Boltzmann/Saha-Boltzmann with the NIST lines of the elements present, n_e from Stark broadening, LTE criteria (McWhirter; relaxation time and diffusion of Cristoforetti et al., 2010) and normalized composition (Ciucci et al., 1999).",
    "Calculando...": "Calculating...",
    "Calcular e guardar no perfil": "Compute and store in the profile",
    "Calcular plasma": "Compute plasma",
    "Certificado da lâmpada (2 colunas: λ, irradiância)": "Lamp certificate (2 columns: λ, irradiance)",
    "Composição": "Composition",
    "Crie o perfil do aparelho primeiro: a resposta fica guardada nele.": "Create the instrument profile first: the response is stored in it.",
    "Critérios de LTE": "LTE criteria",
    "Densidade eletrônica": "Electron density",
    "Elementos do plasma": "Plasma elements",
    "Escuro (opcional, 2 colunas)": "Dark (optional, 2 columns)",
    "Espectro da lâmpada medido (2 colunas: λ, contagens)": "Measured lamp spectrum (2 columns: λ, counts)",
    "Lâmpada e certificado": "Lamp and certificate",
    "McWhirter: n_e = {ne:.2e} cm⁻³, mínimo {mn:.2e} cm⁻³.": "McWhirter: n_e = {ne:.2e} cm⁻³, minimum {mn:.2e} cm⁻³.",
    "Meça uma lâmpada de irradiância calibrada (deutério no UV, tungstênio-halogênio no visível) com a mesma fibra e geometria. ε(λ) = (lâmpada − escuro) / (t_int · irradiância certificada); a análise de plasma divide as áreas por ε(λ) antes do gráfico de Boltzmann.": "Measure a calibrated irradiance lamp (deuterium in the UV, tungsten-halogen in the visible) with the same fiber and geometry. ε(λ) = (lamp − dark) / (t_int · certified irradiance); the plasma analysis divides the areas by ε(λ) before the Boltzmann plot.",
    "Não foi possível calcular a resposta: {e}": "Could not compute the response: {e}",
    "Não foi possível calcular o plasma: {e}": "Could not compute the plasma: {e}",
    "Plasma (CF-LIBS)": "Plasma (CF-LIBS)",
    "Plasma: temperatura, densidade eletrônica, LTE e composição": "Plasma: temperature, electron density, LTE and composition",
    "Remover resposta do perfil": "Remove response from the profile",
    "Resposta espectral (eficiência por λ)": "Spectral response (efficiency vs λ)",
    "Resposta espectral: {s}.": "Spectral response: {s}.",
    "Resposta no perfil: {a:.0f}–{b:.0f} nm ({fonte}).": "Response in the profile: {a:.0f}–{b:.0f} nm ({fonte}).",
    "Suavização (nm)": "Smoothing (nm)",
    "Tabela de Stark preenchida (CSV)": "Filled-in Stark table (CSV)",
    "Tamanho do plasma (mm)": "Plasma size (mm)",
    "Tempo de integração (s)": "Integration time (s)",
    "Temporal: τ_rel / atraso ≤ 0,1. Espacial: λ_difusão / tamanho do plasma ≤ 0,1. São estimativas de ordem de grandeza (⟨g⟩ = 0,2).": "Temporal: τ_rel / delay ≤ 0.1. Spatial: λ_diffusion / plasma size ≤ 0.1. These are order-of-magnitude estimates (⟨g⟩ = 0.2).",
    "n_e (cm⁻³)": "n_e (cm⁻³)",
    "n_e fixa (cm⁻³)": "Fixed n_e (cm⁻³)",
    "n_e por linha": "n_e per line",
    "não corrigida (meça uma lâmpada na aba Calibração)": "not corrected (measure a lamp in the Calibration tab)",
    "usando a do perfil": "using the profile one",
    "Tabela de Stark": "Stark table",
    "Valor fixo": "Fixed value",
    "Resposta espectral": "Spectral response",
    "Resposta espectral (eficiência relativa)": "Spectral response (relative efficiency)",
}

#: Cabeçalhos de tabela exibidos (as colunas dos CSVs não mudam).
COLUNAS_EN = {
    "Parametro": "Parameter", "Valor": "Value", "Unidade": "Unit", "Elemento": "Element",
    "presente": "present", "confianca": "confidence", "decisao_operador": "operator_decision",
    "Intensidade": "Intensity", "Intensidade_Sim": "Intensity_Sim", "Intensidade_Exp": "Intensity_Exp",
    "Simulado_nm": "Simulated_nm", "Origem": "Origin", "Pontuacao": "Score", "Margem": "Margin",
    "Suspeita_Autoabsorcao": "Suspected_self_absorption", "Compartilhado_com": "Shared_with",
    "Candidato": "Candidate", "Escolhido": "Chosen", "Erro_Absoluto": "Abs_error", "Area_Lorentziana":
    "Lorentzian_area", "Ajuste_OK": "Fit_OK", "Centro_Fit": "Fit_centre", "Intensidade_Fit": "Intensity_Fit",
    "Usada_calibracao": "Used_in_calibration", "amostra": "sample", "data": "date", "erro": "error",
    "Motivos": "Reasons", "Decisao": "Decision",
}


def traduzir(texto: str, idioma: str = "pt", **campos) -> str:
    """Traduz ``texto`` (escrito em português) e preenche os ``campos``.

    Sem tradução cadastrada, devolve o próprio texto: a interface nunca quebra
    por falta de uma frase em inglês.
    """
    t = EN.get(texto, texto) if idioma == "en" else texto
    return t.format(**campos) if campos else t


def traduzir_colunas(df: pd.DataFrame, idioma: str = "pt") -> pd.DataFrame:
    """Cópia de ``df`` com os cabeçalhos traduzidos (só para exibir)."""
    if idioma != "en":
        return df
    return df.rename(columns={c: COLUNAS_EN.get(c, c) for c in df.columns})


#: Trechos dos títulos, eixos e legendas dos gráficos de :mod:`cflibs.plots`
#: (substituídos em ordem; os mais longos primeiro).
FIGURAS_EN = [
    ("Resposta espectral (eficiência relativa)", "Spectral response (relative efficiency)"),
    ("ε relativa", "relative ε"), ("limite de confiança", "reliability limit"),
    ("Picos identificados (referência NIST)", "Identified peaks (NIST reference)"),
    ("Picos detectados (segunda derivada)", "Detected peaks (second derivative)"),
    ("Autocalibração de comprimento de onda", "Wavelength self-calibration"),
    ("Experimental x simulado", "Experimental vs simulated"),
    ("Comprimento de onda (nm)", "Wavelength (nm)"), ("Intensidade (u.a.)", "Intensity (a.u.)"),
    ("λ de referência (nm)", "Reference λ (nm)"), ("Gráfico de Boltzmann", "Boltzmann plot"),
    ("Soma das Lorentzianas", "Sum of Lorentzians"), ("Ajuste Lorentziano", "Lorentzian fit"),
    ("Sinal filtrado (guia)", "Filtered signal (guide)"), ("Sinal original", "Original signal"),
    ("Pré-processamento", "Preprocessing"), ("Dúvida pendente", "Pending doubt"),
    ("Inspeção de pico", "Peak inspection"), ("Par de referência", "Reference pair"),
    ("Rejeitadas (3σ)", "Rejected (3σ)"), ("Ajuste Δλ(λ)", "Δλ(λ) fit"), ("Usadas", "Used"),
    ("Excluídas", "Excluded"), ("Candidatos", "Candidates"), ("Espectro", "Spectrum"),
    ("(escalado)", "(scaled)"), ("Simulado", "Simulated"), (" teórico", " theoretical"),
    ("Picos", "Peaks"),
]


def _trocar(texto):
    if not isinstance(texto, str):
        return texto
    for pt, en in FIGURAS_EN:
        texto = texto.replace(pt, en)
    return texto


def traduzir_figura(fig, idioma: str = "pt"):
    """Traduz título, eixos, legendas e anotações de uma figura Plotly (in place)."""
    if idioma != "en":
        return fig
    lay = fig.layout
    if lay.title and lay.title.text:
        lay.title.text = _trocar(lay.title.text)
    for eixo in ("xaxis", "yaxis", "yaxis2"):
        ax = getattr(lay, eixo, None)
        if ax is not None and ax.title and ax.title.text:
            ax.title.text = _trocar(ax.title.text)
    for tr in fig.data:
        if tr.name:
            tr.name = _trocar(tr.name)
    for an in lay.annotations or ():
        an.text = _trocar(an.text)
    return fig
