// Nursery ML Roadmap — DIN A4 Querformat (Typst >= 0.12)

#set page(
  paper: "a4",
  flipped: true,
  margin: (x: 10mm, y: 8mm),
  fill: rgb("#F2F6F9"),
)

#set text(
  font: ("Roboto"),
  fill: rgb("#182B42"),
  size: 7.2pt,
)

#let col-bg        = rgb("#F2F6F9")
#let col-navy      = rgb("#1A2D42")
#let col-slate     = rgb("#4A5D70")
#let col-teal      = rgb("#2E948C")
#let col-teal-soft = rgb("#DFEEED")
#let col-teal-pill = rgb("#DCECEB")
#let col-card-bg   = rgb("#F7FAFC")
#let col-border    = rgb("#CCD8E2")
#let col-item-bdr  = rgb("#DCE5EC")

#let svg-icon(body, size: 13pt, stroke-col: "#2E948C", fill-col: "none") = {
  let svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='" + fill-col + "' stroke='" + stroke-col + "' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'>" + body + "</svg>"
  image(bytes(svg), format: "svg", width: size, height: size)
}

#let icons = (
  leaf: "<path d='M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z' fill='#2E948C' stroke='none'/><path d='M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12' stroke='#F2F6F9' stroke-width='1.6'/>",
  chip: "<rect x='6' y='6' width='12' height='12' rx='2'/><rect x='9' y='9' width='6' height='6'/><path d='M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4'/>",
  layers: "<polygon points='12 3 2 8 12 13 22 8 12 3'/><polyline points='2 13 12 18 22 13'/><polyline points='2 18 12 23 22 18'/>",
  chat-lines: "<path d='M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/><line x1='8' y1='9' x2='16' y2='9'/><line x1='8' y1='13' x2='13' y2='13'/>",
  bars: "<rect x='3' y='12' width='4' height='8' rx='1'/><rect x='10' y='8' width='4' height='12' rx='1'/><rect x='17' y='4' width='4' height='16' rx='1'/>",
  hierarchy: "<rect x='9' y='3' width='6' height='5' rx='1'/><rect x='3' y='16' width='6' height='5' rx='1'/><rect x='15' y='16' width='6' height='5' rx='1'/><path d='M12 8v4M6 16v-4h12v4'/>",
  doc-lines: "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><polyline points='14 2 14 8 20 8'/><line x1='8' y1='13' x2='16' y2='13'/><line x1='8' y1='17' x2='14' y2='17'/>",
  scan: "<path d='M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2'/><path d='M7 16l3-4 2.5 3 2-2.5L17 16'/><circle cx='9.5' cy='9' r='1.2'/>",
  doc-text: "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/><polyline points='14 2 14 8 20 8'/><line x1='8' y1='12' x2='16' y2='12'/><line x1='8' y1='16' x2='16' y2='16'/><line x1='8' y1='9' x2='11' y2='9'/>",
  docs-dup: "<rect x='8' y='6' width='11' height='14' rx='2'/><path d='M5 16V4a2 2 0 0 1 2-2h9'/><line x1='11' y1='11' x2='16' y2='11'/><line x1='11' y1='15' x2='15' y2='15'/>",
  checklist: "<polyline points='3 7 5 9 8 5'/><line x1='11' y1='7' x2='20' y2='7'/><polyline points='3 16 5 18 8 14'/><line x1='11' y1='16' x2='20' y2='16'/>",
  ner-target: "<path d='M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2'/><circle cx='12' cy='12' r='4.5'/>",
  database: "<ellipse cx='12' cy='5' rx='8' ry='3'/><path d='M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5'/><path d='M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3'/>",
  msg-bubble: "<path d='M21 14a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'/><line x1='8' y1='9.5' x2='16' y2='9.5'/>",
  extract-doc: "<rect x='4' y='3' width='16' height='18' rx='2'/><line x1='8' y1='8' x2='16' y2='8'/><line x1='8' y1='12' x2='16' y2='12'/><line x1='8' y1='16' x2='13' y2='16'/>",
  gen-doc: "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h8'/><polyline points='14 2 14 8 20 8'/><path d='M18 13l.8 2.2L21 16l-2.2.8L18 19l-.8-2.2L15 16l2.2-.8z'/>",
  alert: "<path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/>",
  pulse: "<polyline points='2 12 6 12 9 5 13 19 16 12 22 12'/>",
  users: "<circle cx='12' cy='8' r='3'/><path d='M6 20v-1a6 6 0 0 1 12 0v1'/><circle cx='5' cy='10' r='2.2'/><path d='M2 20v-1a4 4 0 0 1 4-4'/><circle cx='19' cy='10' r='2.2'/><path d='M22 20v-1a4 4 0 0 0-4-4'/>",
  cube: "<path d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/><polyline points='3.27 6.96 12 12.01 20.73 6.96'/><line x1='12' y1='22.08' x2='12' y2='12'/>",
  timeseries: "<polyline points='3 17 9 11 13 15 21 7'/><circle cx='3' cy='17' r='1.8'/><circle cx='9' cy='11' r='1.8'/><circle cx='13' cy='15' r='1.8'/><circle cx='21' cy='7' r='1.8'/>",
  tri-nodes: "<circle cx='12' cy='5' r='2.5'/><circle cx='6' cy='18' r='2.5'/><circle cx='18' cy='18' r='2.5'/><line x1='10.8' y1='7.2' x2='7.2' y2='15.8'/><line x1='13.2' y1='7.2' x2='16.8' y2='15.8'/><line x1='8.5' y1='18' x2='15.5' y2='18'/>",
  kg-nodes: "<circle cx='5' cy='12' r='2.5'/><circle cx='18' cy='6' r='2.5'/><circle cx='18' cy='18' r='2.5'/><line x1='7.3' y1='10.9' x2='15.7' y2='7.1'/><line x1='7.3' y1='13.1' x2='15.7' y2='16.9'/>",
  mic: "<rect x='9' y='2' width='6' height='11' rx='3'/><path d='M5 10a7 7 0 0 0 14 0'/><line x1='12' y1='17' x2='12' y2='21'/><line x1='8' y1='21' x2='16' y2='21'/>",
  calendar: "<rect x='3' y='4' width='18' height='18' rx='2'/><line x1='16' y1='2' x2='16' y2='6'/><line x1='8' y1='2' x2='8' y2='6'/><line x1='3' y1='10' x2='21' y2='10'/><circle cx='8' cy='14' r='1'/><circle cx='12' cy='14' r='1'/><circle cx='16' cy='14' r='1'/><circle cx='8' cy='18' r='1'/><circle cx='12' cy='18' r='1'/>",
  gear: "<circle cx='12' cy='12' r='3'/><path d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.604.852.997 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/>",
  laptop: "<rect x='3' y='4' width='18' height='12' rx='2'/><line x1='2' y1='20' x2='22' y2='20'/>",
)

#let roadmap-item(num, icon-key, title, tech) = {
  box(
    width: 100%,
    height: 41pt,
    fill: white,
    stroke: 0.7pt + col-item-bdr,
    radius: 6pt,
    inset: (x: 6.5pt, y: 4pt),
    align(horizon)[
      #grid(
        columns: (23pt, 18pt, 1pt, 1fr),
        column-gutter: 5pt,
        align: (center + horizon, center + horizon, center + horizon, left + horizon),
        box(
          width: 22pt,
          height: 22pt,
          radius: 5pt,
          fill: col-teal-soft,
          align(center + horizon, svg-icon(icons.at(icon-key), size: 12pt)),
        ),
        text(size: 9.5pt, weight: "bold", fill: col-teal, num),
        rect(width: 0.9pt, height: 19pt, fill: col-border),
        stack(
          spacing: 1.8pt,
          text(size: 7.2pt, weight: "bold", fill: col-navy, title),
          text(size: 6.3pt, fill: col-slate, tech),
        ),
      )
    ],
  )
}

#let phase-column(header-icon, title, subtitle, items) = {
  box(
    width: 100%,
    radius: 9pt,
    fill: col-card-bg,
    stroke: 0.8pt + col-border,
    clip: true,
    [
      #box(
        width: 100%,
        height: 44pt,
        fill: col-navy,
        inset: (x: 10pt, y: 7pt),
        align(horizon)[
          #grid(
            columns: (18pt, 0.9pt, 1fr),
            column-gutter: 7pt,
            align: (center + horizon, center + horizon, left + horizon),
            svg-icon(icons.at(header-icon), size: 15pt, stroke-col: "#FFFFFF"),
            rect(width: 0.8pt, height: 23pt, fill: rgb("#4A637D")),
            text(size: 8.6pt, weight: "bold", fill: white, tracking: 0.2pt, title),
          )
        ],
      )
      #pad(
        x: 7pt,
        top: 6pt,
        bottom: 7pt,
        [
          #align(center, text(size: 6.5pt, weight: "medium", fill: col-navy, subtitle))
          #v(5.5pt)
          #stack(
            spacing: 5pt,
            ..items.map(it => roadmap-item(it.at(0), it.at(1), it.at(2), it.at(3))),
          )
        ],
      )
    ],
  )
}

// 1. Top-Leiste
#grid(
  columns: (1fr, auto),
  align: (left + horizon, right + horizon),
  stack(
    dir: ltr,
    spacing: 5pt,
    image("images/logo.svg", format: "svg", width: 30pt, height: 30pt),
    align(horizon, text(size: 13pt, weight: "bold", fill: col-navy, "Nursery")),
  ),
  box(
    fill: col-teal-pill,
    radius: 12pt,
    inset: (x: 10pt, y: 4.5pt),
    stack(
      dir: ltr,
      spacing: 6pt,
      svg-icon(icons.chip, size: 11.5pt),
      align(horizon, text(size: 7.6pt, weight: "semibold", fill: col-navy, "ML Research & Development")),
    ),
  ),
)

#v(6pt)

// 2. Titelblock
#grid(
  columns: (4.5pt, 1fr),
  column-gutter: 9pt,
  align: (left + horizon, left + horizon),
  rect(width: 4.5pt, height: 33pt, radius: 2.2pt, fill: col-teal),
  stack(
    spacing: 2.5pt,
    text(size: 18pt, weight: "bold", fill: col-navy, "Nursery · ML Roadmap"),
    text(size: 8.8pt, fill: col-slate, "From specialized models to an intelligent care and process support platform"),
  ),
)

#v(8pt)

// 3. Phasen-Timeline
#box(
  width: 100%,
  height: 23pt,
  [
    #place(
      center + horizon,
      rect(width: 75%, height: 2.2pt, fill: col-teal),
    )
    #grid(
      columns: (1fr, 1fr, 1fr, 1fr),
      column-gutter: 10pt,
      align: center + horizon,
      ..("01", "02", "03", "04").map(n => box(
        width: 23pt,
        height: 23pt,
        radius: 11.5pt,
        fill: col-teal,
        stroke: 1.8pt + col-bg,
        align(center + horizon, text(size: 8.8pt, weight: "bold", fill: white, n)),
      )),
    )
  ],
)

#v(6pt)

// 4. Phasen-Spalten
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  column-gutter: 10pt,
  phase-column(
    "layers",
    "PHASE 01 —\nFOUNDATION",
    "Small models · immediate practical value",
    (
      ("01", "doc-lines", "Care report classification", "TextCNN"),
      ("02", "scan", "Scan quality assessment", "CNN"),
      ("03", "doc-text", "Document type detection", "CNN / SVM"),
      ("04", "docs-dup", "Duplicate detection", "Siamese Network"),
      ("05", "checklist", "Task classification", "Logistic Regression"),
    ),
  ),
  phase-column(
    "chat-lines",
    "PHASE 02 —\nNLP & INFORMATION",
    "Understand text · extract and organize data",
    (
      ("06", "ner-target", "Information extraction\n(NER)", "BiLSTM-CRF"),
      ("07", "database", "Semantic search", "Word2Vec /\nSiamese Network"),
      ("08", "msg-bubble", "Message classification", "BiLSTM"),
      ("09", "extract-doc", "Extractive summarization", "TextRank"),
      ("10", "gen-doc", "Generative summarization", "GRU Seq2Seq"),
    ),
  ),
  phase-column(
    "bars",
    "PHASE 03 —\nDEEP LEARNING &\nFORECASTING",
    "Detect patterns · analyze developments",
    (
      ("11", "alert", "Anomaly detection", "Autoencoder"),
      ("12", "pulse", "Vital sign analysis", "Isolation Forest"),
      ("13", "users", "Staff demand forecasting", "Random Forest / XGBoost"),
      ("14", "cube", "Supply demand forecasting", "Regression"),
      ("15", "timeseries", "Time series analysis", "LSTM"),
    ),
  ),
  phase-column(
    "hierarchy",
    "PHASE 04 —\nADVANCED SYSTEMS",
    "Combine models · support complex workflows",
    (
      ("16", "tri-nodes", "Pointer-generator\nsummarization", "Seq2Seq + Attention"),
      ("17", "kg-nodes", "Knowledge graph", "Relation Extraction"),
      ("18", "mic", "Speech processing\n(Speech-to-Text)", "CNN / RNN / CTC"),
      ("19", "calendar", "Shift schedule optimization", "ML + Constraint Solver"),
      ("20", "layers", "Context-aware assistant", "Retrieval + Ranking"),
    ),
  ),
)

#v(8pt)

// 5. Unterer Pipeline-Balken
#let pipeline-step(icon-key, label) = {
  box(
    fill: col-teal-pill,
    radius: 7pt,
    inset: (x: 13pt, y: 7pt),
    stack(
      dir: ltr,
      spacing: 8pt,
      svg-icon(icons.at(icon-key), size: 15.5pt),
      align(horizon, text(size: 8.2pt, weight: "bold", fill: col-navy, tracking: 0.2pt, label)),
    ),
  )
}

#let pipeline-arrow = {
  svg-icon("<line x1='4' y1='12' x2='20' y2='12'/><polyline points='14 6 20 12 14 18'/>", size: 14pt, stroke-col: "#1A2D42")
}

#box(
  width: 100%,
  radius: 9pt,
  fill: col-card-bg,
  stroke: 0.8pt + col-border,
  inset: (x: 14pt, y: 7.5pt),
  align(
    center + horizon,
    stack(
      dir: ltr,
      spacing: 13pt,
      pipeline-step("database", "DATA & LABELS"),
      align(horizon, pipeline-arrow),
      pipeline-step("gear", "TRAINING"),
      align(horizon, pipeline-arrow),
      pipeline-step("bars", "EVALUATION"),
      align(horizon, pipeline-arrow),
      pipeline-step("laptop", "INTEGRATION INTO NURSERY"),
    ),
  ),
)

#v(6pt)

// 6. Footer
#align(
  center,
  text(
    size: 7.6pt,
    fill: col-navy,
    "Independent Python projects   ·   reproducible experiments   ·   traceable evaluation",
  ),
)