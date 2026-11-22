# Datenstrategie: das Datenproblem dauerhaft lösen

**Erstellt 2026-10-24.** Ein entscheidungsreifer Vorschlag zu drei Fragen des Owners: Lohnen sich andere
Indizes? Lohnen sich mehr große Unternehmen aus dem DAX selbst? Was ist der Stand der Forschung bei
Aktien- und Indexrenditeprognosen? Grundlage sind `FINDINGS_LEDGER.md` #1–#63, `DATA_SOURCE_MAP.md`,
`MULTI_INDEX_POOLING_AGENDA.md`, `MULTI_FEATURE_VOLUME_AGENDA.md`, `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §7,
`RESEARCH_ROADMAP.md` und der Benchmark-Writeup von #63. Dazu kommen Literaturrecherche und zwei kurze
Nachrechnungen auf dem vorhandenen Dukascopy-Stundenarchiv (§2.2). **Stand 2026-10-24: nichts hiervon war implementiert. Stand 2026-11-22: Phase 0 ist teilweise umgesetzt, siehe die Statusspalte in §6.1 (der Rest des Textes ist unverändert und beschreibt den Stand vom 2026-10-24).**
Dieses Dokument ändert keinen Code und keine Konfiguration.

> **Vorab, weil es alles andere blockiert (am 2026-10-24 beobachtet, nicht Teil der Datenstrategie):**
> `~/Library/Logs/hybrid_rl_trading/workflow.err.log` endet heute um 18:04 mit demselben
> `IndexError: list index out of range` beim Import von `get_predictors_by_type_sorted` wie in #62.
> `data/prediction_tracking/` wurde seit dem 2026-08-26 nicht mehr geschrieben, und die letzte
> Intraday-Archivdatei stammt vom 2026-10-12. Produktion steckt also sehr wahrscheinlich wieder in einer
> Crash-Schleife. Außerdem ist der Stride-Bug aus #63 weiterhin offen. Beides muss vor Phase 1 behoben sein.

---

## 1. Executive Summary

**Kernaussage.** Das Projekt hat kein Mengenproblem mehr, sondern ein Problem mit der Zielgröße und
der Messbarkeit. Die Datenmenge wurde schon zweimal verbessert: Dukascopy liefert 67× mehr Daten für b
(#57), und der Wechsel auf reinen DAX war richtig (#59–#61). Trotzdem landen die Richtungsprädiktoren
weiterhin beim Up-Bias (#63: b 15–16/16 Folds kollabiert; Live-Trefferquote 63 % = immer „steigt“). Das
deckt sich mit dem Forschungsstand: Die tägliche bis wöchentliche **Richtung** eines Index ist kaum
vorhersagbar (OOS-R² ≈ 0 bis 1 %). Seine **Volatilität** ist dagegen gut vorhersagbar: Auf unseren
eigenen DAX-Daten hat ein simples HAR-Modell ein OOS-R² ≈ 0,50 (§2.2). Mehr DAX-Daten für denselben
LSTM-Richtungsprädiktor bringen wenig Fortschritt. Mehr DAX-Historie ist trotzdem sehr wertvoll, aber
**für die Evaluation, nicht fürs Training.** Das 69-Monats-Fenster von #63 kann statistisch keinen
realistischen Vorteil nachweisen (SE monatlicher Sharpe ≈ 0,12, also ≈ 0,42 annualisiert).

**Empfehlung, in einem Satz:** Daten zuerst dort einsetzen, wo sie nachweislich Information tragen,
also bei Volatilität und Risiko für die Hebelwahl und bei langer Historie für die Teststärke. Erst danach,
gated, wenige gut belegte Cross-Asset-Features für die Richtung testen (Variance Risk Premium,
US-Lead-Lag, Breite und Korrelation der Konstituenten). Pooling als reiner Sample-Multiplikator ist der
letzte und optionalste Schritt.

**Direkte Antworten auf die drei Fragen:**

| Frage | Antwort | Begründung (Kurzfassung) |
|---|---|---|
| Andere Indizes? | **Ja, als Features (Phase 2). Als gepoolte Trainingssamples nur gated in Phase 3.** | Lagged US-Renditen sagen nachweislich andere Märkte vorher (Rapach/Strauss/Zhou 2013, monatlich). Pooling bringt bei ρ≈0,8 nur ≈1,9× effektive Samples für 5 Märkte (Pitfall 3) und ändert nichts am Zielgrößenproblem. |
| Mehr DAX-Konstituenten? | **Ja, aber als Breite-, Dispersions- und Korrelations-Features fürs Indexsignal (Phase 2). Nicht als Panel für einen Richtungs-LSTM.** | Der Querschnitts-Edge der Literatur (GKX 2020, Fischer/Krauss 2018) ist ein *Relativ*-Edge zwischen Aktien. Wir handeln nur DAX-KOs, können ihn also nicht ernten. Die durchschnittliche Korrelation sagt die Indexrendite vorher (Pollet/Wilson 2010). |
| State of the Art? | **Bei Indexrichtung: wenig Fortschritt. Bei Volatilität: HAR schlägt ML weiterhin. Foundation-Modelle zero-shot: ≈ Münzwurf.** | Rahimikia et al. 2025: Chronos/TimesFM zero-shot mit negativem R² und ≈50 % Richtung. Audrino/Chassot 2024: HAR schlägt ML bei RV. Der reale Edge der Praxis liegt in Vol-Skalierung, Trendfolge über viele Märkte und Querschnittsmodellen. |

**Phasenplan (Details in §6):**

| Phase | Zeitrahmen | Inhalt | Neue Daten | Kosten | Gate zur nächsten Phase |
|---|---|---|---|---|---|
| **0 – Quick Wins** | diese Woche, ~2–3 Tage | Produktion und Stride-Bug reparieren. Benchmark-Protokoll um die richtigen Baselines ergänzen. HAR-RV-Baseline aus vorhandenen Stundendaten bauen. Einmal-Backfill (^GDAXI 1987+, VIX, EURUSD, Bund, 5 Indizes) in Postgres mit Coverage-Gates. | nur frei | 0 € | Protokoll steht, Backfill validiert (Overlap-Korrelation ≥ 0,999 mit Dukascopy) |
| **1 – Risiko statt Richtung** | 2–4 Wochen | Hebel bzw. Positionsgröße über den Vol-Forecast steuern, Richtungssignal unverändert. Evaluation auf 1995–2026 statt 2020–2026. | keine weiteren | 0 € | vorregistrierte Risiko-Kriterien erfüllt (§6.2) |
| **2 – Information statt Menge** | 4–8 Wochen | ≤ 8 vorregistrierte Cross-Asset-Features (VRP, US-Lag, Konstituenten-Breite/-Korrelation, Term/Credit Spread) in einem bewusst einfachen Modell, mit dem LSTM-Signal als ein Feature. | Konstituenten (40 + historische), VDAX | 0–30 $ | Brier-Skill vs. Klimatologie > 0 (CI) und Agent-Level-Gewinn (CI) |
| **3 – Pooling/Universum (optional, gated)** | Quartal | (a) gepoolte Policy oder gepooltes Pretraining über ~10 Indizes, nur auf DAX evaluiert; (b) Entscheidung über Single-Stock- bzw. Fremdindex-KOs | Index-Futures/-Indizes | 0–30 $/Monat | — |

**Was sich am Erfolgskriterium ändert:** Bisher hieß das Ziel „Richtung besser vorhersagen“. Neu heißt es:
**ein besseres risikoadjustiertes Ergebnis als Buy-and-Hold *auf gleichem Hebel bzw. gleicher Vol*, über ein
Testfenster, das lang genug ist, um es nachzuweisen.** Die aktuelle Agent-Konfiguration ist laut #63 im
Wesentlichen ein Long/Short-Schalter auf maximalem Hebel, der 70–76 % der Tage long ist. Gegen diese naive
Strategie muss jede Verbesserung gemessen werden. Gegen 1× Buy-and-Hold allein reicht das nicht.

---

## 2. Diagnose: Ist Datenmenge der Engpass, oder die Zielgröße?

### 2.1 Was die eigenen Befunde sagen

- **Die Mengenhypothese wurde getestet und hat sich nur teilweise bestätigt.** #57: b1 ValHR 0,479 → 0,560
  mit 67× Daten. Aber im Walk-Forward von #63 kollabieren b-Folds trotzdem zu 15–16/16 (Up-Share 0,54–0,66,
  AUC ≈ 0,53). Mehr Daten haben aus „schlechter als Zufall“ „Bias-Emitter mit leichtem Ranking-Signal“
  gemacht, aber keinen Prädiktor mit eigenständigem Timing-Wert.
- **Kollaps auf den Bias ist bei diesem Ziel die *optimale* Lösung, kein Bug.** Wenn das bedingte
  Erwartungs-Signal winzig ist (R² ≪ 1 %), minimiert ein MSE-Regressor auf den Preispfad seinen Verlust
  durch eine Vorhersage nahe dem unbedingten Drift. Genau das ist der „Kollaps“ aus #1/#14/#18/#63. #16
  zeigt, dass die Pipeline ein echtes Signal lernen *kann*. Es fehlt also das Signal, nicht die Fähigkeit.
- **63 % Live-Trefferquote = Always-Up-Baseline.** Auf dem Dukascopy-DAX 2012–2026 gilt: P(Tag positiv)
  = 0,534, P(5 Tage positiv) = 0,570, P(20 Tage positiv) = 0,603 (§2.2). Jede Trefferquote muss gegen die
  *horizontspezifische* Basisrate gemessen werden (Brier-Skill-Score gegen Klimatologie), nicht gegen 50 %.
- **Der Agent ist faktisch „Long auf max. Hebel mit gelegentlichem Flip“.** #63: oberste Hebelstufe an
  89–92 % der Tage, ≈3× Index-Vol. Der Mehrertrag (+2,3/+4,1 %/Monat) kommt hauptsächlich aus dem Hebel in
  einem Markt, der sich verdoppelt hat. Das Interessanteste an #63 ist das niedrige β (0,14–0,20) bei
  Alpha-t 2,0–2,8 (unkorrigiert). Es ist suggestiv, aber nicht belegt.

### 2.2 Zwei Nachrechnungen auf vorhandenen Daten (heute, Skript im Scratchpad, nicht im Repo)

Datenbasis: `data/intraday_price_downloads_dax/2026-10-11 … 2012-06-14 to 2026-10-09.csv` (Dukascopy,
09–17 Uhr, 3.681 Handelstage).

| Messung | Ergebnis | Bedeutung |
|---|---|---|
| Autokorrelation Lag 1 der Tagesrendite | −0,015 | Richtung ≈ unvorhersagbar aus eigener Historie |
| Autokorrelation Lag 1 der \|Tagesrendite\| | +0,192 | Volatilität ist stark persistent |
| **HAR-Modell (log RV aus Stundenrenditen, d/w/m), expandierend OOS 2016–2026, Ziel: mittlere log-RV der nächsten Woche** | **OOS-R² ≈ 0,50** gegen den expandierenden Mittelwert | Vol-Forecasts tragen rund 50 % erklärte Varianz. Richtungs-Forecasts tragen < 1 %. |
| Trendfolge nur auf DAX (Vorzeichen 20 Tage → nächste 5 Tage) | Trefferquote 0,483, Korrelation −0,047 | Einzelmarkt-Trendfolge auf kurzer Frist ist hier ohne Edge. TSMOM lebt von Diversifikation über viele Märkte und von 1–12-Monats-Horizonten. |
| Vol-Targeting 1× DAX (EWMA-60, Ziel 18 %, Cap 1×), 2013–2026 | ann. Sharpe 0,515 vs. B&H 0,559; MaxDD −30 % vs. −40 % | **Vol-Targeting verbessert auf dem DAX in diesem Sample *nicht* den Sharpe, wohl aber den Drawdown.** Das deckt sich mit der Kritik von Cederburg et al. (§3.4). |
| Konstanter Tageshebel 3×/5×, 2020-11–2026-07 | CAGR 38 %/49 % bei 50 %/84 % Vol (1×: 15 %/17 %) | Die Volatility Drag ist bei 5× bereits erheblich. Optimaler Hebel ist eine Funktion von σ², also genau der vorhersagbaren Größe. |

Die Zahlen sind Einmal-Rechnungen ohne Kosten und Finanzierung, nicht nach `holdout_protocol.py`
gelaufen. Sie gehören deshalb **nicht** in den Ledger, bis Phase 0/1 sie protokollkonform reproduziert.

### 2.3 Das unterschätzte Problem: Teststärke

Ein Großteil des „Datenproblems“ betrifft die **Evaluation**, nicht das Training:

- **Sharpe-Differenzen.** Der SE eines annualisierten Sharpe ist ≈ 1/√(Jahre). Bei 5,75 Jahren
  (#63) sind das ≈ 0,42 annualisiert, also ≈ 0,12 monatlich, wie in #63 gemessen. Eine *echte* Verbesserung
  um 0,3 annualisierten Sharpe (für Retail viel) braucht ≈ (1,96/0,3)² ≈ **43 Jahre** für einen
  Einzeltest. Gepaarte Tests helfen, wenn die Arme korreliert sind, aber nur um einen Faktor.
- **Trefferquoten.** SE = √(p(1−p)/n). Für nicht überlappende Wochen gilt: seit 2012 n ≈ 730 → SE 1,8 pp;
  seit 1987 n ≈ 2.000 → SE 1,1 pp. Ein realistischer Richtungs-Edge von 1–2 pp über der Basisrate ist mit
  2012+-Daten **nicht nachweisbar**, mit 1987+-Daten gerade an der Grenze.
- **Konsequenz.** ^GDAXI ab 1987 ist der wichtigste einzelne Daten-Hebel, weil er das OOS-Fenster von
  2020–2026 auf ≈1995–2026 verlängert (SE annualisiert ≈ 0,18). Zusätzliche Trainingssamples sind dabei
  nur der zweite Grund. Außerdem kommen Regime ins Testfenster, die 2020–2026 fehlen: 2000–03, 2008,
  2011, 2015/16. Das adressiert direkt Caveat 3 von #63 (nur ein Bullenmarkt).

### 2.4 Was ein erfahrener Quant an der Problemformulierung ändern würde

1. **Richtung und Größe trennen.** Für Positionsgröße und Hebel einen Vol-Forecast nehmen (HAR-RV oder
   GARCH). Er ist robust, interpretierbar und hat in unseren Daten R² ≈ 0,5. Bei KO-Zertifikaten zählt das
   doppelt: Geometrisches Wachstum ≈ L·μ − L²σ²/2, und die Knock-out-Wahrscheinlichkeit hängt direkt an
   σ·√T relativ zum KO-Abstand.
2. **Für die Richtung einen starken, einfachen Prior verwenden** (langfristiger Equity-Drift oder Long-Bias)
   und ihn nur kippen, wenn ein *kalibriertes* Signal es rechtfertigt. Das ist eine bewusste
   Klimatologie-Baseline plus Tilt, statt den Bias implizit im Kollaps zu verstecken.
3. **Zielgröße umstellen.** Weg von „MSE auf Preispfad“ und hin zu (a) Klassifikation relativ zur
   Basisrate bzw. Brier-Skill oder (b) direkter Positions-Ausgabe mit Sharpe-Loss und Vol-Skalierung (Deep
   Momentum Networks, Lim/Zohren/Roberts 2019). Variante (b) braucht viele Märkte, um zu funktionieren. Erst
   dort wird Pooling methodisch sinnvoll (Phase 3).
4. **Die LSTM-Prädiktoren als Features behandeln, nicht als Orakel.** Eine einfache, robuste Policy
   (regularisierte Logit-Regression oder flache Regel) über wenige Inputs, darunter das LSTM-Signal,
   vermeidet die Selektions-Varianz der bisherigen Grid-Searches (#54: Rauschhürde SE·√(2 ln N)).
5. **Der Querschnitt ist der Ort, an dem ML nachweislich Geld verdient** (GKX 2020: Long-Short-Decile-Sharpe
   1,35 annualisiert; Rahimikia 2025: hohe Long-Short-Sharpes über tausende Aktien, vor Kosten). Für ein
   Projekt, das nur einen Index handelt, ist das nicht direkt nutzbar. Es ist aber das stärkste Argument
   für eine spätere Universumserweiterung (Phase 3b).

---

## 3. Stand der Forschung 2023–2026 (verdichtet)

### 3.1 Vorhersagbarkeit von Indexrenditen: niedrig, gut quantifiziert

- **Goyal/Welch (2008) und Goyal/Welch/Zafirov (RFS 2024):** Von 29 neueren und 17 klassischen
  Equity-Premium-Prädiktoren hat mehr als ein Drittel nicht einmal in-sample Signifikanz. Von den übrigen
  ist die Hälfte OOS schwach. Nur wenige Variablen funktionieren in- und out-of-sample.
- **Größenordnung:** Monatliche OOS-R² von 0,5–1 % gelten bereits als ökonomisch relevant (Campbell/Thompson
  2008). Täglich liegt man praktisch bei 0. GKX 2020 erreicht auf Einzelaktienebene ≈ 0,4 % pro Monat mit
  neuronalen Netzen (94 Charakteristika, ~30.000 US-Aktien 1957–2016). **Wichtigster Punkt:** Diese Zahlen
  stammen von Teams mit Jahrzehnten an Panel-Daten. Ein Einzelindex-LSTM mit Preis-only-Input sollte
  realistisch *weniger* erwarten.
- **Erreichbare Trefferquoten** (abgeleitet, schwache Evidenz): Bei R² ≈ 1 % entspricht ein Richtungs-Edge
  grob 1–3 pp über der Basisrate. Das ist kompatibel mit den fold-validierten Dir-AUCs von 0,56–0,61 in
  `MULTI_FEATURE_VOLUME_AGENDA.md`, die aber den Drift einschließen.
- **Lead-Lag:** Rapach/Strauss/Zhou (JF 2013): Lagged US-Monatsrenditen sagen Renditen in vielen anderen
  Industrieländern signifikant vorher, umgekehrt nicht. Auf Tagesebene ist der direkte US-Close → DAX-Open-
  Effekt durch Futures weitgehend arbitriert. Was übrig bleibt, ist eher die *langsame* Diffusion auf
  Wochen- bis Monatsfrist. Das passt zum d-Horizont.
- **Breite und Korrelation:** Pollet/Wilson (JFE 2010): Die durchschnittliche Korrelation täglicher
  Einzelaktienrenditen sagt die Marktüberrendite des Folgequartals vorher. Das ist ein direkter Grund, die
  DAX-Konstituenten zu laden, und zwar als *Feature*.
- **Variance Risk Premium:** Bollerslev/Tauchen/Zhou (RFS 2009): implizite minus realisierte Varianz sagt
  Aktienrenditen auf Quartalshorizont vorher. Für den DAX braucht man dafür VDAX + DAX-RV, beides
  beschaffbar. **Evidenz für den DAX speziell: nicht verifiziert** → Phase-2-Hypothese, keine Annahme.

### 3.2 Zeitreihen-Foundation-Modelle (Chronos, TimesFM, Moirai, Lag-Llama, TimeGPT, Kronos)

- **Rahimikia/Ni/Wang (arXiv 2511.18578, 2025)**, die bisher umfassendste Evaluation (≈2 Mrd.
  Beobachtungen, 8 Märkte inkl. Deutschland, tägliche Überrenditen):
  - *Zero-shot:* Chronos-large R² −1,37 % und ≈51 % Richtung; TimesFM-500M R² −2,80 % und ≈50 %.
  - *Fine-Tuning:* „limited improvements“, schließt die Lücke zu den Benchmarks nicht.
  - *Pretraining from scratch auf Finanzdaten* hilft deutlich, bleibt aber hinter CatBoost zurück
    (R² −0,10 %).
  - Die hohen Long-Short-Sharpes (5–7) sind **Querschnitts**-Portfolios über tausende Aktien vor Kosten,
    kein Index-Timing.
- **Noguer i Alonso/Franklin (arXiv 2606.27100, 2026)** testen TimeGPT, TimesFM-2.5, Moirai-2.0 und
  Chronos-2 auf 5 US-Aktien. Fazit: TSFMs sind „useful practical priors“ in Low-Data-Settings, aber „not
  universal engines for statistically reliable alpha generation“.
- **Kronos (arXiv 2508.02739, NeurIPS 2025)** ist auf K-Linien von 45 Börsen vortrainiert und berichtet
  starke Forecasting-Ergebnisse. **Eine unabhängige Replikation auf Index-Timing nach Kosten liegt mir nicht
  vor.** Schwache Evidenz.
- **Schluss fürs Projekt:** Zero-shot-TSFMs sind als Produktionsprädiktor nicht sinnvoll. Als *kostenloser
  Benchmark-Arm* in Phase 2 lohnen sie sich (ein Nachmittag Aufwand), weil sie eine billige Kontrolle
  liefern, ob unser LSTM wenigstens einen generischen Prior schlägt.

### 3.3 Deep Learning auf Zeitreihen im Trading: wo es funktioniert

- **Lim/Zohren/Roberts (JFDS 2019), Deep Momentum Networks:** Ein LSTM gibt direkt Positionen aus, mit
  Sharpe-Loss und Vol-Skalierung (Ziel 15 %, EWMA-60). Universum: 88 Futures 1990–2015. Sharpe 2,8 vs.
  TSMOM 1,2–1,4 und Long-only 0,74. **Nach Kosten bricht das ohne Turnover-Regularisierung ein**: bei 10 bp
  Sharpe −5,3, mit Regularisierung 0,91.
- **Saly-Kaufmann/Wood/Calliess/Zohren (arXiv 2603.01820, 2026):** Großer Benchmark auf Tagesfutures
  2010–2025. Zeitreihen-spezifische Architekturen (VSN+LSTM, xLSTM) schlagen lineare Baselines. Getestet
  wird *über viele Märkte*.
- **Pollok/Robik (arXiv 2607.00475, 2026):** End-to-End-Policies auf 16 CME-Futures schlagen einfache Regeln
  „selektiv, nicht uniform“. Der Transformer gewinnt nach Kosten wegen weniger Trades.
- **Fischer/Krauss (EJOR 2018):** Ein LSTM auf S&P-500-Konstituenten erzielt 0,46 %/Tag vor Kosten
  1992–2009. **Ab 2010 schwankt die Profitabilität um null nach Kosten.** Der Edge war im Kern
  Short-Term-Reversal im Querschnitt.
- **Muster:** Wo DL im Trading funktioniert, (i) trainiert es über *viele* Instrumente, (ii) gibt es
  Positionen statt Preise aus, (iii) skaliert es mit Vol, und (iv) ist es kostenempfindlich. Unser Setup
  erfüllt (iii) nicht und (i)/(ii) ebenfalls nicht.

### 3.4 Volatilitätsprognose und Vol-Skalierung

- **HAR-RV (Corsi 2009)** bleibt der Standard. **Audrino/Chassot (arXiv 2406.08041, 2024):** Auf 1.455 Aktien
  schlägt HAR die ML-Gegenstücke konsistent, wenn beide nur RV und VIX nutzen und HAR mit optimierten
  Rolling-Windows geschätzt wird. Mit HARQ (Bollerslev/Patton/Quaedvlieg 2016) gibt es eine messfehler-
  bereinigte Variante, die ebenfalls einfach ist.
- **Vol-Targeting bei Aktien:** Harvey et al. (JPM 2018), 60 Assets ab 1926: Sharpe bei Aktien 0,40 →
  0,48–0,51 mit Vol-Skalierung, und die Left-Tail-Events werden deutlich milder. Moreira/Muir (JF 2017):
  Vol-managed Faktorportfolios zeigen höhere Sharpes. **Gegenevidenz:** Cederburg/O'Doherty/Wang/Yan (JFE
  2020) finden OOS über 104 Strategien keinen Sharpe-Gewinn. Barroso/Detzel (2021): Kosten fressen den
  Gewinn.
- **Unsere eigene Nachrechnung (§2.2) liegt auf der skeptischen Seite:** Auf dem DAX 2013–2026 brachte
  Vol-Targeting keinen Sharpe-Gewinn, aber −10 pp Max-Drawdown. **Ehrliche Erwartung für Phase 1:** Der
  Gewinn liegt primär im Risiko (Drawdown, KO-Ereignisse, Volatility Drag bei hohem Hebel), nicht im Sharpe.
  Für ein Produkt mit 5× Hebel und Knock-out ist das allerdings der wichtigere Gewinn.
- **Vorhandener Projektbefund, ehrlich eingeordnet:** #15 (Vol-Regime-Hebel-Cap) wurde *rejected*. Das
  passierte aber auf dem ETF-Proxy (0,805-korreliert, #59), mit einem statischen Signal, einem
  Schwellen-Cap statt kontinuierlicher Größe und ohne echte RV aus Stundendaten. Laut der CLAUDE.md-Regel
  („negatives Urteil unter veralteter Konfiguration schließt die Frage nicht“) ist die Frage damit **nicht
  geschlossen**. #6 (Vol-*Auxiliary-Head* für die Richtung) ist eine andere Frage: Er nutzt Vol als
  Hilfsziel für die Richtung, nicht als Größensteuerung.

---

## 4. Datenoptionen, einzeln bewertet

Skala Info-Gewinn: ●●● hoch / ●● mittel / ● gering / ○ vermutlich null. Aufwand bezieht sich auf diese
Codebasis (`StockPriceDataManager` ist single-ticker, Pitfall 9; die Postgres-Tabelle `interpolated_prices`
ist bereits ticker-keyed).

| # | Option | Info-Gewinn | Hauptrisiken / Look-ahead | Kosten | Aufwand | Urteil |
|---|---|---|---|---|---|---|
| D1 | **^GDAXI täglich ab 1987** | ●●● für *Evaluation*, ●● für Training c/d | yfinance-Ausfälle (#62: 7 Wochen still). Schluss 17:30 vs. Entscheidung 16:00 (siehe unten). Vor 1999 DM-Ära ohne Einfluss auf Indexpunkte. | 0 € (yfinance) oder ~20 $ einmalig (EODHD) | 1–2 Tage Backfill + Validierung. Daily-Env-Modus 2–4 Tage | **Phase 0/1, höchste Priorität** |
| D2 | **Dukascopy E_DAAX außerhalb der Xetra-Zeiten** (bereits gezogen: 80.392 Rohbars, nur 32.626 im Cash-Fenster genutzt) | ●● (Overnight-Reaktion auf US-Session, ohne Zeitzonen-Join) | CFD ≠ Index (aber Overlap-Korrelation 0,9998, #57); dünne Nachtstunden | 0 € | < 1 Tag | **Phase 2-Feature, praktisch geschenkt** |
| D3 | **Realized Vol aus Dukascopy-Stunden** | ●●● für Sizing (R² ≈ 0,5) | keine (eigener Markt, Ex-post-RV sauber datierbar) | 0 € | 1 Tag (HAR-Modul) | **Phase 0/1** |
| D4 | **VIX (FRED `VIXCLS`, ab 1990), VDAX(-NEW) (STOXX/Deutsche Börse; VDAX ab 1992, VDAX-NEW ab 2005, seit 2024 als „VDAX“ geführt)** | ●● (VRP, Regime) | VIX schließt 22:15 CET → für DAX-Entscheidung D nur VIX(D−1) nutzen. VDAX-Bezugsquelle muss stabil sein. | 0 € | 1 Tag | **Phase 2** |
| D5 | **Zinsen/FX: Bund-Renditen und Term Spread (Bundesbank/ECB SDW), EURUSD (EZB-Referenzkurs 14:15 CET)** | ● bis ●● | EZB-Fixing 14:15 liegt vor 16:00 → am selben Tag nutzbar, aber explizit asserten. Kaum revidiert. | 0 € | 1 Tag | **Phase 2 (max. 2 Features)** |
| D6 | **Credit Spreads (ICE BofA Euro HY/IG OAS via FRED)** | ●● (bekannter Risk-Off-Prädiktor) | **Lizenz:** ICE hat die Historie auf FRED eingeschränkt (nicht verifiziert, ob noch voll). Alternative: iTraxx ist nur kostenpflichtig. | 0 € / unsicher | 0,5 Tage | Phase 2, nur wenn frei voll verfügbar |
| D7 | **DAX-Konstituenten als Breite/Dispersion/Korrelation** | ●● (Pollet/Wilson) | **Survivorship:** Point-in-time-Mitgliedschaft ist frei rekonstruierbar (STOXX „Historical Index Compositions“, ab 1987). Kurse ausgeschiedener Titel (Wirecard, Hoechst, Mannesmann, Dresdner, Schering, Linde AG …) fehlen bei yfinance. | 0 € (yfinance) bis ~20–30 $/Monat (EODHD) | 3–5 Tage | **Phase 2, mit Coverage-Gate ≥ 90 % Indexgewicht** |
| D8 | **DAX-Konstituenten als Panel-Trainingssamples für einen Richtungsprädiktor** | ● fürs *Index*-Signal | Survivorship wie D7. Querschnitts-Edge ist nicht handelbar (Pitfall 1). Aktien-Rendite ≠ Index-Rendite (idiosynkratisch). | wie D7 | 1–2 Wochen | **Nicht vor Phase 3** |
| D9 | **Andere Indizes als Features** (S&P 500, Nasdaq 100, Nikkei, Euro Stoxx 50; FTSE/CAC weniger) | ●● (US-Lag monatlich, Nikkei same-day) | **Pitfall 2 (Zeitzonen)** ist kritisch: US-Close(D) liegt nach DAX-16:00(D). Price- vs. Total-Return-Index (Pitfall 8). | 0 € | 2–3 Tage inkl. UTC-Assertions | **Phase 2** |
| D10 | **Andere Indizes als gepoolte Trainingssamples** | ● (eff. ≈1,9× bei 5 Märkten, ρ≈0,8) | Pitfalls 3, 4, 5, 7, 8 | 0 € | 1–2 Wochen | **Phase 3, gated** (= bestehender Gate in ARCH §7) |
| D11 | **FDAX-Futures-Historie** | ● (gegenüber D2 kaum Mehrwert) | Rollover-Adjustierung | Databento: Eurex erst **ab 2025-03**, 5 $/GB. Eurex/Deutsche Börse MDS-Historie: teuer | hoch | **Nicht tun**, D2 deckt den Bedarf |
| D12 | **Minutendaten** | ○ für Richtung, ● für RV (5-min-RV ist etwas präziser als Stunden-RV) | Microstructure-Rauschen | Dukascopy frei (Tick/Minute für E_DAAX) | 2–3 Tage | **Optional in Phase 1** nur als RV-Präzisierung, nie als Richtungsinput |
| D13 | **Makro mit Revisionen (PMI, IFO, BIP)** | ● | **Revisions- und Publikations-Look-ahead**, Vintage-Daten nötig | 0 € (ALFRED nur für US) | hoch | **Nicht tun** (siehe §8) |

**Zu D1, der Zeitpunkt-Mismatch:** Die Live-Entscheidung fällt um ~16:00, der ^GDAXI-Tagesschluss um 17:30.
Ein Daily-Backtest auf Schlusskursen handelt also mit 1,5 h mehr Information und zu einem anderen Preis.
Lösung: Für 2012+ beide Varianten rechnen (Stunden-Env 16:00 vs. Daily-Env Close) und die Differenz der
Agent-Kennzahlen als Bias-Schätzer berichten. Ist sie klein, gilt der Daily-Env 1987–2012 als zulässige
Approximation. Ist sie groß, dient 1987–2012 nur für Richtungs- und Vol-Metriken, nicht für Agent-PnL.

**Zu den Quellen (frei vs. bezahlt), konkret:**

| Quelle | Kosten | Zuverlässigkeit | Rolle |
|---|---|---|---|
| Dukascopy (`dukascopy-python`) | frei | im Projekt bewährt (#56/#57), kein Rate-Limit beobachtet | **Primär für DAX intraday + RV.** Sollte auch Live-Primärquelle werden (offen seit #62). |
| yfinance | frei | **unzuverlässig** (429, stiller Leer-Return 7 Wochen, #62) | Nur Einmal-Backfill mit Backoff + Overlap-Validierung, dann Cache in Postgres. Nie Single Source. |
| FRED / EZB SDW / Bundesbank | frei | offizielle APIs, stabil (EZB verifiziert in `DATA_SOURCE_MAP.md`) | VIX, Zinsen, FX, ggf. Credit |
| STOXX/Deutsche Börse (Kompositions-PDF, VDAX-Doku) | frei | offiziell | Point-in-time-Mitgliedschaft; VDAX-Historie |
| Twelve Data | frei 800 Calls/Tag | offizielle API | Fallback für Index-Dailies |
| **EODHD** | **19,99 $/Monat EOD All World; 29,99 $/Monat inkl. Intraday** | offizielle, lizenzierte API, 30+ Jahre EOD | **Einzige empfohlene Bezahlquelle:** 1 Monat für Einmal-Backfill + Cross-Check von yfinance. Delisted-XETRA-Abdeckung **vorher prüfen** (nicht verifiziert). |
| Databento (Eurex) | 5 $/GB | sehr hoch, aber Historie erst ab 2025-03 | nicht nötig |
| Bloomberg/Refinitiv/Eurex-Historie | 5-stellig/Jahr | Goldstandard | unverhältnismäßig |

---

## 5. Ehrlich zu #55: „Not pooling. More data.“

Die Entscheidung von #55 bleibt richtig, und dieser Vorschlag respektiert sie. Dafür müssen drei Dinge
auseinandergehalten werden, die im Gespräch oft unter „andere Indizes“ zusammenfallen:

| Variante | Was sie liefert | Verhältnis zu #55 | Bewertung |
|---|---|---|---|
| **Pooling als Sample-Multiplikator** (dasselbe LSTM sieht S&P-, Nikkei-, … Fenster) | mehr *Samples* derselben Sorte. Effektiv ≈1,9× bei 5 Märkten und ρ≈0,8 (Pitfall 3) | **Genau das hat #55 abgelehnt** | Bleibt abgelehnt **für das jetzige Richtungs-LSTM**. Grund: Das Problem ist nicht die Zahl der Samples, sondern dass das Ziel kaum Signal hat (§2). 1,9× mehr Samples eines Signals mit R²≈0 ergeben weiterhin ≈0. |
| **Andere Indizes als Features** (z. B. lagged S&P-Monatsrendite, Nikkei-Overnight) | mehr *Information pro DAX-Sample* | **Etwas anderes als #55.** Wird nicht von der Ablehnung erfasst, steht aber in ARCH §7 auf „not proposed“ (Feature-Lever de-priorisiert nach Volume-c-Negativ #9) | Volume hat für c geschadet, für d nach dem P1-Fix aber robust geholfen (#22). Damit ist die ARCH-§7-Begründung für d veraltet. **Empfehlung: in Phase 2 mit ≤ 8 vorregistrierten Features testen, nicht als Kanal ins LSTM, sondern in einem separaten einfachen Modell.** Das umgeht den Fan-in-Einwand aus `MULTI_FEATURE_VOLUME_AGENDA.md` §0. |
| **Pooling für eine Positions-Policy über viele Märkte** (Deep-Momentum-Stil) | Diversifikation der *Lernaufgabe*: die Policy lernt „Trend + Vol → Größe“ über 10–80 Märkte | betrifft #55 nur mittelbar | Das ist die einzige Form von Pooling mit robuster Literaturstütze (§3.3), weil die *Aufgabe* (Sizing/Trend) über Märkte hinweg ähnlich ist. **Phase 3, gated.** |

**Zur DAX-Konstituenten-Frage analog:** „Mehr große Unternehmen aus dem DAX“ als *Samples* für den
Index-Richtungsprädiktor ist Pooling unter anderem Namen, mit zusätzlichem Survivorship-Risiko. Als
*Features* (Anteil der Titel über 200-Tage-Linie, Querschnitts-Dispersion, durchschnittliche paarweise
Korrelation nach Pollet/Wilson, Up/Down-Volumen) ist es echte zusätzliche Information über den Index.
Diese Variante wird empfohlen.

---

## 6. Phasenplan im Detail

**Gemeinsames Evaluationsprotokoll für alle Phasen (erweitert #63, ersetzt es nicht):**
- Walk-Forward mit frischer Initialisierung pro Fold, `ReplayPredictor`, Produktions-Env und -Agent,
  synthetisches KO-Set. **Vorregistrierte Arme** mit `n_configs_evaluated` im Ergebnis. Jede Suche läuft
  ausschließlich über `holdout_protocol.py`.
- Gepaarter Bootstrap mit 20k Resamples über Monatsepochen, 2 Seeds. **Zusätzlich ein Block-Bootstrap
  (Blocklänge 3–6 Monate)**, weil iid-Monate bei Vol-Clustering zu enge CIs liefern.
- **Neue Pflicht-Baselines (Phase 0.3):**
  - D1: 1× Buy-and-Hold (wie bisher).
  - **D3: Buy-and-Hold auf dem durchschnittlichen Hebel des Testarms** (gleiche Brutto-Exposure). Nur so
    trennt man „Timing-Skill“ von „mehr Hebel im Bullenmarkt“.
  - **D4: Always-long in der obersten Hebelstufe** (approximiert den jetzigen Agenten, #63).
  - **D5: Vol-getargetetes Buy-and-Hold** (EWMA-60 oder HAR, Ziel = Vol des Testarms).
- **Kennzahlen:** Sharpe monatlich **und** annualisiert (#63 berichtet monatlich: 0,244 ≙ ≈0,85 ann.;
  B&H 0,198 ≙ ≈0,69), Max-Drawdown, **Anzahl Knock-outs**, CAGR (geometrisch, wegen Volatility Drag),
  Brier-Skill-Score vs. horizontspezifische Klimatologie für jeden Prädiktor.
- **Rauschhürde explizit:** Erwarteter Max-Sharpe aus N Rausch-Konfigurationen ist SE·√(2 ln N) (#54).
  Sie wird in jedem Ergebnis neben dem Messwert berichtet.

### 6.1 Phase 0: Quick Wins (diese Woche, ≈2–3 Personentage)

| # | Maßnahme | Daten | Aufwand | Erfolgskriterium | Status (2026-11-22) |
|---|---|---|---|---|---|
| 0.1 | Produktions-Crash-Schleife beheben (vermutlich wieder iCloud-Eviction oder leere Predictor-Liste, #62) und den **Stride-Bug aus #63 fixen** inkl. Regressionstest (Env-Fenster == native Kategorie-Fenster) | — | 0,5–1 Tag | Live-Prediction-Log schreibt wieder täglich; Stride-Test grün | **Stride erledigt** (#64). Crash-Schleife **wieder aufgetreten** (#75); Scheduler-Fixes in Review, nicht in Produktion (Stand 2026-11-22) |
| 0.2 | **Dukascopy als Live-Primärquelle**, yfinance als Sekundärquelle mit Abgleich (offen seit #62) | Dukascopy | 0,5 Tag | 2 Quellen, tägliche Divergenzwarnung > 0,5 % | **In Code erledigt** (#66, ADR-0003). Im Betrieb seit 2026-10-24 nicht bestätigt: Archiv und Postgres enden 2026-10-23 (#75) |
| 0.3 | Benchmark-Protokoll um D3/D4/D5, annualisierte Kennzahlen, KO-Zählung und Block-Bootstrap erweitern; **#63 damit neu auswerten** (keine neuen Modelle nötig, Replays existieren) | vorhanden | 0,5–1 Tag | Wir wissen, ob A mehr ist als „D4 mit Flips“ | **Erledigt** (#73/#74), aber nur als Per-Run-Skripte, noch nicht in `src/pipeline/` |
| 0.4 | **HAR-RV-Modul** (`src/pipeline/vol_forecast.py`): RV aus Stundenrenditen, HAR d/w/m, expandierende Schätzung, Forecast für 1/5/22 Tage; Vergleich gegen EWMA und GARCH(1,1) | Dukascopy (vorhanden) | 1 Tag | OOS-R² (log-RV, Woche) ≥ 0,4 und schlägt EWMA (QLIKE) | **Erledigt als Forschungscode** (`src/pipeline/vol_forecast.py`, #76), Gate 0.4 bestanden (#77). Nicht in `workflow.py` eingebunden |
| 0.5 | **Einmal-Backfill mit Validierung**: ^GDAXI daily 1987+, ^GSPC, ^NDX, ^N225, ^STOXX50E (Price und, wo möglich, Total Return), VIX (FRED), EURUSD (EZB), Bund 10J/2J (Bundesbank). Alles in Postgres, je mit `source`, `fetched_at`, Coverage-Report. **Validierungsgate wie #57 Phase A:** ^GDAXI vs. Dukascopy-Tagesschluss auf dem Overlap (Korrelation der Renditen ≥ 0,999, median \|rel. diff\| < 0,05 %) | frei | 1 Tag | Gate bestanden; Lücken- und Feiertagsreport pro Serie | **Teilweise**: ^GDAXI täglich 1987+ (#65), Leitzins und H/L (#76). VIX, EURUSD, Bund und Fremdindizes: im Repo nicht belegt |
| 0.6 | d-Volume nach 2026-08-06 = 0 beheben **oder** d ohne Volume zurückrollen (offen seit #63). Dukascopy-Tick-Volume ist eine andere Größe als ETF-Volumen (#61) | vorhanden | 0,5 Tag | `check_consistency` grün, kein Null-Volumen im Live-Fenster | **Offen**; Ablation ohne Ergebnis (#71) |

**Risiken Phase 0:** yfinance blockiert den Backfill (→ EODHD 1 Monat, ~20 $). Der Stride-Fix ändert das
Live-Signal massiv (Korrelation 0,23–0,65 laut #63), deshalb vor Live-Nutzung einmal das #63-Benchmark
unverändert neu laufen lassen. Das ist bereits als Next Step 2 in #63 notiert.

### 6.2 Phase 1: Risiko statt Richtung (2–4 Wochen)

**Hypothese H1:** Wenn bei unverändertem Richtungssignal die Hebelstufe aus dem Vol-Forecast statt aus der
Signalstärke gewählt wird, sinken Drawdown und KO-Ereignisse deutlich, ohne dass die geometrische Rendite
leidet.

**Experimente (vorregistriert, keine Suche; `n_configs_evaluated` = Zahl der Arme):**
1. **Arm A** (Produktion nach Stride-Fix) vs. **Arm A-VS**: gleiche Richtung, Hebel L = clip(σ_Ziel / σ̂_HAR,
   1, 5), gerundet auf die vorhandenen KO-Hebelbuckets. σ_Ziel wird *einmal* vorab festgelegt, z. B. = die
   Vol, die A im Mittel hatte. Dazu D1, D3, D4, D5.
2. **Arm A-KO:** zusätzlich KO-Abstands-Regel. Das Zertifikat wird so gewählt, dass P(Knock-out innerhalb
   des Haltehorizonts | σ̂) < 5 % ist (Brownian-Barrier-Approximation). Hier zahlt sich der Vol-Forecast bei
   KO-Produkten am direktesten aus.
3. **Verlängertes Testfenster:** c/d auf ^GDAXI daily ab 1987 (Training ab 1987, OOS ab ≈1995) mit einem
   Daily-Env-Modus. Zuerst den 16:00-vs.-Close-Bias auf 2012+ messen (§4, D1). b bleibt auf 2012+, weil
   Stundendaten erst dort beginnen.

**Erfolgskriterien (vorab festgelegt):**
- **Primär (Risiko):** A-VS vs. A: Max-Drawdown um ≥ 25 % relativ reduziert **und** KO-Ereignisse um
  ≥ 30 % reduziert, jeweils in beiden Seeds, bei ΔCAGR ≥ −1 pp/Jahr (Block-Bootstrap-CI-Untergrenze).
- **Sekundär (Sharpe):** ΔSharpe(A-VS − A) > 0 mit P(better) ≥ 0,9 in beiden Seeds. Das ist *kein* Gate,
  weil §2.2 und Cederburg et al. hier wenig erwarten lassen.
- **Kontrolle:** A-VS muss D5 (vol-getargetetes B&H) mindestens erreichen. Sonst trägt das
  Richtungssignal nichts bei, und die ehrliche Empfehlung lautet **„D5 handeln“**. Dieser Ausgang ist
  ausdrücklich zulässig.

**Aufwand:** HAR existiert nach 0.4. Für die Hebelregel im `MultiProductAgent` reicht 1 Tag. Der Daily-Env-
Modus für 1987+ braucht 3–5 Tage, das ist der größte Posten. Das synthetische KO-Set funktioniert ab 1987
mit `initialise_products_from_leverage`.

**Risiken:**
- Vol-Sizing reduziert in einem 2020–2026-artigen Bullenmarkt die Rendite. Deshalb ist das lange Fenster
  Pflicht, nicht optional.
- Die Hebelbuckets sind grob (1–5×), die Rundung frisst einen Teil des Effekts.
- #15 war negativ (siehe §3.4 für die Einordnung), deshalb wird Phase 1 nicht als „sicherer Gewinn“
  verkauft.

### 6.3 Phase 2: Information statt Menge (4–8 Wochen)

**Hypothese H2:** Eine Handvoll gut belegter, sauber zeitgestempelter Cross-Asset-Features enthält
Richtungsinformation auf dem d-Horizont (Wochen), die das Preis-only-LSTM nicht hat.

**Feature-Set, vorregistriert, max. 8**, jeweils mit UTC-Zeitstempel und einem `as_of < decision_ts`-Assert:

| Feature | Quelle | Beobachtbar vor 16:00 CET am Tag D? | Literatur |
|---|---|---|---|
| VRP_DAX = VDAX²(D−1) − RV_DAX(22d) | STOXX + Dukascopy | ja (D−1-Schluss) | Bollerslev/Tauchen/Zhou 2009 |
| VIX(D−1) bzw. VIX-Änderung 5 Tage | FRED | ja (US-Close D−1 = 22:15 CET D−1) | Regime |
| S&P-500-Rendite 1 Monat bis Close D−1 | yfinance/EODHD | ja | Rapach/Strauss/Zhou 2013 |
| Nikkei-Rendite Close D (08:00 CET) | yfinance | ja, same-day | Pitfall 2 |
| DAX-Overnight-Gap (17:30 D−1 → 09:00 D) aus Dukascopy-CFD | Dukascopy | ja | ex-post Informationsfluss |
| Durchschnittliche paarweise Korrelation der Konstituenten (63 Tage) | Konstituenten, point-in-time | ja | Pollet/Wilson 2010 |
| Breite: Anteil Konstituenten über 200-Tage-Linie | Konstituenten, point-in-time | ja | Praxis-Standard, schwächer belegt |
| Term Spread Bund 10J−2J | Bundesbank | ja (D−1) | Klassiker aus Goyal/Welch, schwach |

**Modell:** bewusst einfach. Regularisierte logistische Regression (oder flacher Gradient-Boosting mit
Monotonie-Constraints) auf „5- bzw. 20-Tage-Rendite > horizontspezifische Basisrate“. **Das bestehende
LSTM-Ensemble-Signal ist ein Feature unter mehreren.** Damit beantwortet Phase 2 nebenbei, ob das LSTM
über die Features hinaus etwas beiträgt. Die Features gehen *nicht* als zusätzliche Kanäle ins LSTM. Das
respektiert das Fan-in-/Sample-Argument aus `MULTI_FEATURE_VOLUME_AGENDA.md` §0 und den ARCH-§7-Punkt
„keine weiteren Raw-Input-Features ins Backbone“.

**Kontroll-Arme:**
- Klimatologie (nur Basisrate).
- Nur-LSTM.
- **Chronos-2 bzw. TimesFM-2.5 zero-shot** als generischer Prior. Ein Nachmittag Aufwand, Erwartung ≈ null.
- Jedes Feature einzeln als Ablation *nach* dem Hauptergebnis, post-hoc gekennzeichnet.

**Erfolgskriterien:**
- **Prädiktor-Ebene:** Brier-Skill-Score vs. Klimatologie > 0 mit Block-Bootstrap-CI-Untergrenze > 0 auf
  dem OOS-Fenster 1995/2000–2026 (abhängig von der Feature-Verfügbarkeit: VDAX-NEW ab 2005, sonst VIX).
- **Agent-Ebene:** Phase-1-Policy mit Phase-2-Richtung vs. Phase-1-Policy mit LSTM-Richtung, ΔSharpe
  P(better) ≥ 0,95 in beiden Seeds **oder** CI-Untergrenze > 0. Rauschhürde für N = Zahl der Arme wird
  berichtet.
- **Abbruchkriterium:** Wenn kein Feature-Set den Klimatologie-Brier schlägt, wird **„Richtung ist auf
  DAX-Index-Ebene mit freien Daten nicht prognostizierbar“** als Ledger-Befund festgehalten. Das System
  läuft dann mit Long-Bias + Vol-Sizing (Phase 1) weiter. Auch das ist ein valides Ende des Datenproblems.

**Aufwand:**
- Multi-Ticker-Fetcher als N einfache Instanzen in einem neuen kleinen Modul, nicht als Refactor von
  `StockPriceDataManager` (Pitfall 9): 2–3 Tage.
- Point-in-time-Konstituenten-Rekonstruktion aus dem STOXX-PDF: 2–3 Tage.
- Feature-Builder mit Zeitstempel-Asserts: 2 Tage.
- Modell und Protokoll: 3–5 Tage.

**Risiken:**
- Survivorship bei D7. Mitigation: Feature nur an Tagen berechnen, an denen ≥ 90 % des Indexgewichts
  Kursdaten haben, und ab 2000 starten, falls die Lücken vorher zu groß sind.
- VDAX-Bezugsquelle unklar. Fallback: VIX als VRP-Proxy, schwächer, weil US.
- Mehrfachvergleiche: Die 8 Features sind vorab fixiert, Ablationen sind post-hoc gekennzeichnet.

### 6.4 Phase 3: Pooling und Universum (optional, Quartal, nur bei bestandenem Phase-2-Gate oder klarer Entscheidung)

- **3a: Gepoolte Positions-Policy** im Deep-Momentum-Stil über ~10 Indizes bzw. Index-Futures (DAX, ESTX50,
  S&P, Nasdaq, Nikkei, FTSE, CAC, SMI, Hang Seng, ASX). Vol-normiert (Pitfall 4), Sharpe-Loss mit
  Turnover-Regularisierung (Lim et al.: ohne sie ist die Strategie nach Kosten tot), **evaluiert nur auf
  DAX** (Pitfall 1). Gate: vorher der bereits definierte billige Ein-Index-Pretraining-Test aus
  `ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §7 (S&P → DAX-d, muss Seed-Rauschen von 0,02–0,07 AUC schlagen).
- **3b: Universumserweiterung (geschäftliche Entscheidung, keine Forschungsfrage):** Single-Stock-KOs auf
  DAX-Titel oder KOs auf andere Indizes. Das ist der einzige Weg, den gut belegten Querschnitts-Edge
  (GKX, Fischer/Krauss) überhaupt zu ernten. Kosten: Spreads bei Single-Stock-KOs sind breiter, und
  `KOCertificateSet`, Onvista-Scraper und Wikifolio-Flow müssten parametrisiert werden. Laut
  `RESEARCH_ROADMAP.md` §4.4a ist das bereits „deferred“ und an das Scheitern von DAX-only gekoppelt. Genau
  dieser Trigger könnte nach Phase 2 eintreten.
- **3c: TSFM auf Finanzdaten vortrainiert** (Rahimikia et al.: from-scratch-Pretraining hilft deutlich). Nur
  wenn 3a zeigt, dass gepoolte Daten überhaupt helfen. Rechenaufwand erheblich, Evidenz Preprint-Niveau.

---

## 7. Mapping auf die Pitfalls aus `MULTI_INDEX_POOLING_AGENDA.md`

Pitfalls 1–10 wie dort. **Neu ergänzt:**
- **11:** Survivorship / Point-in-time-Mitgliedschaft.
- **12:** Vendor-Ausfall ohne Fehler (#62).
- **13:** Entscheidungszeitpunkt 16:00 vs. Datenstempel (Close 17:30).
- **14:** Regime-Konzentration im Testfenster.

| Option | Relevante Pitfalls | Mitigation |
|---|---|---|
| D1 ^GDAXI 1987+ | 12, 13, 14 | Overlap-Gate gegen Dukascopy. 16:00-vs.-Close-Bias auf 2012+ messen. Das lange Fenster *löst* Pitfall 14 teilweise. |
| D2 Dukascopy Extended Hours | 5, 13 | Nachtbars nicht interpolieren (`ffill(limit=1)` wie bisher). Overnight-Gap explizit als 17:30→09:00 definieren. |
| D3 Realized Vol | 13 | RV(D) nur aus Bars < 16:00 D bzw. aus D−1. Explizites Assert. |
| D4 VIX/VDAX | **2**, 5, 12 | Nur VIX(D−1) (Schluss 22:15 CET). US-Feiertage nicht füllen, sondern als fehlend führen. Zweitquelle FRED vs. yfinance. |
| D5 Zinsen/FX | 2, 7, 13 | EZB-Fixing 14:15 CET ist am Tag D zulässig, Assert. FX nur als Feature, nie zur Umrechnung von Renditen (Pitfall 7). |
| D6 Credit | 12 | Nur wenn Historie frei und vollständig, sonst weglassen. |
| D7 Konstituenten-Features | **11**, 5, 12 | STOXX-Kompositions-PDF → Point-in-time-Mitgliedstabelle. Coverage-Gate ≥ 90 % Indexgewicht. Start ab 2000 falls nötig. Xetra-Kalender. |
| D8 Konstituenten-Panel | **1**, **11**, 3, 4 | Nicht vor Phase 3. Nur DAX-Evaluation. |
| D9 Indizes als Features | **2**, 5, **8**, 12 | UTC-Stempel + `as_of < decision_ts`-Assert in Code (nicht Konvention). S&P nur bis Close D−1, Nikkei same-day. Price-Index-Varianten konsistent verwenden bzw. DAX-Drift explizit modellieren. |
| D10 Indizes gepoolt | **1**, **3**, **4**, 5, 7, **8**, 9, **10** | Effektives n berichten. Per-Markt-Vol-Normierung. Lokalwährungs-Logrenditen. N Instanzen statt Refactor. Kein Kontakt zum Live-Pfad bis bewiesen. |
| D11 FDAX | 5, 12 | Entfällt (nicht empfohlen). |
| D12 Minutendaten | 5 | Nur für RV, Microstructure-robuste Sampling-Frequenz (5 min). |
| TSFM-Benchmark | 10, 14 | Nur Benchmark-Arm, kein Live-Pfad. Pretraining-Daten der Modelle können das Testfenster enthalten (**Look-ahead durch Pretraining-Korpus!**). Deshalb nur Testfenster nach dem Trainings-Cutoff des Modells werten oder das Ergebnis als optimistisch kennzeichnen. |

---

## 8. Was wir bewusst *nicht* tun

1. **Kein größeres oder neues Backbone für die Richtung** (Transformer-Revisit, 256×4, CNN). Die Evidenz in
   ARCH §0.3/§7 ist eindeutig, und §3 dieses Dokuments zeigt, dass der Engpass nicht die Kapazität ist.
2. **Kein Pooling als reiner Sample-Multiplikator ins bestehende Richtungs-LSTM** (#55 bleibt in Kraft).
3. **Keine weiteren Kanäle ins LSTM-Backbone.** Neue Information geht in ein separates einfaches Modell
   (Phase 2).
4. **Keine Zero-shot-Foundation-Modelle als Produktionsprädiktor.** Rahimikia et al.: negatives R², ≈50 %
   Richtung.
5. **Keine Bezahldaten über ~30 $/Monat** (Bloomberg, Refinitiv, Eurex-Historie, Databento-Eurex mit
   Historie erst ab 2025).
6. **Keine Minutendaten als Richtungsinput.** Microstructure ist für eine Tagesentscheidung irrelevant.
7. **Keine Makrodaten mit Revisionen (PMI, IFO, BIP) ohne Vintage-Daten.** Look-ahead-Risiko, schwache
   OOS-Evidenz (Goyal/Welch/Zafirov).
8. **Kein News-/LLM-Sentiment** in diesem Plan. Die Evidenz für Index-Tagesrichtung nach Kosten ist dünn,
   und die Datenbeschaffung ist teuer und look-ahead-anfällig.
9. **Keine weitere Grid-Suche auf Schwellen, Gewichte oder Smoothing im Entscheidungs-Layer**, bevor
   Phase 1 läuft. #54 hat gezeigt, dass solche Suchen unter der Rauschhürde liegen.
10. **Kein RL-Training (DQN/PPO)** vor bestandenem Phase-2-Gate. Ein RL-Agent auf einem Signal ohne
    Information lernt den Drift, nur teurer.
11. **Kein Handel anderer Märkte** ohne explizite Geschäftsentscheidung (Phase 3b).
12. **Keine Bewertung gegen 1× Buy-and-Hold allein** mehr. Ab Phase 0 sind D3/D4/D5 Pflicht.

---

## 9. Wo die Evidenz schwach ist (bewusst markiert)

- **VRP und Konstituenten-Korrelation als Prädiktoren speziell für den DAX:** belegt für die USA
  (Bollerslev et al., Pollet/Wilson), für den DAX nicht verifiziert. Phase 2 *testet* das, statt es
  anzunehmen.
- **Vol-Targeting-Nutzen beim Sharpe:** umstritten (Harvey et al./Moreira-Muir vs. Cederburg et al.). Unsere
  eigene Kurzrechnung ist negativ für den Sharpe und positiv für den Drawdown. Phase 1 ist deshalb auf
  Risiko-Kriterien gegatet.
- **Foundation-Modelle 2025/26:** Die Belege stammen überwiegend aus Preprints. Kronos ist nicht unabhängig
  repliziert.
- **Datenquellen:** Ob EODHD delistete Xetra-Titel abdeckt, ob die ICE-Credit-Historie auf FRED noch frei
  vollständig ist und wie VDAX-NEW stabil bezogen werden kann, ist **nicht verifiziert**. Jeweils
  Einmal-Check in Phase 0/2 vor jedem Commitment.
- **Meine §2.2-Zahlen** sind Einmal-Rechnungen ohne Kosten, Finanzierung und KO-Mechanik. Sie sind
  richtungsweisend, nicht ledgerfähig.
- **#63s Alpha (t 2,0–2,8, β 0,14–0,20)** könnte ein echtes Timing-Signal sein, das durch Hebel-Rauschen
  verdeckt wird. Phase 0.3 (Arm D3/D4) ist der billigste Weg, das zu klären. Fällt der Befund dort positiv
  aus, verschiebt sich die Priorität von Phase 2 nach vorn.

---

## 10. Entscheidungen, die der Owner jetzt treffen sollte

| # | Entscheidung | Empfehlung |
|---|---|---|
| E1 | Erfolgsmaß umstellen auf „besser als Buy-and-Hold bei gleichem Hebel bzw. gleicher Vol, über ≥ 25 Jahre OOS“ | **Ja** |
| E2 | Phase 1 (Vol-Sizing, KO-Abstand) vor Phase 2 (neue Features) | **Ja** |
| E3 | ^GDAXI 1987+ inkl. Daily-Env-Modus (3–5 Tage Aufwand) | **Ja**, das ist der größte Teststärke-Gewinn |
| E4 | EODHD für 1 Monat (~20–30 $) als Backfill und Cross-Check | **Ja, falls** yfinance den Backfill blockiert oder Delisted-Titel für D7 gebraucht werden |
| E5 | Akzeptieren, dass „Richtung nicht prognostizierbar → Long-Bias + Vol-Sizing“ ein legitimes Endergebnis ist | **Ja**, vorab, damit Phase 2 nicht endlos verlängert wird |
| E6 | Universumserweiterung (Single-Stock- oder Fremdindex-KOs) | **Später**: erst nach dem Phase-2-Ergebnis |

---

## 11. Quellen

**Projektintern:** `FINDINGS_LEDGER.md` #1, #6, #9, #14–#16, #22, #25–#27, #49–#63;
`DATA_SOURCE_MAP.md`; `MULTI_INDEX_POOLING_AGENDA.md`; `MULTI_FEATURE_VOLUME_AGENDA.md` §0;
`ARCHITECTURE_IMPROVEMENT_PROPOSAL.md` §7; `RESEARCH_ROADMAP.md` §4.2, §4.4a, „Decisions Made“;
`data/backtests/2026-10-11 pure_dax_agent_benchmark/WRITEUP.md`.

**Indexrendite-Vorhersagbarkeit:**
- Goyal, Welch, Zafirov (2024): [A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction](https://www.sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction), *Review of Financial Studies* 37(11).
- Welch, Goyal (2008): [A Comprehensive Look at the Empirical Performance of Equity Premium Prediction](https://ivo-welch.info/home/card-eqpredict.html), *RFS*.
- Campbell, Thompson (2008): Predicting Excess Stock Returns Out of Sample, *RFS* 21(4) (OOS-R²-Konvention).
- Gu, Kelly, Xiu (2020): [Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398), *RFS* 33(5); Zusammenfassung: [Cambridge Judge](https://www.jbs.cam.ac.uk/2020/can-robots-beat-the-market/).
- Rapach, Strauss, Zhou (2013): [International Stock Return Predictability: What Is the Role of the United States?](https://academicnewsletter.sufe.edu.cn/info/360253), *Journal of Finance* 68(4).
- Pollet, Wilson (2010): [Average correlation and stock market returns](https://ideas.repec.org/a/eee/jfinec/v96y2010i3p364-380.html), *JFE* 96(3).
- Bollerslev, Tauchen, Zhou (2009): Expected Stock Returns and Variance Risk Premia, *RFS* 22(11).

**Foundation-Modelle:**
- Rahimikia, Ni, Wang (2025): [Re(Visiting) Time Series Foundation Models in Finance](https://arxiv.org/html/2511.18578v1), arXiv 2511.18578.
- Noguer i Alonso, Franklin (2026): [Pretrained Time-Series Foundation Models for Financial Return Forecasting](https://arxiv.org/pdf/2606.27100), arXiv 2606.27100.
- Shi et al. (2025): [Kronos: A Foundation Model for the Language of Financial Markets](https://arxiv.org/html/2508.02739v1), arXiv 2508.02739 / NeurIPS 2025.
- [Multivariate Financial Forecasting using the Chronos Time Series Foundation Models](https://arxiv.org/pdf/2605.21504), arXiv 2605.21504.

**Deep Learning / Trendfolge im Trading:**
- Lim, Zohren, Roberts (2019): [Enhancing Time Series Momentum Strategies Using Deep Neural Networks](https://arxiv.org/abs/1904.04912), *Journal of Financial Data Science*.
- Saly-Kaufmann, Wood, Calliess, Zohren (2026): [Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance](https://arxiv.org/abs/2603.01820), arXiv 2603.01820.
- Pollok, Robik (2026): [End-to-End Parametric Portfolio Policies for Cross-Asset Futures Timing](https://arxiv.org/abs/2607.00475), arXiv 2607.00475.
- Fischer, Krauss (2018): [Deep learning with long short-term memory networks for financial market predictions](https://cris.fau.de/publications/208534319), *EJOR* 270(2).
- Moskowitz, Ooi, Pedersen (2012): [Time Series Momentum](https://papers.ssrn.com/abstract=2089463), *JFE* 104(2).
- Hurst, Ooi, Pedersen (2017): [A Century of Evidence on Trend-Following Investing](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing), *JPM*.

**Volatilität:**
- Corsi (2009): [A Simple Approximate Long-Memory Model of Realized Volatility](https://academic.oup.com/jfec/article/7/2/174/856522), *J. Financial Econometrics* 7(2).
- Bollerslev, Patton, Quaedvlieg (2016): Exploiting the Errors: A Simple Approach for Improved Volatility Forecasting, *J. Econometrics* ([Übersicht](https://cris.maastrichtuniversity.nl/en/publications/exploiting-the-errors-a-simple-approach-for-improved-volatility-f/)).
- Audrino, Chassot (2024): [HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of Machine Learning](https://arxiv.org/abs/2406.08041), arXiv 2406.08041.
- Harvey et al. (2018): The Impact of Volatility Targeting, *JPM* ([Zusammenfassung Alpha Architect](https://alphaarchitect.com/volatility-targeting-improves-risk-adjusted-returns/)).
- Moreira, Muir (2017): Volatility-Managed Portfolios, *JF* 72(4); Cederburg, O'Doherty, Wang, Yan (2020): On the performance of volatility-managed portfolios, *JFE* ([Übersicht](https://academicnewsletter.sufe.edu.cn/info/355606)); DeMiguel et al. (2024): [A Multifactor Perspective on Volatility-Managed Portfolios](https://lbsresearch.london.edu/id/eprint/3716/), *JF*.

**Datenquellen:**
- STOXX: [Historical Index Compositions (DAX ab 1987)](https://www.stoxx.com/document/Indices/Common/Indexguide/Historical_Index_Compositions.pdf); [Guide to the VDAX Volatility Indices](https://www.stoxx.com/document/News/2020/June/Guide%20to%20the%20VDAX%20Volatility%20Indices_l_3_3_d_20200618.pdf); [DAX-Erweiterung auf 40 (2021)](https://deutsche-boerse.com/dbg-en/media/news-stories/press-releases/DAX-welcomes-ten-new-members--2766886).
- EODHD Preise: [Plans & Pricing](https://apis.io/plans/eodhd/eodhd-plans-pricing/) (19,99 $/Monat EOD All World; 29,99 $ inkl. Intraday).
- Databento: [Eurex now available](https://databento.com/blog/eurex-now-available) (Historie ab 2025-03); [Pricing](https://databento.com/pricing).
- Dukascopy (`dukascopy-python`), FRED, EZB Data Portal, Bundesbank-Zeitreihen: siehe `DATA_SOURCE_MAP.md` (im Projekt verifiziert 2026-08-10/12).
