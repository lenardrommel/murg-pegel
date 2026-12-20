# Pegel Mittlere Murg

Sammelt alle 15 Minuten die Pegelwerte der HVZ Baden-Württemberg, rechnet eine
Ensemble-Abflussvorhersage für die Mittlere Murg und schickt Push-Nachrichten,
wenn sich die Fahrbarkeit ändert. Angezeigt wird alles auf
<https://www.lenardrommel.com/murg/>.

**Abfluss Mittlere Murg = Pegel Schwarzenberg (Murg, 00079) + Pegel Schönmünzach (Schönmünz, 00170)**,
also ungefähr das Wasser am Einstieg Kirschbaumwasen.

## Ablauf

| Workflow | Wann | Was |
|---|---|---|
| `update.yml` | alle 15 min | HVZ lesen → `obs/<jahr>.csv` → Vorhersage → Verifikation → ntfy → `latest.json` |
| `calibrate.yml` | nachts 03:17 UTC | Modellparameter an gesammelte Messwerte anpassen → `params.json` |

Die Daten liegen auf dem Branch **`data`** (Ordner `murg/`). Die Website lädt
`https://raw.githubusercontent.com/lenardrommel/murg-pegel/data/murg/latest.json`.
Der Branch wächst um höchstens einen Commit pro Tag, weil jeder Lauf den Commit des Tages ergänzt.

## Vorhersagemodell

- HBV-artiges stündliches Niederschlag-Abfluss-Modell pro Teileinzugsgebiet
  (Schnee, Bodenfeuchte, schneller und langsamer Speicher, Dreiecks-Routing), siehe `pegel/model.py`.
- Antrieb: Open-Meteo, ICON-Ensemble (40 Läufe, 7 Tage); 92 Tage Vorlauf zum Einschwingen.
- Startparameter (`prior_params` in `config.json`) sind an MQ, MNQ und HQ2 der
  HVZ-Stammdaten über die Jahre 2022–2025 angepasst.
- **Datenassimilation:** Bei jedem Lauf werden die Speicher an die gemessenen Werte angeglichen
  (stündlich teilweise, zum Start vollständig). Die Vorhersage startet also beim gemessenen Wert.
- **Nachkalibrierung** ab 10 Tagen Messwerten, mit Zug zurück zu den Startwerten,
  solange die Datenbasis klein ist. Neue Parameter werden nur übernommen, wenn sie besser sind.
- **Verifikation:** Jede Vorhersage wird gespeichert und mit der Messung verglichen,
  zum Vergleich gegen „bleibt so“ (Persistenz). Das Ergebnis steht auf der Website.

## GP-Korrekturschicht (`pegel/gp.py`)

Ein Gauß-Prozess lernt den Fehler des HBV-Medians:
`y = log(Q_mess + 0,5) − log(Q_HBV + 0,5)`, abhängig von Vorlaufzeit, aktuellem Abfluss,
Trend, Abweichung des Modells vor der Angleichung, erwarteter Änderung, Ensemble-Streuung,
Regen bis zum Zieltermin, Regen der letzten 6 h und Temperatur (ARD-RBF-Kernel + Rauschen,
Hyperparameter per Marginal Likelihood mit analytischem Gradienten, L-BFGS-B).

- Jede stündliche Vorhersage legt ihre Merkmale in `gp_log.json` ab, nachts wird trainiert (`gp.json`).
- Zeitlicher Split 80/20 ohne Leckage; der GP wird nur übernommen, wenn er den HBV-Median auf
  den letzten 20 % um mindestens 3 % schlägt, und nur für die Vorlaufzeiten, bei denen er hilft.
- Pro Vorlaufzeit wird eine Zusatzstreuung kalibriert, damit das 80 %-Band ~80 % abdeckt.
- Mittelwert null als Prior: ohne passende Erfahrung korrigiert der GP nichts.
- Aktiv frühestens, wenn ≥ 200 auswertbare Paare vorliegen (etwa nach einer Woche Betrieb).

`tests/test_gp.py` prüft den Gradienten (finite Differenzen), ARD und das Zurückfallen auf null.

## Benachrichtigungen (ntfy)

1. App [ntfy](https://ntfy.sh) installieren (iOS/Android/Desktop).
2. Einen langen, zufälligen Topic-Namen wählen, z. B. `murg-` + `openssl rand -hex 12`,
   und in der App abonnieren.
3. Im Repo unter *Settings → Secrets and variables → Actions* das Secret `NTFY_TOPIC` setzen.

Nachrichten kommen bei Stufenwechseln (mit 1 m³/s Hysterese) und als Vorwarnung,
wenn ≥ 50 % der Ensemble-Läufe innerhalb von 48 h über 10 m³/s gehen (höchstens alle 18 h).
Schwellen und Regeln stehen in `pegel/config.json`.

## Lokal

```sh
python3 -m pegel.run --data data/murg          # ein Durchlauf
python3 -m pegel.calibrate --data data/murg    # Kalibrierung
```

Python ≥ 3.10, `pip install -r requirements.txt` (numpy, scipy).

## Quellen

- Pegeldaten: [HVZ Baden-Württemberg](https://www.hvz.baden-wuerttemberg.de/) (LUBW), Rohdaten ungeprüft.
- Wetter: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), DWD ICON.
- Fahrbarkeitsstufen: Richtwerte der Paddel-Community, u. a.
  [4-paddlers](https://4-paddlers.com/gewaesser/abschnitt/Murg/Mittlere_Murg-1001162.html).
