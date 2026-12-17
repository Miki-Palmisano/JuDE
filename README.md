# JuDE

Confronta due report (es. PRE vs POST) con giudici LLM (GPT, Gemini) rispetto a un articolo di riferimento, usando **il tuo prompt di valutazione, senza modifiche** (`jude/prompts/evaluation.md`). Vengono sostituiti solo i quattro segnaposto (`{TASK_PROMPT}`, `{ARTICLE_TEXT}`, `{REPORT_A}`, `{REPORT_B}`).

## Uso

`evaluate` chiama ogni giudice su ogni coppia in ogni ordine e scrive in `out_dir`:
`config.json` (giudici senza chiavi, opzioni, hash del prompt), `prompt.md`, `runs/<giudice>/<coppia>__<ordine>__r0.json` (risposta completa e JSON letto, uno per chiamata), `results.json` (tutti i verdetti, con il sistema dietro REPORT A/B).
JuDE riutilizza le risposte valide in cache quando il prompt e la configurazione del giudice coincidono. Aumentando `reps` nella stessa cartella, esegue le ripetizioni mancanti e riprova eventuali errori. Usa `force=True` per rifare tutto o `limit=2` per una prova.

Opzioni di `Evaluator`: `labels`, `orders`, `reps`, `h`, `concurrency`, `max_retries`, `bootstrap`, `alpha`, `seed`. Per un altro modello basta una sottoclasse di `jude.Provider` con il metodo `complete(prompt)`.

Il prompt deve contenere `{TASK_PROMPT}`, `{ARTICLE_TEXT}`, `{REPORT_A}`, `{REPORT_B}` e chiedere il JSON finale con `report_A`/`report_B`.

## Dataset JSON
Ogni voce contiene `pair_id`, `task_prompt` (o `task_file`), `reference_file`, `first_file` e `second_file`.

## Output (`results/`)
`run.stats()` o `jude.analyze("scripts/results")` rigenerano `report.md` e i CSV dalle valutazioni salvate, senza chiamare i modelli.

- `scores_long.csv`, `scores.csv` e `summary.csv` riportano i punteggi a diversi livelli di dettaglio. `mean` è la media aritmetica delle dimensioni disponibili.
- `pair_gains.csv` e `gain_stats.csv` riportano le differenze tra i due sistemi e le relative statistiche, incluso il JuDE Score. `agreement.csv` misura la concordanza tra giudici sui guadagni di `mean` e `temporal`.
- `flags.csv` conserva le preferenze espresse dai giudici, tra cui `better_overall`, indipendentemente da `mean`. `flags_summary.csv` riepiloga le contraddizioni gravi.

## Bootstrap del JuDE Score

Per la giuria (`jury`), JuDE estrae con reinserimento le coppie di report e ricalcola su ogni campione sia il guadagno medio sia il JuDE Score completo. Usa gli stessi campioni per entrambi, anche con `reps=1`. Con i valori predefiniti (`bootstrap=5000`, `alpha=0.05`, `seed=0`) il report mostra il 2,5° e il 97,5° percentile nella colonna `JS bootstrap 95%`.

In `gain_stats.csv` e `res["gain_stats"]`, `js_ci_low_boot` e `js_ci_high_boot` delimitano l'intervallo del JuDE Score. `ci_low_boot` e `ci_high_boot` riguardano il guadagno medio. Servono almeno due coppie valide per dimensione. L'intervallo mostra quanto lo score dipende dalla scelta delle coppie e va interpretato con cautela su campioni piccoli.

## Repeatability Score (RS)

Con `Evaluator(..., reps=3)` ogni giudice valuta tre volte ciascuna coppia in ciascun ordine. Aumentare `reps` può richiedere nuove chiamate. Questo esempio rianalizza i risultati salvati a partire dalla radice del progetto.

```python
import jude as jd

res = jd.analyze("scripts/results", h=1.0)
print(res["repeatability"])
```

Il report e `repeatability.csv` riportano la stabilità dei voti per giudice, sistema e dimensione (`factual`, `temporal`, `central`, `language`, `mean`). Per ogni coppia e ordine JuDE calcola la differenza assoluta media tra tutte le coppie di ripetizioni valide (Gini's Mean Difference). AB e BA restano separati. Per `mean` si confrontano le medie delle singole ripetizioni.

- `n_valid` conta le combinazioni di coppia e ordine con almeno due voti validi. Si escludono valori mancanti e risposte ottenute con istruzioni correttive dopo un errore di parsing. Le vecchie esecuzioni prive di questa informazione si considerano a prompt invariato.
- `gmd` è la media delle GMD delle combinazioni valide, tutte con lo stesso peso. Se `n_valid=0` (ad esempio con `reps=1`), GMD e RS restano vuoti.
- `repeatability_score = 10 * 2 ** (-gmd / h)`. Voti identici danno 10. Il parametro `h` è positivo e finito e indica lo scarto medio in punti che dimezza lo score. Il valore predefinito è 1, circa metà di una fascia tipica della rubrica.

Puoi impostare `h` in `Evaluator` oppure sostituirlo solo per l'analisi corrente con `run.stats(h=0.5)` o `jd.analyze("scripts/results", h=0.5)`. Per confrontare giudici e prompt usa lo stesso `h`. Il calcolo riguarda i voti numerici di ciascun giudice e lascia invariati i verdetti e il JuDE Score.

## Note
- Le chiamate ai provider usano le SDK ufficiali (`openai` con `AzureOpenAI`, `google-genai`) ma non sono state provate con API reali; il resto è testato con un provider finto (`pytest`).
- Se manca una chiave o un parametro Azure/Gemini, il giudice lancia `ConfigError` subito alla creazione.
- Se il JSON finale non è valido il giudice viene richiamato (fino a `max_retries`).
