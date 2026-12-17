# JuDE

Confronta due report (es. PRE vs POST) con giudici LLM (GPT, Gemini) rispetto a un articolo di riferimento, usando **il tuo prompt di valutazione, senza modifiche** (`jude/prompts/evaluation.md`). Vengono sostituiti solo i quattro segnaposto (`{TASK_PROMPT}`, `{ARTICLE_TEXT}`, `{REPORT_A}`, `{REPORT_B}`).

## Uso

`evaluate` chiama ogni giudice su ogni coppia in ogni ordine e scrive in `out_dir`:
`config.json` (giudici senza chiavi, opzioni, hash del prompt), `prompt.md`, `runs/<giudice>/<coppia>__<ordine>__r0.json` (risposta completa e JSON letto, uno per chiamata), `results.json` (tutti i verdetti, con il sistema dietro REPORT A/B).
Le chiamate riuscite sono in cache: rilanciando sulla stessa cartella si ripetono solo gli errori (`force=True` per rifare tutto, `limit=2` per una prova). `rj.analyze("results/exp1")` rianalizza dalla sola cartella.

Opzioni di `Evaluator`: `systems`, `orders`, `reps`, `concurrency`, `max_retries`, `bootstrap`, `alpha`, `seed`. Per un altro modello basta una sottoclasse di `rj.Provider` con il metodo `complete(prompt)`.

Il prompt deve contenere `{TASK_PROMPT}`, `{ARTICLE_TEXT}`, `{REPORT_A}`, `{REPORT_B}` e chiedere il JSON finale con `report_A`/`report_B`.

## Dataset JSON
Ogni voce contiene `pair_id`, `task_prompt` (o `task_file`), `reference_file`, `first_file` e `second_file`.

## Output (`results/`)
`run.stats()` o `jude.analyze("scripts/results")` rigenerano `report.md` e i CSV dalle valutazioni salvate, senza chiamare i modelli.

- `scores_long.csv`, `scores.csv` e `summary.csv` riportano i punteggi a diversi livelli di dettaglio. `mean` è la media aritmetica delle dimensioni disponibili.
- `pair_gains.csv` e `gain_stats.csv` riportano le differenze tra i due sistemi e le relative statistiche, incluso il JuDE Score. `agreement.csv` misura la concordanza tra giudici sui guadagni di `mean` e `temporal`.
- `flags.csv` conserva le preferenze espresse dai giudici, tra cui `better_overall`, indipendentemente da `mean`. `flags_summary.csv` riepiloga le contraddizioni gravi.

## Note
- Le chiamate ai provider usano le SDK ufficiali (`openai` con `AzureOpenAI`, `google-genai`) ma non sono state provate con API reali; il resto è testato con un provider finto (`pytest`).
- Se manca una chiave o un parametro Azure/Gemini, il giudice lancia `ConfigError` subito alla creazione.
- Se il JSON finale non è valido il giudice viene richiamato (fino a `max_retries`).
