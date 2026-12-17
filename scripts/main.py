import jude as jd

# Forma la Giuria
judges = [
    jd.AzureOpenAI(deployment="gpt-6-astra", temperature=None),
]

# Definisci il prompt
prompt = jd.Prompt.default()

# Inizializzi le coppie
#data = jd.PairDataset.from_json("config.json")
data = jd.PairDataset.from_json("../data/pair.json")

# Imposta la giuria con i parametri
juries = jd.Evaluator(judges, prompt, labels=("PRE", "POST"), orders=("AB", "BA"), reps=1)

# Avvia la valutazione
run = juries.evaluate(data, out_dir="results") # crea la cartella con i JSON, token richiesti
res = run.stats() # opzionale: restituisce dettagli statistici sulle valutazioni, no token richiesti


# JuDE Score bidirezionale in res["gain_stats"] (almeno due coppie valide)
# JS = 10 * sign(mean_gain) * (s1 * s2 * s3)^(1/3)
# s1 = 1 − 2^(−|dz| / 0.5)
# s2 = 1 − 2^(log10(sign_p) / 1.301)
# s3 = 1 − 2^(−|mean_gain| / 0.5)
# Se mean_gain * (prob_pos − 0.5) < 0, discordant è True e s2 vale 0.

# Repeatability Score in res["repeatability"]. Per misurarlo imposta reps >= 2.
# RS = 10 * 2^(-gmd / h). Puoi variare h con run.stats(h=1.0) senza nuove chiamate.

#X Togliere Overall
#X Togliere leakage


#O Migliorare report.md generato
#O Aggiungere altre classi per chiamate LLM
#O Adattare la possibilità di inserire prompt di valutazione a scelta con relativi criteri
