from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
source = pd.read_csv(root / "tobi_support_source.csv")
tickets = source.loc[source.language == "en", ["body", "queue"]].copy()
tickets = tickets.dropna()
tickets["body"] = tickets.body.str.strip()
tickets = tickets[tickets.body.ne("") & tickets.queue.str.strip().ne("")]
key = tickets.body.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
conflict = tickets.groupby(key).queue.transform("nunique") > 1
keep = ~conflict & ~key.duplicated() & key.ne("")
result = tickets.loc[keep].rename(columns={"body": "Ticket Description", "queue": "Ticket Type"})
result.to_csv(root / "tobi_english_candidates.csv", index=False)
print(len(tickets), conflict.sum(),len(result))
print(result["Ticket Type"].value_counts())
print(result.loc[result["Ticket Description"].str.contains("invoice",case=False),"Ticket Type"].value_counts())
