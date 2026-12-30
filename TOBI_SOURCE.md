# Customer support tickets

Source and attribution: Tobi-Bueck, customer-support-tickets
https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets
Original file saved as tobi_support_source.csv
https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/aa_dataset-tickets-multi-lang-5-2-50-version.csv

License: CC BY-NC 4.0 (attribution, noncommercial)
https://creativecommons.org/licenses/by-nc/4.0/

Run python prepare_tobi.py to recreate tobi_english_candidates.csv.
Changes: selected English body and queue columns, trimmed whitespace, excluded missing or empty values, excluded conflicting normalized descriptions, kept one row per remaining normalized description and renamed the columns Ticket Description and Ticket Type. No labels were reassigned.
Ticket Type here means routing queue. The ten queues differ from both earlier label sets. Some rows have ambiguous assignments. Evaluate before use.
