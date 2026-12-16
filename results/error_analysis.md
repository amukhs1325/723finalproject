# Error analysis

150 names from the lowest-loss medium checkpoints, labeled by hand without seeing the scorer's ruling.
Regenerate with `python scripts/error_sheet.py analyze`.

Rows: what the scorer ruled. Columns: what the labeler called the name. "Labeler agrees" counts
`good` for creative, `fragment` or `gibberish` for implausible, and `variant` for the four copy rulings.

| scorer ruling | names | good | variant | fragment | gibberish | real | other | labeler agrees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| copy | 10 | 0 | 10 | 0 | 0 | 0 | 0 | 100% |
| respelling | 25 | 18 | 5 | 0 | 1 | 1 | 0 | 20% |
| near_copy | 25 | 24 | 1 | 0 | 0 | 0 | 0 | 4% |
| derived | 25 | 22 | 1 | 0 | 2 | 0 | 0 | 4% |
| implausible | 35 | 13 | 0 | 0 | 22 | 0 | 0 | 63% |
| creative | 30 | 24 | 1 | 0 | 5 | 0 | 0 | 80% |

**scored creative, labeled otherwise (6 of 30):** ahangir (gibberish, near angir), yliedrum (gibberish, near aliem), 'arkuus (gibberish, near markous), tr'gadin (gibberish, near arkadin), urtryah (gibberish, near azaryah), edryn (variant, near edren)

**ruled implausible, labeled good (13 of 35):** alsuty (good), allien (good), fennha (good), hirv (good), klal (good), king (good), rewwyn (good), ferzlai (good), giph (good), havne (good), icwin (good), vompayre (good), cyjaro (good)

**ruled derived, labeled good (22 of 25):** kakae (good, near nakae), kaesten (good, near aeren), ararul (good, near amaril), danisa (good, near danica), ekra (good, near ekara), kaai (good, near kanai), ordoen (good, near o'dolen), miruci (good, near miri), borgi (good, near borg), taslyn (good, near talyn), brelaria (good, near behlaria), havon (good, near davon), odrian (good, near adrian), yaslia (good, near yasla), cesandra (good, near candra), azrok (good, near arrok), arans (good, near aranys), jillby (good, near jilly), qix (good, near dix), oriandi (good, near orian), arlae (good, near arla), aelysa (good, near aelya)

**ruled respelling, labeled good (18 of 25):** kaleme (good, near calem), kelys (good, near kelos), miric (good, near miri), eskar (good, near esar), wak (good, near twak), cak (good, near cai), borec (good, near borek), isca (good, near iscah), alfia (good, near altia), kelwynn (good, near aelwyn), evane (good, near evan), jyra (good, near kyra), vonn (good, near conn), tycka (good, near myka), jynn (good, near cynn), pann (good, near phann), vira (good, near viara), kyran (good, near kyrian)
