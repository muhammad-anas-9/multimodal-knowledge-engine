# Search quality test

Run it with `python -m evals.run` from `backend/`. See "Search quality" in the main README.

- `questions.json`: each question has the document and the exact words that prove the right passage was found.
  Add your own by adding an entry and, if needed, a file in `documents/`.
- `documents/`: `arbeitszeitgesetz.md`, `kuendigungsschutzgesetz.md` and `urlaubsgesetz.md` are German federal laws from
  [bundestag/gesetze](https://github.com/bundestag/gesetze) (public domain, may not be the current wording).
  The other five were written for this test, and every person and company in them is made up.
