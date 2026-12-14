# ASL Fingerspelling Coach

A static page for the coach. The camera and the hand check run in the browser. Nothing is uploaded.

## Run locally

From this folder:

```bash
python3 -m http.server 8000
```

Open http://127.0.0.1:8000 . Press Start practicing, pick a letter, then Start camera.

The Python webcam app is unchanged. Run it from the project root with `python asl_coach_app.py`.

## GitHub Pages

Push the branch, then in the repo settings set Pages to that branch. The site is at:

`https://<user>.github.io/<repo>/web/`

`web/data/reference.json` must be committed. If the practice page shows no letter tiles, data/reference.json is missing. Run the export script.

Relative links keep working if the folder is served from a sub-path such as `/asl-coach/`. To make this folder the site root, publish the contents of `web/` rather than the whole repo.

## Reference numbers

`data/reference.json` is copied from the project's `references.json`, `coach_config.json`, and the hint sentences. From the project root:

```bash
.venv/bin/python web/scripts/export_reference.py
```

To compare the Python coach with the browser hand model on one photo per letter (the photos stay on this computer):

```bash
.venv/bin/python web/scripts/parity_photos.py
node web/scripts/parity_score.mjs
```

The summary is written to `parity_results.json`.
