# From PoC to Prod : suggestion de Tags Stack Overflow

À partir du **Titre** d'une **Question** Stack Overflow, suggérer ses **Tags**. Vocabulaire : [GLOSSARY.md](GLOSSARY.md).

| Dossier | Contenu |
|---|---|
| [Lab1 - PoC/](Lab1%20-%20PoC/) | Entraînement et comparaison des deux modèles (TF-IDF + LogReg, BERT) ; résultats et commande de relance dans son [README](Lab1%20-%20PoC/README.md) |
| [tagsuggest/](tagsuggest/) | Paquet Python : rechargement des modèles sauvegardés (`load_suggester`) et API HTTP (`api.py`) |
| [tests/](tests/) | Tests pytest |

## Installation

Depuis la racine du dépôt (PowerShell) :

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --index-strategy unsafe-best-match
.venv\Scripts\python.exe -m pytest
```

Les modèles ne sont pas versionnés. Il faut d'abord les entraîner avec les notebooks du Lab 1 : ils sont alors écrits dans `Lab1 - PoC/models/`.

## API (FastAPI)

```powershell
.venv\Scripts\python.exe -m uvicorn tagsuggest.api:app --port 8000
```

La documentation interactive est sur http://localhost:8000/docs. Chaque modèle présent dans le dossier des modèles est chargé une seule fois, au démarrage.

| Endpoint | Entrée | Sortie |
|---|---|---|
| `GET /health` | – | modèles chargés, modèle par défaut |
| `POST /suggest` | JSON `{"title": "..."}` | Suggested Tags avec leur probabilité, du plus probable au moins probable |
| `POST /suggest/batch` | fichier CSV UTF-8 (multipart, champ `file`) avec une colonne `title` | Suggested Tags pour chaque ligne |

Les deux endpoints `POST` acceptent `?model=data_science` ou `?model=bert`. Sans ce paramètre, c'est le modèle par défaut qui répond.

```powershell
curl.exe -X POST "http://localhost:8000/suggest?model=bert" -H "content-type: application/json" -d '{\"title\": \"How do I parse JSON in Python?\"}'
curl.exe -X POST http://localhost:8000/suggest/batch -F "file=@titles.csv"
```

Erreurs :
- `422` : Titre vide ou de plus de 300 caractères, CSV sans colonne `title`, sans ligne, ou avec une ligne vide (le message donne les numéros de ligne).
- `400` : fichier qui n'est pas en UTF-8.
- `413` : plus de 5 000 Titres dans un fichier.
- `404` : modèle demandé absent du serveur.

| Variable d'environnement | Défaut | Rôle |
|---|---|---|
| `TAGSUGGEST_MODELS_DIR` | `Lab1 - PoC/models` | dossier qui contient un sous-dossier par modèle (`data_science/`, `bert/`) |
| `TAGSUGGEST_DEFAULT_MODEL` | `data_science` | modèle utilisé quand la requête n'en précise pas (le meilleur sur le jeu test) |

L'API refuse de démarrer si le modèle par défaut est absent.
