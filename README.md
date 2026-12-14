# From PoC to Prod : suggestion de Tags Stack Overflow

À partir du **Titre** d'une **Question** Stack Overflow, suggérer ses **Tags**. Vocabulaire : [GLOSSARY.md](GLOSSARY.md).

| Dossier | Contenu |
|---|---|
| [Lab1 - PoC/](Lab1%20-%20PoC/) | Entraînement et comparaison des deux modèles (TF-IDF + LogReg, BERT) ; résultats et commande de relance dans son [README](Lab1%20-%20PoC/README.md) |
| [tagsuggest/](tagsuggest/) | Paquet Python : rechargement des modèles sauvegardés (`load_suggester`), API HTTP (`api.py`), client de l'API (`client.py`), interface web (`ui.py`) et lanceur des deux (`serve.py`) |
| [tests/](tests/) | Tests pytest |

## Installation

Depuis la racine du dépôt (PowerShell) :

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --index-strategy unsafe-best-match
.venv\Scripts\python.exe -m pytest
```

Les modèles ne sont pas versionnés. Il faut d'abord les entraîner avec les notebooks du Lab 1 : ils sont alors écrits dans `Lab1 - PoC/models/`.

`requirements.txt` installe l'environnement complet : entraînement, torch CUDA et tous les extras du paquet. Pour n'installer que ce qui sert à un usage donné, `pip install` le paquet avec un ou plusieurs extras :

| Extra | Contenu | Utile pour |
|---|---|---|
| *(aucun)* | numpy, scikit-learn, joblib | le modèle data science |
| `bert` | torch, transformers | le modèle BERT |
| `api` | fastapi, uvicorn, python-multipart | l'API |
| `ui` | streamlit, httpx, pandas | l'interface |

Par exemple, `pip install ".[api,ui]"` sert l'API et l'interface avec le seul modèle data science, sans torch. Charger un modèle BERT sans l'extra `bert` donne une erreur qui indique quoi installer.

## Lancer l'application

Une seule commande lance l'API et l'interface, depuis la racine du dépôt :

```powershell
.venv\Scripts\python.exe -m tagsuggest.serve
```

Le script démarre l'API et attend qu'elle ait chargé les modèles. Il lance ensuite l'interface, qui s'ouvre dans le navigateur sur http://localhost:8501. Un seul Ctrl+C arrête les deux, et si l'un des deux s'arrête, l'autre est arrêté aussi.

Options :
- `--api-port 8000` et `--ui-port 8501` : ports de l'API et de l'interface.
- `--ui-address 0.0.0.0` : accepter les connexions venant d'une autre machine (Docker).
- `--headless` : ne pas ouvrir de navigateur.

L'API n'écoute que sur `127.0.0.1`.

Les commandes passent toutes par `python -m` : la stratégie de contrôle d'application Windows de cette machine bloque `.venv\Scripts\streamlit.exe` et `uvicorn.exe`.

Pour lancer les serveurs séparément, voir les deux sections suivantes.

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

## Interface web (Streamlit)

Avec l'API lancée à côté (voir plus haut) :

```powershell
.venv\Scripts\python.exe -m streamlit run tagsuggest/ui.py
```

L'interface s'ouvre sur http://localhost:8501.
- Le modèle se choisit dans la barre latérale.
- Onglet **Un Titre** : saisir un Titre et voir les Tags suggérés, avec leur probabilité.
- Onglet **Fichier** : envoyer un CSV avec une colonne `title`, voir les résultats, puis les télécharger en CSV (`title`, `suggested_tags`, Tags séparés par des espaces).

L'interface ne charge aucun modèle : elle appelle l'API. Si l'API est injoignable ou refuse la requête, son message d'erreur s'affiche.

| Variable d'environnement | Défaut | Rôle |
|---|---|---|
| `TAGSUGGEST_API_URL` | `http://127.0.0.1:8000` | URL de l'API. Mieux vaut éviter `localhost` sous Windows : il essaie d'abord IPv6, ce qui ajoute 2 s par appel. |
