# From PoC to Prod : suggestion de Tags Stack Overflow

À partir du **Titre** d'une **Question** Stack Overflow, suggérer ses **Tags**. Vocabulaire : [GLOSSARY.md](GLOSSARY.md).

| Dossier | Contenu |
|---|---|
| [Lab1 - PoC/](Lab1%20-%20PoC/) | Entraînement et comparaison des deux modèles (TF-IDF + LogReg, BERT) ; résultats et commande de relance dans son [README](Lab1%20-%20PoC/README.md) |
| [tagsuggest/](tagsuggest/) | Paquet Python : rechargement des modèles sauvegardés (`load_suggester`), API HTTP (`api.py`), client de l'API (`client.py`), interface web (`ui.py`) et lanceur des deux (`serve.py`) |
| [training/](training/) | Réentraînement automatique des modèles data science : collecte, entraînement, comparaison, publication |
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
| `GET /health` | – | modèles chargés, modèle par défaut, Seuil par défaut de chaque modèle |
| `POST /suggest` | JSON `{"title": "..."}` | Suggested Tags avec leur probabilité, du plus probable au moins probable |
| `POST /suggest/batch` | fichier CSV UTF-8 (multipart, champ `file`) avec une colonne `title` | Suggested Tags pour chaque ligne |

Les deux endpoints `POST` acceptent deux paramètres :
- `?model=data_science`, `data_science_10k` ou `bert`. Sans ce paramètre, c'est le modèle par défaut qui répond.
- `?threshold=0.25` : le **Seuil**, probabilité minimale d'un Tag suggéré, entre 0 et 1. Il y a toujours au moins 1 et au plus 5 Tags. Sans ce paramètre, c'est le Seuil du modèle, réglé sur val, qui s'applique. La réponse indique le Seuil utilisé.

```powershell
curl.exe -X POST "http://localhost:8000/suggest?model=bert" -H "content-type: application/json" -d '{\"title\": \"How do I parse JSON in Python?\"}'
curl.exe -X POST "http://localhost:8000/suggest?threshold=0.3" -H "content-type: application/json" -d '{\"title\": \"How do I parse JSON in Python?\"}'
curl.exe -X POST http://localhost:8000/suggest/batch -F "file=@titles.csv"
```

Erreurs :
- `422` : Titre vide ou de plus de 300 caractères, Seuil hors de [0, 1], CSV sans colonne `title`, sans ligne, ou avec une ligne vide (le message donne les numéros de ligne).
- `400` : fichier qui n'est pas en UTF-8.
- `413` : plus de 5 000 Titres dans un fichier.
- `404` : modèle demandé absent du serveur.

| Variable d'environnement | Défaut | Rôle |
|---|---|---|
| `TAGSUGGEST_MODELS_DIR` | `Lab1 - PoC/models` | dossier qui contient un sous-dossier par modèle (`data_science/`, `data_science_10k/`, `bert/`) ; les modèles absents ne sont pas servis |
| `TAGSUGGEST_DEFAULT_MODEL` | `data_science` | modèle utilisé quand la requête n'en précise pas (le meilleur sur le jeu test) |

L'API refuse de démarrer si le modèle par défaut est absent.

## Interface web (Streamlit)

Avec l'API lancée à côté (voir plus haut) :

```powershell
.venv\Scripts\python.exe -m streamlit run tagsuggest/ui.py
```

L'interface s'ouvre sur http://localhost:8501.
- Le modèle et le Seuil se choisissent dans la barre latérale. Le curseur part du Seuil du modèle choisi et y revient quand on change de modèle, ou avec le bouton « Revenir au seuil du modèle ».
- Onglet **Un Titre** : saisir un Titre et voir les Tags suggérés, avec leur probabilité.
- Onglet **Fichier** : envoyer un CSV avec une colonne `title`, voir les résultats, puis les télécharger en CSV (`title`, `suggested_tags`, Tags séparés par des espaces).

L'interface ne charge aucun modèle : elle appelle l'API. Si l'API est injoignable ou refuse la requête, son message d'erreur s'affiche.

| Variable d'environnement | Défaut | Rôle |
|---|---|---|
| `TAGSUGGEST_API_URL` | `http://127.0.0.1:8000` | URL de l'API. Mieux vaut éviter `localhost` sous Windows : il essaie d'abord IPv6, ce qui ajoute 2 s par appel. |
| `TAGSUGGEST_SHOW_API_URL` | `1` | `0` masque l'URL de l'API dans la barre latérale. `tagsuggest.serve` le fait de lui-même : son API est interne, et le lien pointerait vers la machine du visiteur. |

## Déploiement (Docker, Render)

**En ligne : https://tagsuggest.onrender.com/** (après 15 min sans visite, le premier chargement prend environ 1 min).

L'application en ligne ne sert que les **modèles data science** (`data_science` et `data_science_10k`). L'offre gratuite de Render donne 512 Mo de RAM et 0,1 CPU, et BERT avec torch en demanderait environ 800 Mo. BERT reste utilisable en local.

### Image Docker

```powershell
docker build -t tagsuggest .
docker run --rm -p 8501:8501 tagsuggest
```

L'interface est alors sur http://localhost:8501.
- Le conteneur lance l'API et l'interface avec `python -m tagsuggest.serve`. Seule l'interface est exposée, sur le port `$PORT` (8501 par défaut). L'API reste interne, sur `127.0.0.1:8000`.
- Les poids de `data_science/` et `data_science_10k/` sont téléchargés au build depuis le repo Hugging Face Hub [martindmv/tagsuggest-models](https://huggingface.co/martindmv/tagsuggest-models), à la révision fixée par `MODELS_REVISION` dans le [Dockerfile](Dockerfile). Pour déployer de nouveaux poids, il faut les envoyer sur le Hub puis mettre à jour ce sha : c'est ce que fait le [réentraînement automatique](#réentraînement-automatique).
- Les versions des dépendances sont figées dans [requirements-deploy.txt](requirements-deploy.txt), sans torch. scikit-learn doit y rester à la version qui a entraîné `model.joblib`. La commande pour régénérer ce fichier est en tête du fichier.

Mesures faites en local avec les limites de Render (`--memory 512m --cpus 0.1`), avec les deux modèles (18/12/2026) :

| Mesure | Résultat |
|---|---|
| Taille de l'image | 1,2 Go |
| Démarrage | environ 70 s |
| RAM au repos | environ 300 Mo |
| RAM avec une session ouverte dans l'interface | environ 360 Mo |
| Batch de 5 000 Titres | 7,5 s (`data_science`), 2,8 s (`data_science_10k`) |

### Render

[render.yaml](render.yaml) décrit un service web gratuit, construit depuis le Dockerfile et redéployé à chaque push sur `master`.

Pour le créer la première fois, dans le dashboard Render : **New** → **Blueprint**, choisir ce dépôt GitHub, puis valider.

Limites de l'offre gratuite :
- Le service se met en veille après 15 min sans trafic, et la visite suivante attend environ 1 min qu'il redémarre.
- Le quota est de 750 h par mois, ce qui suffit pour un service.

## Réentraînement automatique

Deux modèles data science sont réentraînés, avec la même méthode et sur les mêmes Questions de val et de test :

| Modèle | Train |
|---|---|
| `data_science` | toutes les Questions avant val |
| `data_science_10k` | les 10 000 Questions les plus récentes avant val |

Le workflow [retrain.yml](.github/workflows/retrain.yml) tourne chaque lundi à 4 h UTC. On peut aussi le lancer à la main depuis l'onglet **Actions**, avec l'option « Entraîner même sans nouvelle Question ». Il enchaîne :

1. **Collecte** : les Questions créées depuis la dernière collecte, jusqu'à 7 jours avant le lancement, car les Tags d'une Question récente sont souvent corrigés. Elles viennent de l'[API Stack Exchange](https://api.stackexchange.com/docs/questions) et sont ajoutées au repo dataset [martindmv/tagsuggest-data](https://huggingface.co/datasets/martindmv/tagsuggest-data), un fichier CSV par collecte.
2. **Entraînement** des deux modèles. Le workflow s'arrête là s'il n'y a pas de nouvelle Question.
3. **Comparaison** de chaque modèle avec sa version en production, sur le même jeu test. Le rapport s'affiche dans le résumé du job.
4. **Pour les modèles qui font mieux** : publication de leurs poids sur le Hub en un seul commit, puis une PR qui change `MODELS_REVISION` dans le Dockerfile. Render ne redéploie qu'au merge de cette PR.

Les données sont sur le Hub et non dans git : une collecte n'est donc pas un commit, et chaque collecte ne déclenche pas un redéploiement Render. Chaque modèle note dans `training_info.json` la révision des données qui l'a entraîné.

| Choix | Détail |
|---|---|
| Split | Temporel, sur `post_id` : les 80 % de Questions les plus anciennes en train, les 10 % suivantes en val, les 10 % les plus récentes en test. On mesure ainsi la qualité sur des Questions postérieures à l'entraînement, comme en production. |
| Vocabulaire de tags | Tags présents sur au moins 10 Questions du train |
| Grille | C ∈ {10, 30, 100, 300}, n-grammes (1, 1) ou (1, 2), meilleur micro-F1 sur val, seuil réglé sur val |
| Taille | Les coefficients de moins de 0,1 sont mis à zéro et stockés en creux. Sans ça, le modèle pèserait environ 1 Go avec 800 Tags ; avec, environ 30 Mo, sans perte mesurée sur val. |
| Comparaison | Les deux modèles sont évalués sur l'union de leurs Vocabulaires de tags : un Tag inconnu d'un modèle compte comme jamais suggéré par lui |
| Promotion | Pour chaque modèle : micro-F1 test strictement meilleur que sa version en production, et modèle de 100 Mo au plus. Un modèle sans version en production est promu s'il respecte la taille |
| Train limité | Pour `data_science_10k`, la limite s'applique avant le filtrage : les Questions dont aucun Tag n'est dans le Vocabulaire de tags sont retirées, donc le train en garde un peu moins de 10 000 |
| BERT | Hors du workflow : GitHub Actions ne fournit pas de GPU gratuit |

Premier entraînement (14/12/2026) : 4 609 Questions de 2009 et 20 400 de 2026, 827 Tags. Sur les 2 339 Questions les plus récentes, le modèle en production (entraîné sur 2009) obtient un micro-F1 de 0,186, et le nouveau 0,421 (C = 300, n-grammes (1, 2), 33 Mo).

`data_science_10k` (18/12/2026), sur les mêmes données (`41a8311`) : 10 000 Questions de train, dont 9 361 gardées, et 427 Tags. Il pèse 17 Mo et s'entraîne en 47 s (C = 300, n-grammes (1, 2), Seuil 0,05). Les deux modèles sont évalués sur le même jeu test, dans l'union de leurs Vocabulaires de tags :

| Modèle | Questions de train | Tags | micro-F1 | macro-F1 | précision@3 | rappel@3 |
|---|---|---|---|---|---|---|
| `data_science` | 19 199 | 827 | **0,421** | **0,213** | **0,322** | **0,480** |
| `data_science_10k` | 9 361 | 427 | 0,372 | 0,133 | 0,287 | 0,434 |

Avec deux fois moins de données, le modèle connaît deux fois moins de Tags. C'est surtout ce qui fait baisser le macro-F1.

### Lancer les étapes en local

Depuis la racine du dépôt :

```powershell
.venv\Scripts\python.exe -m training fetch      # collecte ; il faut être connecté au Hub en écriture (hf auth login)
.venv\Scripts\python.exe -m training train      # écrit models/data_science/ et models/data_science_10k/
.venv\Scripts\python.exe -m training compare    # écrit models/report.md
.venv\Scripts\python.exe -m training publish --models data_science_10k   # envoie sur le Hub et met à jour le Dockerfile
```

Chaque commande a une aide `--help`. `--models` limite `train` et `compare` à certains modèles. Pour que l'entraînement soit identique à celui de la production, il doit utiliser la version de scikit-learn figée dans [requirements-deploy.txt](requirements-deploy.txt). Le workflow s'installe donc depuis [requirements-training.txt](requirements-training.txt).

### Configuration (une fois)

- Clé d'API Stack Exchange : enregistrer une application sur https://stackapps.com/apps/oauth/register. Sans clé, le quota est de 300 requêtes par jour et par IP, et les IP des runners GitHub sont partagées. Avec une clé, il passe à 10 000.
- Secrets du repo GitHub (**Settings** → **Secrets and variables** → **Actions**) : `SE_API_KEY`, et `HF_TOKEN`, un token Hugging Face avec droit d'écriture.
- **Settings** → **Actions** → **General** : cocher « Allow GitHub Actions to create and approve pull requests ».
- Une PR ouverte par le workflow ne déclenche pas d'autre workflow. Les tests tournent déjà dans le workflow lui-même.
- GitHub suspend les workflows planifiés d'un repo public après 60 jours sans activité.
