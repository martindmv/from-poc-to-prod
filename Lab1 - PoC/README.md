# Lab 1 – PoC : suggestion de Tags Stack Overflow à partir du Titre

À partir du seul **Titre** d'une **Question** Stack Overflow, proposer ses **Tags** (multi-label).
Deux modèles comparés sur exactement les mêmes données : un modèle « data science » et un modèle « BERT fine-tuning ».
Vocabulaire : [GLOSSARY.md](../GLOSSARY.md). Spec : [.scratch/lab1-poc/spec.md](../.scratch/lab1-poc/spec.md).

## Résultats (jeu test, 441 Questions)

| Modèle | micro-F1 | macro-F1 | précision@3 | rappel@3 |
|---|---|---|---|---|
| TF-IDF + One-vs-Rest Logistic Regression | **0,442** | **0,228** | **0,305** | **0,526** |
| `bert-base-uncased` fine-tuné | 0,414 | 0,111 | 0,284 | 0,493 |

**Le modèle data science fait mieux que BERT**, surtout sur les Tags rares (macro-F1 deux fois plus élevé). C'est plausible :

- avec seulement 3,5k Titres d'entraînement et 201 Tags, BERT a peu d'exemples par Tag ;
- les Titres contiennent souvent le nom du Tag (`python`, `jquery`, `c#`), ce qu'un TF-IDF capte directement ;
- le tokenizer WordPiece découpe `c#` en `c` + `#` et `.net` en `.` + `net`, alors que le TF-IDF les garde entiers.

Pistes pour la suite : plus de données, inclure le corps de la Question, ou un modèle pré-entraîné sur du code ou du contenu Stack Overflow.

## Choix

| Sujet | Choix |
|---|---|
| Tâche | Multi-label : on suggère tous les Tags, pas seulement le Tag principal |
| Vocabulaire de tags | Tags présents sur ≥ 10 Questions → 201 Tags ; Questions sans Tag restant exclues (4 409 Questions gardées) |
| Split | 80 / 10 / 10 aléatoire, graine 42, commun aux deux modèles ([tagdata.py](tagdata.py)) |
| Règle de suggestion | Tags avec probabilité ≥ seuil (réglé sur val), au moins 1 et au plus 5 |
| Data science | TF-IDF (tokenisation qui conserve `c#`, `c++`, `.net`) + One-vs-Rest LogReg ; grille sur val → C = 30, n-grammes (1, 2), `min_df` = 1, seuil 0,10 |
| BERT | `bert-base-uncased`, sigmoïde + BCE, batch 32, max 64 tokens ; LR 5e-5 encodeur / 1e-3 tête, 20 epochs, meilleure epoch sur val (16), seuil 0,225 |
| Métriques | micro-F1 (principale), macro-F1, précision@3, rappel@3 |

Les réglages BERT de départ (LR 2e-5, 5 epochs) laissaient le modèle bloqué à prédire « aucun Tag » (micro-F1 val ≈ 0,10). Il faut beaucoup plus de mises à jour pour que la tête, initialisée de zéro, apprenne 201 Tags rares.

## Contenu

- [tagdata.py](tagdata.py) : chargement, Vocabulaire de tags, split et métriques (partagés par les deux modèles).
- [../tagsuggest/](../tagsuggest/) : paquet Python pour l'inférence, utilisé par les notebooks et plus tard par l'API.
  - `rules.py` : règle de suggestion (`decide`, `to_tags`) et tokenizer TF-IDF. Le pipeline sauvegardé référence `tagsuggest.rules.tokenize`, il faut donc garder cette fonction à cet endroit.
  - `suggesters.py` : `load_suggester(model_dir)` recharge l'un ou l'autre modèle et expose la même interface : `suggest_tags(title) -> list[str]`, `suggest_batch(titles)` (Tags + probabilités) et `predict_proba(titles)`.
- [01_data_science.ipynb](01_data_science.ipynb) : modèle TF-IDF + LogReg, sauvegardé dans `models/data_science/model.joblib`.
- [02_bert_finetuning.ipynb](02_bert_finetuning.ipynb) : modèle BERT, sauvegardé dans `models/bert/` (`save_pretrained` + `suggestion_config.json`).
- Chaque notebook définit `suggest_tags(title) -> list[str]`, puis vérifie que `tagsuggest` rechargé depuis le disque donne les mêmes Tags sur tout le jeu test.
- Chaque modèle sauvegardé contient le Vocabulaire de tags et le seuil. `models/` et `checkpoints/` ne sont pas versionnés (BERT pèse environ 420 Mo).

### Checkpoints BERT

À la fin de chaque epoch, `checkpoints/bert/last.pt` (environ 1,3 Go) enregistre les poids, l'optimiseur, le scheduler, l'état des générateurs aléatoires, l'historique et le meilleur score. L'écriture passe par un fichier temporaire pour qu'une interruption ne laisse jamais un checkpoint à moitié écrit.

- **Reprise** : si le notebook est interrompu, il suffit de le relancer : il repart à l'epoch suivante. Une reprise après l'epoch 3 donne exactement les mêmes métriques qu'un entraînement d'une traite.
- **Meilleur modèle** : il est écrit à part dans `models/bert/` dès qu'une epoch améliore le micro-F1 val. C'est lui qu'on évalue et qu'on sert.
- **Repartir de zéro** : `RESUME = False`, ou supprimer `checkpoints/bert/`. Si un entraînement complet a déjà été fait, relancer le notebook n'entraîne plus rien et réévalue simplement le meilleur modèle.

## Relancer

Depuis la racine du dépôt (PowerShell) :

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --index-strategy unsafe-best-match
.venv\Scripts\python.exe -m pytest   # tests ; ceux qui rechargent les modèles sont ignorés tant qu'ils ne sont pas entraînés
cd "Lab1 - PoC"
..\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace 01_data_science.ipynb 02_bert_finetuning.ipynb --ExecutePreprocessor.timeout=3600
```

Il faut `python -m nbconvert` plutôt que `jupyter nbconvert` : la stratégie de contrôle d'application Windows de cette machine bloque `jupyter-nbconvert.exe`.
BERT s'entraîne en environ 3,5 min sur une RTX 5060 Laptop (torch 2.11 + CUDA 12.8). Le modèle data science prend environ 1 min sur CPU.
