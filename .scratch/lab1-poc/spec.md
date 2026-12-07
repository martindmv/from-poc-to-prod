# Lab 1 – PoC : suggestion de Tags à partir du Titre

Status: resolved

## Objectif

Proposer les Tags d'une Question Stack Overflow à partir de son seul Titre (multi-label), avec deux modèles comparés :
un modèle « data science » (ML classique) et un modèle « BERT fine-tuning ». Vocabulaire : voir `GLOSSARY.md`.

## Données

- Source : `data/stackoverflow_posts.csv` (format long : une ligne par couple Question/Tag ; 4 609 Questions, 682 Tags).
- Regroupement par `post_id` → (Titre, ensemble de Tags).
- Vocabulaire de tags : Tags présents sur ≥ 10 Questions (201 Tags). Tags plus rares retirés ; Questions sans Tag restant exclues.
- Split train/val/test 80/10/10, aléatoire, graine fixe, calculé une fois dans un module commun et partagé par les deux modèles.

## Modèle data science (`01_data_science.ipynb`)

- TF-IDF (tokenisation qui conserve `#`, `+`, `.` : `c#`, `c++`, `.net`), minuscules.
- One-vs-Rest Logistic Regression.
- Petite grille sur val : C, n-grammes, `min_df`.

## Modèle BERT (`02_bert_finetuning.ipynb`)

- `bert-base-uncased`, tête multi-label (sigmoïde + BCE).
- batch 32, max_len 64, meilleure epoch selon micro-F1 val.
- ~~lr 2e-5, ≤ 5 epochs~~ → révisé : lr 5e-5 encodeur / 1e-3 tête, 20 epochs (avec 2e-5/5 epochs le modèle restait bloqué à micro-F1 val ≈ 0,10).

## Sortie

- Tags dont la probabilité ≥ seuil (réglé sur val), au moins 1 et au plus 5.
- `suggest_tags(title) -> list[str]`, même signature pour les deux modèles.

## Évaluation (test)

- Principale : micro-F1. Secondaires : macro-F1, précision@3, rappel@3.
- Tableau comparatif + exemples qualitatifs (Titre, Tags suggérés, vrais Tags).

## Livrables

- venv `uv` + `requirements.txt` à la racine.
- Modèles sauvegardés dans `Lab1 - PoC/models/` (avec Vocabulaire de tags et seuil).
- `git init` + `.gitignore` (`.venv/`, `models/`, checkpoints), sans commit.
- `Lab1 - PoC/README.md` : résultats, choix, commande de relance.
