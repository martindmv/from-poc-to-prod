# 04 – Script d'entraînement du modèle data science

Status: resolved
Blocked by: 02

`python -m training train` : même modèle que `01_data_science.ipynb` (TF-IDF + One-vs-Rest LogReg, grille sur val, seuil sur val), sur les données du Hub à une révision donnée. Écrit `model.joblib` (rechargeable par `load_suggester`), `test_metrics.json` et `training_info.json` (révision des données, hyperparamètres, tailles des splits, version de scikit-learn).

Garder la taille du modèle sous un budget (Render : 512 Mo de RAM) : `max_features` dans la grille, à régler sur les vraies données.

Fait quand : test de bout en bout sur un petit jeu synthétique ; entraînement réel mesuré (durée, taille, métriques).

## Comments

2026-12-14, sur la révision `41a8311` (24 k Questions, 827 Tags), 20 cœurs :
- coefficients denses : 844 Mo à 1,3 Go selon les n-grammes. `max_features` fait perdre du micro-F1 (0,407 → 0,385 à 20 k) ;
- élagage |w| < 0,1 + `sparsify()` : 24 Mo, micro-F1 val inchangé (0,409 contre 0,407). Retenu ;
- grille finale C ∈ {10, 30, 100, 300} × n-grammes {(1,1), (1,2)}, `min_df` = 1 (2 n'a jamais gagné) : 285 s, C = 300, seuil 0,05, micro-F1 test 0,421, 33 Mo.
- joblib partage la matrice creuse en lecture seule et liblinear échoue (`WRITEBACKIFCOPY base is read-only`) : `parallel_config(max_nbytes=None)`.

Piste : C = 300 et le seuil 0,05 sont tous deux au bord de leur grille. Essayer C = 1000 et un seuil descendant à 0,025.
