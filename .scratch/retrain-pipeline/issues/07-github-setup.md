# 07 – Réglages GitHub et Stack Apps

Status: ready-for-human
Blocked by: 06

- Enregistrer une application sur https://stackapps.com/apps/oauth/register pour obtenir une clé d'API (10 000 requêtes/jour au lieu de 300, et les IP des runners GitHub sont partagées).
- Secrets du repo GitHub : `SE_API_KEY`, `HF_TOKEN` (token Hugging Face en écriture).
- Settings → Actions → General → cocher « Allow GitHub Actions to create and approve pull requests ».
