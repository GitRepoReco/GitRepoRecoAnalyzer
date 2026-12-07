Copie VERBATIM du dossier `app/` de GitRepoSetup (version fournie par l'équipe), utilisée uniquement par les tests :
`dbsetup.py` y ajoute `setup/init-scripts/04_schema_analyzer.sql` et `setup/init-users/40_analyzer_user.py` puis exécute le
vrai `init_db.py` sur une base jetable. Les tests valident donc les deux fichiers dans le flux réel de GitRepoSetup
(DDL réel du collecteur, utilitaires de rôles réels). À resynchroniser si GitRepoSetup change.
