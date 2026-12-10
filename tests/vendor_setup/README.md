Copy of GitRepoSetup's `app/` folder (version provided by the team; only comments and messages were translated to English), used only by the tests:
`dbsetup.py` adds `setup/init-scripts/04_schema_analyzer.sql` and `setup/init-users/40_analyzer_user.py` to it, then runs the
real `init_db.py` on a disposable database. The tests therefore validate both files within GitRepoSetup's real flow
(the collector's real DDL, real role utilities). To be resynchronized if GitRepoSetup changes.
