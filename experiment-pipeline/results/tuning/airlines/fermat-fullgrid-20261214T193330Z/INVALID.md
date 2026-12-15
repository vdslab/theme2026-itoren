# 無効

explore_tools/tune_fullgrid.py の最初の版に `if __name__ == "__main__"` がなく、並列の子プロセスがスクリプトを読み直したため、全試行が失敗した（2026-12-15）。reports/18。
