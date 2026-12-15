# 実験 → 評価 → 表 → 論文
# make all      … 全部
# make results  … 未実行の実験だけ走らせる（止まっても再実行で続きから）
# make eval     … データセットごとに evaluate.py
# make tables   … paper-folder/tables/*.tex と results/eval/SUMMARY.md
# make paper    … paper-folder/main.pdf

PY ?= python
# 論文フォルダ。別の場所なら: make tables EB_PAPER_DIR=~/eb-paper
# （python を直接叩くときは EB_PAPER_DIR を自分で設定しないと paper/ に書かれる）
EB_PAPER_DIR ?= $(CURDIR)/paper-folder
export EB_PAPER_DIR

.PHONY: all results eval tables paper dry

all: results eval tables paper

dry:
	$(PY) experiments/run_all.py --dry-run

results:
	$(PY) experiments/run_all.py

eval:
	$(PY) experiments/evaluate_all.py

tables:
	$(PY) experiments/make_tables.py

paper:
	cd "$(EB_PAPER_DIR)" && latexmk -pdf -interaction=nonstopmode main.tex
