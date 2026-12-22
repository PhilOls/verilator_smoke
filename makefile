SHELL    := /bin/bash

VERILATOR_VERSION ?= v5.054
VERILATOR_SRC     ?= $(HOME)/verilator
JOBS              ?= $(shell nproc)

PROJ_DIR := $(HOME)/verilator_smoke
SIM_BIN  := $(PROJ_DIR)/obj_dir/Vcounter


COV_DAT       ?= coverage.dat
COV_DIR       ?= $(PROJ_DIR)/cov
COV_ANNOTATED ?= $(COV_DIR)/logs/annotated
COV_HTML      ?= $(COV_DIR)/html
COV_INFO      ?= $(COV_DIR)/coverage.info

.PHONY: install-verilator check-verilator

install-verilator:
	sudo apt-get update
	sudo apt-get install -y git help2man perl python3 make autoconf g++ flex bison ccache \
		libgoogle-perftools-dev numactl perl-doc zlib1g-dev
	if [ ! -d "$(VERILATOR_SRC)/.git" ]; then \
		git clone https://github.com/verilator/verilator "$(VERILATOR_SRC)"; \
	fi
	git -C "$(VERILATOR_SRC)" fetch --tags
	git -C "$(VERILATOR_SRC)" checkout "$(VERILATOR_VERSION)"
	cd "$(VERILATOR_SRC)" && autoconf && ./configure && make -j"$(JOBS)"
	sudo make -C "$(VERILATOR_SRC)" install
	$(MAKE) check-verilator

check-verilator:
	which -a verilator verilator_coverage
	verilator --version
	verilator_coverage --version

.PHONY: all compile run coverage coverage-html clean

all: coverage-html

compile:
	cd $(PROJ_DIR) && verilator --cc --exe --build --trace --coverage -Wall -CFLAGS "-std=c++17" counter.sv sim_main.cpp

run: compile
	cd $(PROJ_DIR) && $(SIM_BIN)

coverage: run
	mkdir -p $(COV_ANNOTATED)
	cd $(PROJ_DIR) && verilator_coverage --annotate $(COV_ANNOTATED) $(COV_DAT)

coverage-html: coverage
	mkdir -p $(COV_HTML)
	cd $(PROJ_DIR) && verilator_coverage --write-info $(COV_INFO) $(COV_DAT)
	cd $(PROJ_DIR) && genhtml --output-directory $(COV_HTML) $(COV_INFO)

clean:
	rm -rf $(PROJ_DIR)/obj_dir $(PROJ_DIR)/dump.vcd $(COV_DIR) coverage.dat

.PHONY: genhtml-install

genhtml-install:
	sudo apt-get update && sudo apt-get install -y lcov


