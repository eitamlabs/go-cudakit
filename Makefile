# Every gate is a named target. Default is falsify.
SHELL := /bin/bash

GO ?= go
GOFMT ?= gofmt
LINT ?= golangci-lint
LINT_PIN := 2.8.0
PKGS ?= ./...
FMT_PATH ?= .
FALSIFY_PARENT ?= ..

GOFILES = $(wildcard *.go)

.DEFAULT_GOAL := falsify
.PHONY: source fmt pure vet build test gpu race lint cleanroom check ptx ptx-check falsify

source:
	@if [ -z "$(GOFILES)" ]; then echo "source: no Go files"; exit 1; fi

fmt:
	@out=$$("$(GOFMT)" -l $(FMT_PATH)); rc=$$?; \
	if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	if [ -n "$$out" ]; then echo "$$out"; exit 1; fi

pure:
	@out=$$(WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED" CGO_ENABLED=1 "$(GO)" list \
		-f '{{if .CgoFiles}}{{.ImportPath}}:{{range .CgoFiles}} {{.}}{{end}}{{end}}' $(PKGS)); rc=$$?; \
	if [ $$rc -ne 0 ]; then echo "$$out"; exit $$rc; fi; \
	if [ -n "$$out" ]; then echo "pure: cgo files present: $$out"; exit 1; fi

vet:
	@"$(GO)" vet $(PKGS)

build:
	@WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED" CGO_ENABLED=0 "$(GO)" build $(PKGS)

test:
	@WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED" CGO_ENABLED=0 "$(GO)" test -short -count=1 $(PKGS)

gpu:
	@WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED:CUDAKIT_REQUIRE_CUDA" \
		CGO_ENABLED=0 CUDAKIT_REQUIRE_CUDA=1 "$(GO)" test -count=1 $(PKGS)

race:
	@"$(GO)" test -race -short -count=1 $(PKGS)

lint:
	@v=$$("$(LINT)" version 2>&1); \
	case "$$v" in *" version $(LINT_PIN) "*) ;; \
	*) echo "lint: pinned at $(LINT_PIN), found: $$v"; exit 1 ;; esac; \
	"$(LINT)" run

cleanroom:
	@root=$$(mktemp -d "$(FALSIFY_PARENT)/go-cudakit-cleanroom.XXXXXX"); mktemp_rc=$$?; \
	if [ $$mktemp_rc -ne 0 ]; then exit $$mktemp_rc; fi; \
	trap 'rm -rf "$$root"' EXIT INT TERM; \
	root=$$(cd "$$root" && pwd); resolve_rc=$$?; \
	if [ $$resolve_rc -ne 0 ]; then exit $$resolve_rc; fi; \
	cache="$$root/mod"; \
	WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED:GOMODCACHE/p:GOFLAGS" \
		CGO_ENABLED=0 GOMODCACHE="$$cache" GOFLAGS=-mod=readonly "$(GO)" build $(PKGS); build_rc=$$?; \
	WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED:GOMODCACHE/p:GOFLAGS" \
		CGO_ENABLED=0 GOMODCACHE="$$cache" GOFLAGS=-mod=readonly "$(GO)" test -short -count=1 $(PKGS); test_rc=$$?; \
	WSLENV="$${WSLENV:+$$WSLENV:}GOMODCACHE/p" GOMODCACHE="$$cache" \
		"$(GO)" clean -modcache; clean_rc=$$?; \
	rm -rf "$$root"; remove_rc=$$?; trap - EXIT INT TERM; \
	echo "cleanroom: build=$$build_rc test=$$test_rc clean=$$clean_rc remove=$$remove_rc"; \
	if [ $$build_rc -ne 0 ]; then exit $$build_rc; fi; \
	if [ $$test_rc -ne 0 ]; then exit $$test_rc; fi; \
	if [ $$clean_rc -ne 0 ]; then exit $$clean_rc; fi; \
	exit $$remove_rc

check: source fmt pure vet build test lint

ptx:
	@bash scripts/build-test-ptx

ptx-check:
	@bash scripts/build-test-ptx --check

falsify:
	@FALSIFY_PARENT="$(FALSIFY_PARENT)" GO="$(GO)" GOFMT="$(GOFMT)" \
		MAKE="$(MAKE)" REPO="$(CURDIR)" bash scripts/falsify
