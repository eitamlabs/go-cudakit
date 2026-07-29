# Every gate is a named target. Default is falsify, because this module has no
# Go source yet and a check that cannot fail proves nothing.
SHELL := /bin/bash

GO ?= go
GOFMT ?= gofmt
LINT ?= golangci-lint
LINT_PIN := 2.8.0
PKGS ?= ./...
FMT_PATH ?= .
FALSIFY_PARENT ?= ..

GOFILES = $(shell find . -path ./.git -prune -o -name '*.go' -print 2>/dev/null)

.DEFAULT_GOAL := falsify
.PHONY: source fmt pure vet build test race lint cleanroom check falsify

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
	@WSLENV="$${WSLENV:+$$WSLENV:}CGO_ENABLED" CGO_ENABLED=0 "$(GO)" test -count=1 $(PKGS)

race:
	@"$(GO)" test -race -count=1 $(PKGS)

lint:
	@v=$$("$(LINT)" version 2>&1); \
	case "$$v" in *" version $(LINT_PIN) "*) ;; \
	*) echo "lint: pinned at $(LINT_PIN), found: $$v"; exit 1 ;; esac; \
	"$(LINT)" run

cleanroom:
	@echo "cleanroom: no shipped artifact"; exit 1

check: source fmt pure vet build test lint

falsify:
	@FALSIFY_PARENT="$(FALSIFY_PARENT)" GO="$(GO)" GOFMT="$(GOFMT)" \
		MAKE="$(MAKE)" REPO="$(CURDIR)" bash scripts/falsify
