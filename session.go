package cudakit

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/eitamlabs/go-cudakit/ptx"
	gocuda "github.com/eitamring/gocudrv/cuda"
)

// Session owns a device primary context for its Worker.
type Session struct {
	ctx     *gocuda.Context
	modules map[string]*loadedModule
	funcs   map[funcKey]*gocuda.Function
}

type loadedModule struct {
	mod    *gocuda.Module
	module ptx.Module
}

type funcKey struct {
	module string
	symbol string
}

func newSession(device int) (*Session, error) {
	if err := gocuda.Init(); err != nil {
		return nil, fmt.Errorf("cudakit: init: %w", err)
	}
	dev, err := gocuda.GetDevice(device)
	if err != nil {
		return nil, fmt.Errorf("cudakit: get device %d: %w", device, err)
	}
	ctx, err := dev.Primary()
	if err != nil {
		return nil, fmt.Errorf("cudakit: primary context device %d: %w", device, err)
	}
	return &Session{
		ctx:     ctx,
		modules: make(map[string]*loadedModule),
		funcs:   make(map[funcKey]*gocuda.Function),
	}, nil
}

// Context returns the underlying gocudrv context for building kernel launches.
func (s *Session) Context() *gocuda.Context { return s.ctx }

// LoadModule loads a verified image and retains its provenance.
func (s *Session) LoadModule(image ptx.Image) error {
	build := image.Build()
	module := image.Module()
	data := image.Bytes()
	if build.Version == 0 && module.Name == "" && len(data) == 0 {
		return errors.New("cudakit: load module: zero image")
	}
	if len(data) == 0 {
		return fmt.Errorf("cudakit: load module %q: empty image", module.Name)
	}
	computed := imageDigest(data)
	if computed != module.PTXSHA256 {
		return fmt.Errorf("cudakit: load module %q: recorded sha256 %s, computed sha256 %s",
			module.Name, module.PTXSHA256, computed)
	}
	if s == nil || s.ctx == nil {
		return fmt.Errorf("cudakit: load module %q: invalid session", module.Name)
	}
	if loaded, ok := s.modules[module.Name]; ok {
		if loaded.module.PTXSHA256 == computed {
			return nil
		}
		return fmt.Errorf("cudakit: module %q already loaded with sha256 %s, image sha256 %s",
			module.Name, loaded.module.PTXSHA256, computed)
	}
	mod, jit, err := s.ctx.LoadModuleEx(data, gocuda.JITOptions{})
	if err != nil {
		return fmt.Errorf(
			"cudakit: load module %q: source %q, ptx %q, recorded sha256 %s, computed sha256 %s, arch %q, nvcc %q, flags %q, bytes %d: driver error: %w: jit error: %s",
			module.Name, module.Source, module.PTX, module.PTXSHA256, computed,
			build.Arch, build.NVCC, build.Flags, len(data), err, jit.Error)
	}
	if s.modules == nil {
		s.modules = make(map[string]*loadedModule)
	}
	s.modules[module.Name] = &loadedModule{mod: mod, module: module}
	return nil
}

// Function returns and caches a declared symbol from a loaded module.
func (s *Session) Function(module, symbol string) (*gocuda.Function, error) {
	if symbol == "" {
		return nil, fmt.Errorf("cudakit: module %q: empty symbol", module)
	}
	if s == nil {
		return nil, fmt.Errorf("cudakit: module %q is not loaded", module)
	}
	loaded, ok := s.modules[module]
	if !ok {
		return nil, fmt.Errorf("cudakit: module %q is not loaded", module)
	}
	declared := false
	for _, name := range loaded.module.Symbols {
		if name == symbol {
			declared = true
			break
		}
	}
	if !declared {
		return nil, fmt.Errorf("cudakit: module %q symbol %q is not declared", module, symbol)
	}
	key := funcKey{module: module, symbol: symbol}
	if function, ok := s.funcs[key]; ok {
		return function, nil
	}
	function, err := loaded.mod.Function(symbol)
	if err != nil {
		return nil, fmt.Errorf("cudakit: module %q symbol %q: %w", module, symbol, err)
	}
	if s.funcs == nil {
		s.funcs = make(map[funcKey]*gocuda.Function)
	}
	s.funcs[key] = function
	return function, nil
}

// LoadedModuleCount reports the number of loaded modules.
func (s *Session) LoadedModuleCount() int {
	if s == nil {
		return 0
	}
	return len(s.modules)
}

func (s *Session) close() error {
	var errs []error
	if err := s.ctx.Synchronize(context.Background()); err != nil {
		errs = append(errs, fmt.Errorf("cudakit: synchronize: %w", err))
	}
	for name, loaded := range s.modules {
		if err := loaded.mod.Close(); err != nil {
			errs = append(errs, fmt.Errorf("cudakit: module %q close: %w", name, err))
		}
	}
	if err := s.ctx.Close(); err != nil {
		errs = append(errs, fmt.Errorf("cudakit: context close: %w", err))
	}
	return errors.Join(errs...)
}

func imageDigest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
