package cudakit

import (
	"context"
	"errors"
	"fmt"

	gocuda "github.com/eitamring/gocudrv/cuda"
)

// Session owns a device primary context for its Worker.
type Session struct {
	ctx *gocuda.Context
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
	return &Session{ctx: ctx}, nil
}

// Context returns the underlying gocudrv context for building kernel launches.
func (s *Session) Context() *gocuda.Context { return s.ctx }

func (s *Session) close() error {
	var errs []error
	if err := s.ctx.Synchronize(context.Background()); err != nil {
		errs = append(errs, fmt.Errorf("cudakit: synchronize: %w", err))
	}
	if err := s.ctx.Close(); err != nil {
		errs = append(errs, fmt.Errorf("cudakit: context close: %w", err))
	}
	return errors.Join(errs...)
}
