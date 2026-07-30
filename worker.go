// Package cudakit serializes CUDA device work and provides linear device
// buffers.
package cudakit

import (
	"context"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// Worker serializes GPU work for one device. Every Do callback runs on a single
// goroutine, so calls into the device's primary context stay ordered; gocudrv
// routes the driver calls themselves to its own executor thread.
type Worker struct {
	device int
	jobs   chan job
	quit   chan struct{}
	done   chan struct{}
	gid    atomic.Int64

	mu        sync.Mutex
	closed    bool
	poisoned  bool
	closeOnce sync.Once
	closeErr  error

	session *Session
}

type job struct {
	fn  func(*Session) error
	res chan error
}

// NewWorker starts the worker goroutine and acquires the device's primary
// context. The returned Worker must be closed. A canceled ctx aborts only the
// wait for startup; a started worker is cleaned up in the background.
func NewWorker(ctx context.Context, device int) (*Worker, error) {
	w := &Worker{
		device: device,
		jobs:   make(chan job),
		quit:   make(chan struct{}),
		done:   make(chan struct{}),
	}
	start := make(chan error, 1)
	go w.loop(start)
	select {
	case <-ctx.Done():
		go w.abandon()
		return nil, ctx.Err()
	case err := <-start:
		if err != nil {
			<-w.done
			return nil, err
		}
		return w, nil
	}
}

func (w *Worker) loop(start chan<- error) {
	w.gid.Store(goroutineID())
	s, err := newSession(w.device)
	if err != nil {
		start <- err
		close(w.done)
		return
	}
	w.session = s
	start <- nil
	w.run()
	w.closeErr = s.close()
	close(w.done)
}

func (w *Worker) run() {
	for {
		select {
		case <-w.quit:
			return
		case j := <-w.jobs:
			j.res <- w.serve(j)
		}
	}
}

func (w *Worker) serve(j job) (rerr error) {
	w.mu.Lock()
	poisoned, closed := w.poisoned, w.closed
	w.mu.Unlock()
	switch {
	case poisoned:
		return ErrWorkerPoisoned
	case closed:
		return ErrWorkerClosed
	}
	defer recoverPoison(w, &rerr)
	return j.fn(w.session)
}

func recoverPoison(w *Worker, rerr *error) {
	if r := recover(); r != nil {
		w.mu.Lock()
		w.poisoned = true
		w.mu.Unlock()
		*rerr = fmt.Errorf("%w: %v", ErrWorkerPoisoned, r)
	}
}

// Do runs fn on the worker goroutine and returns its error. A ctx canceled
// before the call prevents enqueue; a cancellation racing the call may still
// run fn. A running fn is never abandoned.
func (w *Worker) Do(ctx context.Context, fn func(*Session) error) error {
	if goroutineID() == w.gid.Load() {
		return ErrRecursiveDo
	}
	w.mu.Lock()
	switch {
	case w.closed:
		w.mu.Unlock()
		return ErrWorkerClosed
	case w.poisoned:
		w.mu.Unlock()
		return ErrWorkerPoisoned
	}
	w.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return err
	}
	res := make(chan error, 1)
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-w.quit:
		return ErrWorkerClosed
	case w.jobs <- job{fn: fn, res: res}:
		return <-res
	}
}

// Close stops the worker and releases the context on its goroutine. It is
// idempotent and safe to call concurrently, and returns ErrRecursiveDo when
// called from inside a Do callback instead of deadlocking.
func (w *Worker) Close() error {
	if goroutineID() == w.gid.Load() {
		return ErrRecursiveDo
	}
	w.closeOnce.Do(w.shutdown)
	return w.closeErr
}

func (w *Worker) shutdown() {
	w.mu.Lock()
	w.closed = true
	w.mu.Unlock()
	close(w.quit)
	<-w.done
}

func (w *Worker) abandon() {
	_ = w.Close()
}

func goroutineID() int64 {
	var buf [64]byte
	n := runtime.Stack(buf[:], false)
	s := strings.TrimPrefix(string(buf[:n]), "goroutine ")
	i := strings.IndexByte(s, ' ')
	if i < 0 {
		return 0
	}
	id, err := strconv.ParseInt(s[:i], 10, 64)
	if err != nil {
		return 0
	}
	return id
}
