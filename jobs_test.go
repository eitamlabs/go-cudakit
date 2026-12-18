package cudakit

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	gocuda "github.com/eitamring/gocudrv/cuda"
	"github.com/eitamring/gocudrv/cudasys"
)

func TestJobLifecycle(t *testing.T) {
	job := Job{Operation: "sample", Shape: [3]int{2, 1, 2}, Input: []byte{1, 2, 3, 4}}
	roundTrip := []string{"alloc 4", "alloc 2", "H2D 4", "launch", "sync", "release", "D2H 2", "close 2", "close 4"}

	t.Run("wrong lengths", func(t *testing.T) {
		r, gpu := testRunner(t)
		for _, j := range []Job{
			{Operation: "unknown", Shape: job.Shape, Input: job.Input},
			{Operation: "sample", Shape: [3]int{2, 0, 2}},
			{Operation: "sample", Shape: [3]int{-1, -1, 4}, Input: job.Input},
			{Operation: "sample", Shape: [3]int{2, math.MaxInt, 2}},
			{Operation: "sample", Shape: [3]int{3, 1, 2}, Input: make([]byte, 6)},
			{Operation: "sample", Shape: job.Shape, Input: job.Input[:3]},
			{Operation: "sample", Shape: job.Shape, Input: make([]byte, 5)},
		} {
			if got, err := r.Run(t.Context(), j); err == nil || got != nil {
				t.Errorf("accepted invalid job %+v", j)
			}
		}
		for _, size := range []int{-1, 0, 5} {
			gpu.outputSize = size
			if got, err := r.Run(t.Context(), job); err == nil || got != nil {
				t.Errorf("accepted output size %d", size)
			}
		}
		if len(gpu.calls) != 0 {
			t.Fatalf("invalid jobs reached device: %v", gpu.calls)
		}
	})

	t.Run("wrong allocations", func(t *testing.T) {
		for _, size := range []int{4, 2} {
			r, gpu := testRunner(t)
			gpu.badSize = size
			if got, err := r.Run(t.Context(), job); err == nil || got != nil {
				t.Fatalf("accepted wrong allocation for %d bytes", size)
			}
			want := []string{"alloc 4", "close 4"}
			if size == 2 {
				want = []string{"alloc 4", "alloc 2", "close 2", "close 4"}
			}
			if !slices.Equal(gpu.calls, want) {
				t.Fatalf("calls = %v, want %v", gpu.calls, want)
			}
		}
	})

	t.Run("owned result and close twice", func(t *testing.T) {
		r, gpu := testRunner(t)
		first, err := r.Run(t.Context(), job)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(gpu.calls, roundTrip) {
			t.Fatalf("calls = %v, want %v", gpu.calls, roundTrip)
		}
		second, err := r.Run(t.Context(), job)
		if err != nil {
			t.Fatal(err)
		}
		second[0]++
		if !bytes.Equal(first, []byte{1, 3}) || job.Input[0] != 1 {
			t.Fatalf("result aliases another job or input: %v", first)
		}
		for range 2 {
			if err := r.Close(); err != nil {
				t.Fatal(err)
			}
		}
		if got, err := r.Run(t.Context(), job); !errors.Is(err, ErrWorkerClosed) || got != nil {
			t.Fatalf("after Close = %v, %v", got, err)
		}
	})

	t.Run("queue cancellation", func(t *testing.T) {
		r, gpu := testRunner(t)
		started, release := make(chan struct{}), make(chan struct{})
		unblock := sync.OnceFunc(func() { close(release) })
		defer unblock()
		gpu.launch = func() error {
			close(started)
			<-release
			return nil
		}
		first := make(chan error, 1)
		go func() {
			_, err := r.Run(t.Context(), job)
			first <- err
		}()
		select {
		case <-started:
		case err := <-first:
			t.Fatalf("first job returned before launch: %v", err)
		}

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		waiting := make(chan struct{})
		queued := make(chan error, 1)
		go func() {
			_, err := r.Run(waitContext{ctx, sync.OnceFunc(func() { close(waiting) })}, job)
			queued <- err
		}()
		select {
		case <-waiting:
		case err := <-queued:
			t.Fatalf("second job returned before queueing: %v", err)
		}
		if _, err := r.Run(t.Context(), job); !errors.Is(err, ErrQueueFull) {
			t.Fatalf("full queue: %v", err)
		}
		cancel()
		select {
		case err := <-queued:
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("queued job: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("queued job waited for running work")
		}
		unblock()
		if err := <-first; err != nil {
			t.Fatal(err)
		}
		if len(r.slots) != 0 || !slices.Equal(gpu.calls, roundTrip) {
			t.Fatalf("slots = %d, calls = %v", len(r.slots), gpu.calls)
		}
	})

	t.Run("late completion", func(t *testing.T) {
		r, gpu := testRunner(t)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		gpu.download = cancel
		if got, err := r.Run(ctx, job); !errors.Is(err, context.Canceled) || got != nil {
			t.Fatalf("canceled completion = %v, %v", got, err)
		}
	})

	for _, cause := range []error{errSentinel, context.Canceled} {
		t.Run("drain after "+cause.Error(), func(t *testing.T) {
			r, gpu := testRunner(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			gpu.launch = func() error {
				if cause == context.Canceled {
					cancel()
					return nil
				}
				return cause
			}
			if got, err := r.Run(ctx, job); !errors.Is(err, cause) || got != nil {
				t.Fatalf("result = %v, err = %v, want %v", got, err, cause)
			}
			want := []string{"alloc 4", "alloc 2", "H2D 4", "launch", "sync", "release", "close 2", "close 4"}
			if !slices.Equal(gpu.calls, want) {
				t.Fatalf("calls = %v, want %v", gpu.calls, want)
			}
		})
	}
}

// Signal when Worker.Do starts waiting for the busy worker.
type waitContext struct {
	context.Context
	waiting func()
}

func (c waitContext) Done() <-chan struct{} {
	c.waiting()
	return c.Context.Done()
}

// Run the real queue with an in-memory device.
func testRunner(t *testing.T) (*Runner, *fakeGPU) {
	t.Helper()
	s := &Session{ctx: &gocuda.Context{}}
	w := &Worker{session: s, jobs: make(chan job), quit: make(chan struct{}), done: make(chan struct{})}
	go func() {
		w.gid.Store(goroutineID())
		w.run()
		close(w.done)
	}()
	t.Cleanup(func() { closeWorker(t, w) })
	gpu := &fakeGPU{session: s, outputSize: 2}
	return &Runner{
		worker: w, ops: map[string]Operation{"sample": gpu}, slots: make(chan struct{}, 2),
		maxBytes: 4, driver: gpu,
	}, gpu
}

type fakeGPU struct {
	session    *Session
	outputSize int
	badSize    int
	calls      []string
	input      []byte
	launch     func() error
	download   func()
}

func (g *fakeGPU) alloc(s *Session, n int) (jobBuffer, error) {
	if s != g.session {
		return nil, errors.New("wrong session")
	}
	g.calls = append(g.calls, fmt.Sprintf("alloc %d", n))
	b := &fakeJobBuffer{Buffer: Buffer{size: n, ptr: cudasys.CUdeviceptr(n)}, gpu: g}
	if n == g.badSize {
		b.size++
	}
	return b, nil
}

func (g *fakeGPU) synchronize(gpu *gocuda.Context) error {
	g.calls = append(g.calls, "sync")
	if gpu != g.session.Context() {
		return errors.New("wrong sync context")
	}
	return nil
}

func (g *fakeGPU) OutputSize([3]int) (int, error) { return g.outputSize, nil }

func (g *fakeGPU) Launch(_ context.Context, gpu *gocuda.Context, shape [3]int, src, dst cudasys.CUdeviceptr) (io.Closer, error) {
	g.calls = append(g.calls, "launch")
	if gpu != g.session.Context() || shape != [3]int{2, 1, 2} || src != 4 || dst != 2 {
		return nil, errors.New("wrong launch arguments")
	}
	if g.launch != nil {
		return g, g.launch()
	}
	return g, nil
}

func (g *fakeGPU) Close() error {
	g.calls = append(g.calls, "release")
	return nil
}

type fakeJobBuffer struct {
	Buffer
	gpu *fakeGPU
}

func (b *fakeJobBuffer) H2D(ctx context.Context, src []byte) error {
	b.gpu.calls = append(b.gpu.calls, fmt.Sprintf("H2D %d", len(src)))
	b.gpu.input = bytes.Clone(src)
	return b.Buffer.H2D(ctx, src)
}

func (b *fakeJobBuffer) D2H(ctx context.Context, dst []byte) error {
	b.gpu.calls = append(b.gpu.calls, fmt.Sprintf("D2H %d", len(dst)))
	if err := b.Buffer.D2H(ctx, dst); err != nil {
		return err
	}
	dst[0], dst[1] = b.gpu.input[0], b.gpu.input[2]
	if b.gpu.download != nil {
		b.gpu.download()
	}
	return nil
}

func (b *fakeJobBuffer) Close() error {
	b.gpu.calls = append(b.gpu.calls, fmt.Sprintf("close %d", b.ptr))
	return nil
}
