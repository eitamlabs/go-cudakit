package cudakit

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"

	gocuda "github.com/eitamring/gocudrv/cuda"
	"github.com/eitamring/gocudrv/cudasys"
)

// ErrQueueFull means all running and waiting slots are occupied.
var ErrQueueFull = errors.New("cudakit: job queue full")

// Job describes packed input. The three positive dimensions multiply to
// len(Input). Use 1 for an unused dimension and remove any row padding.
type Job struct {
	FrameID   string // Caller metadata.
	Operation string
	Shape     [3]int
	Input     []byte
}

// Operation runs on the worker. OutputSize validates the shape and returns
// the exact byte count Launch will write. Launch borrows both pointers and
// returns any resources to close after the GPU finishes, even on error.
type Operation interface {
	OutputSize(shape [3]int) (int, error)
	Launch(ctx context.Context, gpu *gocuda.Context, shape [3]int, input, output cudasys.CUdeviceptr) (io.Closer, error)
}

// Limits bounds concurrent submissions and each input and output buffer.
type Limits struct {
	MaxJobs  int
	MaxBytes int
}

// Runner shares one worker across a fixed set of named operations.
type Runner struct {
	worker   *Worker
	ops      map[string]Operation
	slots    chan struct{}
	maxBytes int
	driver   jobDriver
}

// NewRunner opens one session. MaxJobs includes the running job.
func NewRunner(ctx context.Context, device int, limits Limits, ops map[string]Operation) (*Runner, error) {
	if limits.MaxJobs <= 0 || limits.MaxBytes <= 0 || len(ops) == 0 {
		return nil, errors.New("cudakit: positive job limits and operations required")
	}
	for name, op := range ops {
		if name == "" || op == nil {
			return nil, errors.New("cudakit: invalid operation")
		}
	}
	w, err := NewWorker(ctx, device)
	if err != nil {
		return nil, err
	}
	return &Runner{
		worker:   w,
		ops:      maps.Clone(ops),
		slots:    make(chan struct{}, limits.MaxJobs),
		maxBytes: limits.MaxBytes,
		driver:   cudaDriver{},
	}, nil
}

// Close waits for running work and releases the session. It is idempotent.
func (r *Runner) Close() error { return r.worker.Close() }

// Run borrows Input until it returns and gives the caller an owned result.
// It returns ErrQueueFull immediately when all slots are taken.
// A canceled job may finish on the device but never returns its output.
func (r *Runner) Run(ctx context.Context, j Job) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	op := r.ops[j.Operation]
	if op == nil {
		return nil, fmt.Errorf("cudakit: unknown operation %q", j.Operation)
	}
	n := 1
	for _, dim := range j.Shape {
		if dim <= 0 || n > r.maxBytes/dim {
			return nil, fmt.Errorf("cudakit: invalid or oversized shape %v", j.Shape)
		}
		n *= dim
	}
	if len(j.Input) != n {
		return nil, fmt.Errorf("cudakit: input length %d, want %d", len(j.Input), n)
	}
	select {
	case <-r.worker.quit:
		return nil, ErrWorkerClosed
	case r.slots <- struct{}{}:
		defer func() { <-r.slots }()
	default:
		return nil, ErrQueueFull
	}

	var result []byte
	err := r.worker.Do(ctx, func(s *Session) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		var err error
		result, err = r.execute(ctx, s, op, j)
		return err
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return result, nil
}

func (r *Runner) execute(ctx context.Context, s *Session, op Operation, j Job) (result []byte, err error) {
	size, err := op.OutputSize(j.Shape)
	if err != nil {
		return nil, err
	}
	if size <= 0 || size > r.maxBytes {
		return nil, fmt.Errorf("cudakit: invalid output length %d", size)
	}
	src, err := r.alloc(s, len(j.Input))
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	dst, err := r.alloc(s, size)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, dst.Close()) }()
	if err := src.H2D(ctx, j.Input); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := r.launch(ctx, s.Context(), op, j.Shape, src.DevicePtr(), dst.DevicePtr()); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	result = make([]byte, size)
	return result, dst.D2H(ctx, result)
}

func (r *Runner) alloc(s *Session, size int) (jobBuffer, error) {
	b, err := r.driver.alloc(s, size)
	if err != nil {
		return nil, err
	}
	if b.Size() != size {
		err := fmt.Errorf("cudakit: allocation length %d, want %d", b.Size(), size)
		return nil, errors.Join(err, b.Close())
	}
	return b, nil
}

func (r *Runner) launch(ctx context.Context, gpu *gocuda.Context, op Operation, shape [3]int, src, dst cudasys.CUdeviceptr) (err error) {
	var resources io.Closer
	defer func() {
		// Submitted kernels can outlive cancellation or a failed launch.
		err = errors.Join(err, r.driver.synchronize(gpu))
		if resources != nil {
			err = errors.Join(err, resources.Close())
		}
	}()
	resources, err = op.Launch(ctx, gpu, shape, src, dst)
	return err
}

type jobBuffer interface {
	Size() int
	DevicePtr() cudasys.CUdeviceptr
	H2D(context.Context, []byte) error
	D2H(context.Context, []byte) error
	Close() error
}

type jobDriver interface {
	alloc(*Session, int) (jobBuffer, error)
	synchronize(*gocuda.Context) error
}

type cudaDriver struct{}

func (cudaDriver) alloc(s *Session, n int) (jobBuffer, error) { return s.AllocBuffer(n) }

func (cudaDriver) synchronize(gpu *gocuda.Context) error {
	return gpu.Synchronize(context.Background())
}
