package cudakit

import (
	"context"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"testing"

	gocuda "github.com/eitamring/gocudrv/cuda"
)

var errSentinel = errors.New("sentinel")

func newTestWorker(t *testing.T, device int) *Worker {
	t.Helper()
	w, err := NewWorker(context.Background(), device)
	if err != nil {
		t.Fatalf("new worker on device %d: %v", device, err)
	}
	return w
}

func requireCUDA(t *testing.T) int {
	t.Helper()
	device, diag, skip, fatal := probeDevice()
	if fatal != nil {
		t.Fatalf("cuda probe failed: %v [%s]", fatal, diag)
	}
	if skip != "" {
		msg := skip
		if diag != "" {
			msg = skip + " [" + diag + "]"
		}
		if os.Getenv("CUDAKIT_REQUIRE_CUDA") == "1" {
			t.Fatalf("CUDAKIT_REQUIRE_CUDA=1 but CUDA unavailable: %s", msg)
		}
		t.Skipf("skipping GPU test: %s", msg)
	}
	return device
}

func probeDevice() (device int, diag string, skip string, fatal error) {
	if err := gocuda.Init(); err != nil {
		if strings.HasPrefix(err.Error(), "cuda: load library") {
			return -1, "", "cuda driver library not present: " + err.Error(), nil
		}
		return -1, "", "", fmt.Errorf("cuda init: %w", err)
	}
	n, err := gocuda.DeviceCount()
	if err != nil {
		return -1, "", "", fmt.Errorf("device count: %w", err)
	}
	if n == 0 {
		return -1, "", "no CUDA devices present", nil
	}
	best, bestMajor, bestMinor := -1, -1, -1
	var b strings.Builder
	for i := 0; i < n; i++ {
		d, err := gocuda.GetDevice(i)
		if err != nil {
			return -1, "", "", fmt.Errorf("get device %d: %w", i, err)
		}
		major, minor, err := d.ComputeCapability()
		if err != nil {
			return -1, "", "", fmt.Errorf("compute capability device %d: %w", i, err)
		}
		name, _ := d.Name()
		fmt.Fprintf(&b, "device %d %q cc %d.%d; ", i, name, major, minor)
		if major > bestMajor || major == bestMajor && minor > bestMinor {
			best, bestMajor, bestMinor = i, major, minor
		}
	}
	drv, _ := gocuda.DriverVersion()
	return best, fmt.Sprintf("driver %d; %s", drv, strings.TrimSpace(b.String())), "", nil
}

func TestGoroutineID(t *testing.T) {
	ids := make(chan int64, 2)
	for range 2 {
		go func() {
			ids <- goroutineID()
		}()
	}
	first, second := <-ids, <-ids
	if first == 0 || second == 0 {
		t.Fatalf("goroutine IDs = %d, %d; want nonzero", first, second)
	}
	if first == second {
		t.Fatalf("goroutine IDs = %d, %d; want distinct", first, second)
	}
}

func TestWorkerDoPropagatesResult(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	ran := false
	err := w.Do(context.Background(), func(s *Session) error {
		ran = s != nil
		return errSentinel
	})
	if !errors.Is(err, errSentinel) {
		t.Errorf("Do err = %v, want %v", err, errSentinel)
	}
	if !ran {
		t.Error("callback did not run with a non-nil Session")
	}
}

func TestWorkerCloseIdempotentAndRejects(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)

	if err := w.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := w.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	err := w.Do(context.Background(), func(*Session) error { return nil })
	if !errors.Is(err, ErrWorkerClosed) {
		t.Errorf("Do after Close = %v, want %v", err, ErrWorkerClosed)
	}
}

func TestWorkerRecursiveDo(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	var inner, closeErr error
	outer := w.Do(context.Background(), func(*Session) error {
		inner = w.Do(context.Background(), func(*Session) error { return nil })
		closeErr = w.Close()
		return inner
	})
	if !errors.Is(outer, ErrRecursiveDo) {
		t.Errorf("recursive Do = %v, want %v", outer, ErrRecursiveDo)
	}
	if !errors.Is(closeErr, ErrRecursiveDo) {
		t.Errorf("recursive Close = %v, want %v", closeErr, ErrRecursiveDo)
	}
}

func TestWorkerPoison(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	err := w.Do(context.Background(), func(*Session) error { panic("boom") })
	if !errors.Is(err, ErrWorkerPoisoned) {
		t.Errorf("panicking Do = %v, want %v", err, ErrWorkerPoisoned)
	}
	next := w.Do(context.Background(), func(*Session) error { return nil })
	if !errors.Is(next, ErrWorkerPoisoned) {
		t.Errorf("Do after poison = %v, want %v", next, ErrWorkerPoisoned)
	}
}

// TestWorkerPoisonRejectsEnqueuedJob pins the serve-side poison recheck for a
// job enqueued behind a panicking callback.
func TestWorkerPoisonRejectsEnqueuedJob(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	gateServing := make(chan struct{})
	release := make(chan struct{})
	go func() {
		_ = w.Do(context.Background(), func(*Session) error {
			close(gateServing)
			<-release
			panic("boom")
		})
	}()
	<-gateServing

	victimEntered := make(chan struct{})
	victimRan := false
	victimResult := make(chan error, 1)
	go func() {
		close(victimEntered)
		victimResult <- w.Do(context.Background(), func(*Session) error {
			victimRan = true
			return nil
		})
	}()
	<-victimEntered
	for range 1000 {
		runtime.Gosched()
	}
	close(release)

	if err := <-victimResult; !errors.Is(err, ErrWorkerPoisoned) {
		t.Errorf("victim Do = %v, want %v", err, ErrWorkerPoisoned)
	}
	if victimRan {
		t.Error("victim callback ran after the worker was poisoned")
	}
}

func TestWorkerCancelPreventsEnqueue(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	ran := false
	err := w.Do(ctx, func(*Session) error {
		ran = true
		return nil
	})
	if !errors.Is(err, context.Canceled) {
		t.Errorf("canceled Do = %v, want %v", err, context.Canceled)
	}
	if ran {
		t.Error("callback ran despite canceled context")
	}
}

func TestNewWorkerCanceledContext(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	w, err := NewWorker(ctx, device)
	if w != nil {
		closeWorker(t, w)
		return
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("NewWorker error = %v, want %v", err, context.Canceled)
	}
}

func closeWorker(t *testing.T, w *Worker) {
	t.Helper()
	if err := w.Close(); err != nil {
		t.Errorf("worker close: %v", err)
	}
}
