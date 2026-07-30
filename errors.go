package cudakit

import "errors"

// ErrWorkerClosed is returned by Do after the worker has been closed.
var ErrWorkerClosed = errors.New("cudakit: worker closed")

// ErrWorkerPoisoned is returned by Do after a callback panicked.
var ErrWorkerPoisoned = errors.New("cudakit: worker poisoned")

// ErrRecursiveDo is returned when Do or Close is called from within a running
// callback.
var ErrRecursiveDo = errors.New("cudakit: recursive Do")
