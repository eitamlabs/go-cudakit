package cudakit

import (
	"context"
	"fmt"

	gocuda "github.com/eitamring/gocudrv/cuda"
	"github.com/eitamring/gocudrv/cudasys"
)

// Buffer is a linear device allocation. A zero-size buffer owns no memory.
type Buffer struct {
	ptr  cudasys.CUdeviceptr
	size int
	buf  *gocuda.Buffer[uint8]
}

// AllocBuffer allocates size bytes of device memory. A size of zero returns an
// empty buffer whose copies are no-ops.
func (s *Session) AllocBuffer(size int) (*Buffer, error) {
	if size < 0 {
		return nil, fmt.Errorf("cudakit: negative buffer size %d", size)
	}
	if size == 0 {
		return &Buffer{}, nil
	}
	buf, err := gocuda.Alloc[uint8](s.ctx, size)
	if err != nil {
		return nil, fmt.Errorf("cudakit: alloc %d bytes: %w", size, err)
	}
	return &Buffer{ptr: buf.DevicePtr(), size: size, buf: buf}, nil
}

// DevicePtr returns the raw device pointer for kernel arguments.
func (b *Buffer) DevicePtr() cudasys.CUdeviceptr { return b.ptr }

// Size returns the buffer length in bytes.
func (b *Buffer) Size() int { return b.size }

// Close releases the buffer and clears its observable state. It is idempotent.
func (b *Buffer) Close() error {
	if b.buf == nil {
		return nil
	}
	err := b.buf.Close()
	b.buf = nil
	b.ptr = 0
	b.size = 0
	return err
}

// H2D copies src into the buffer. len(src) must equal Size.
func (b *Buffer) H2D(ctx context.Context, src []byte) error {
	if len(src) != b.size {
		return fmt.Errorf("cudakit: H2D length %d, want %d", len(src), b.size)
	}
	if b.buf == nil {
		return nil
	}
	return b.buf.CopyFrom(ctx, src)
}

// D2H copies the buffer into dst. len(dst) must equal Size.
func (b *Buffer) D2H(ctx context.Context, dst []byte) error {
	if len(dst) != b.size {
		return fmt.Errorf("cudakit: D2H length %d, want %d", len(dst), b.size)
	}
	if b.buf == nil {
		return nil
	}
	return b.buf.CopyTo(ctx, dst)
}
