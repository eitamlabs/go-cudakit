//go:build cuda_integration

package cudakit

import (
	"context"
	"crypto/sha256"
	"errors"
	"io"
	"testing"

	gocuda "github.com/eitamring/gocudrv/cuda"
	"github.com/eitamring/gocudrv/cudasys"
)

func TestJobChecksum(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	const size = 256
	op := &invertBytes{}
	r, err := NewRunner(t.Context(), requireCUDA(t), Limits{MaxJobs: 2, MaxBytes: size}, map[string]Operation{"invert": op})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := r.Close(); err != nil {
			t.Error(err)
		}
	}()
	j := Job{Operation: "invert", Shape: [3]int{8, 8, 4}, Input: make([]byte, size)}
	expected := make([]byte, size)
	for i := range j.Input {
		j.Input[i] = byte(i)
		expected[i] = ^byte(i)
	}
	want := sha256.Sum256(expected)
	for i := range 100 {
		result, err := r.Run(t.Context(), j)
		if err != nil {
			t.Fatalf("job %d: %v", i, err)
		}
		if got := sha256.Sum256(result); got != want {
			t.Fatalf("job %d: checksum %x, want %x", i, got, want)
		}
	}
	t.Logf("100 jobs on one CUDA context, SHA256 %x", want)
}

type invertBytes struct {
	gpu *gocuda.Context
}

func (*invertBytes) OutputSize(shape [3]int) (int, error) {
	return shape[0] * shape[1] * shape[2], nil
}

func (op *invertBytes) Launch(ctx context.Context, gpu *gocuda.Context, shape [3]int, src, dst cudasys.CUdeviceptr) (io.Closer, error) {
	if op.gpu != nil && op.gpu != gpu {
		return nil, errors.New("CUDA context changed between jobs")
	}
	op.gpu = gpu
	mod, err := gpu.LoadModule([]byte(invertPTX))
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("invert")
	if err != nil {
		return mod, err
	}
	n := shape[0] * shape[1] * shape[2]
	return mod, fn.Launch(ctx, gocuda.LaunchConfig1D(n, n), gocuda.ArgDevicePtr(src), gocuda.ArgDevicePtr(dst))
}

// One block, one thread per byte.
const invertPTX = `
.version 7.0
.target sm_75
.address_size 64
.visible .entry invert(.param .u64 src, .param .u64 dst) {
    .reg .b64 a, b, offset;
    .reg .b32 i, value;
    ld.param.u64 a, [src];
    ld.param.u64 b, [dst];
    mov.u32 i, %tid.x;
    cvt.u64.u32 offset, i;
    add.u64 a, a, offset;
    add.u64 b, b, offset;
    ld.global.u8 value, [a];
    xor.b32 value, value, 255;
    st.global.u8 [b], value;
    ret;
}
`
