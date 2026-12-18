<img src="logo.svg" width="110" align="right" alt="go-cudakit logo">

# go-cudakit

go-cudakit is the small layer I wanted between "I can call the CUDA driver from Go" and "I can run my kernel safely from a real program". It sits on top of [gocudrv](https://github.com/eitamring/gocudrv), which talks to the NVIDIA driver with no cgo, and takes care of the boring, easy-to-get-wrong parts: one worker that owns the GPU context, device buffers, a bounded job runner, and precompiled PTX you can ship inside your binary.

## Why it exists

CUDA remembers the current context per OS thread. Go moves goroutines between OS threads whenever it likes. Put those together and you get crashes that only show up under load. go-cudakit gives each GPU one worker pinned to one OS thread, and every piece of GPU work runs as a callback on that worker. Your goroutines never touch the driver directly, so there is nothing to hold wrong.

## When to use it

- You have a Go service or tool that needs a few custom kernels, not a whole ML framework.
- Several goroutines want to share one GPU without fighting over the context or the same buffers.
- You want a single static binary that runs on any machine with an NVIDIA driver, without installing the CUDA Toolkit there.
- You would rather get "queue full" back right away than pile up unbounded GPU work.

If you need cuBLAS, cuDNN or a tensor library, this is not it. go-cudakit is for running your own kernels well.

## Install

```sh
go get github.com/eitamlabs/go-cudakit
```

You need Go 1.24 or later. To run GPU work, you need an NVIDIA GPU and its driver on Linux, WSL2 or Windows. Building needs neither cgo nor the CUDA Toolkit.

## A first kernel

Save this as `main.go` in an empty module and run `go run .`. One GPU thread writes 42 into a one-byte buffer, and the program copies it back and prints it.

```go
package main

import (
	"context"
	"fmt"

	"github.com/eitamlabs/go-cudakit"
	"github.com/eitamring/gocudrv/cuda"
)

const ptx = `
.version 6.0
.target sm_50
.address_size 64

.visible .entry writeByte(.param .u64 dst) {
    .reg .b64 ptr;
    ld.param.u64 ptr, [dst];
    st.global.u8 [ptr], 42;
    ret;
}
`

func main() {
	check := func(err error) {
		if err != nil {
			panic(err)
		}
	}
	ctx := context.Background()
	w, err := cudakit.NewWorker(ctx, 0)
	check(err)
	defer func() { check(w.Close()) }()

	out := make([]byte, 1)
	err = w.Do(ctx, func(s *cudakit.Session) error {
		buf, err := s.AllocBuffer(len(out))
		if err != nil {
			return err
		}
		defer func() { check(buf.Close()) }()

		mod, err := s.Context().LoadModule([]byte(ptx))
		if err != nil {
			return err
		}
		defer func() { check(mod.Close()) }()
		kernel, err := mod.Function("writeByte")
		if err != nil {
			return err
		}
		if err := kernel.Launch(ctx, cuda.LaunchConfig1D(1, 1), cuda.ArgDevicePtr(buf.DevicePtr())); err != nil {
			return err
		}
		if err := s.Context().Synchronize(ctx); err != nil {
			return err
		}
		return buf.D2H(ctx, out)
	})
	check(err)
	fmt.Println(out[0]) // 42
}
```

The PTX is just a string in your program. The driver compiles it for your GPU when the module loads.

## What's inside

- **Worker and Session.** `NewWorker` opens the device's primary context on one locked OS thread. `Do` runs your callback there and waits for it to return.
- **Buffers.** `AllocBuffer` gives you linear device memory with `H2D` and `D2H` copies.
- **Runner.** `NewRunner` shares one worker across a fixed set of named operations, with limits on how many jobs run or wait and how big each input and output can be. When every slot is taken, `Run` returns `ErrQueueFull` straight away.
- **ptx package.** It verifies a directory of precompiled PTX against its build record, so the kernels you ship are exactly the ones you built and tested. Embed it with `embed.FS` and load it through the session.

## Status and honest limits

go-cudakit is pre-1.0, and the API may still change.

- Buffers are linear byte allocations, and copies need a slice of exactly the buffer's size.
- You write the kernels and pass their arguments yourself. Use `Session.Context()` for anything gocudrv offers.
- `Do` returns when your callback returns, but a kernel can still be running then. Synchronize before you read results or free what the kernel uses.
- Calling `Do` or `Close` on a worker from inside its own callback returns `ErrRecursiveDo` instead of deadlocking.
- Tested on an RTX 4070 Ti on Windows. Other GPUs and Linux should work through gocudrv, but I have not measured them here.

## Tests

`go test ./...` runs everywhere. The GPU tests need a device:

```sh
go test -tags cuda_integration -count=1 ./...
```

## License

MIT. See [LICENSE](LICENSE).
