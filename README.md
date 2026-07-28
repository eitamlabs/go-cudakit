<img src="logo.svg" width="110" align="right" alt="go-cudakit logo">

# go-cudakit

Module path `github.com/eitamlabs/go-cudakit`.

Everything a `gocudrv` program writes before its first kernel launch: an
OS-locked CUDA worker thread, device buffers with host transfers, pitched
two-dimensional planes, alias checks that prove two kernel arguments do not
share device memory, and precompiled PTX shipped inside the binary.

## Why it exists

A CUDA context is thread-affine and Go goroutines migrate between OS threads, so
every program built on `gocudrv` begins by writing the same locked worker, the
same allocate, copy and free wrappers, the same row-pitch validation, and the
same development-time PTX pipeline. That preamble is identical across projects
and easy to get subtly wrong. Building it once, with the aliasing and pitch
checks already in it, is the whole point of this repository. Nothing here uses
cgo. Kernels are compiled to PTX at development time and embedded, so a shipped
binary needs a compatible NVIDIA driver rather than the CUDA toolkit.

## Status

Empty, deliberately.

The code this library will hold already exists and runs, inside a private
application that ships eleven PTX kernels through it today. It moves here when a
second program compiles against it, and not before. Creating a repository and
filling it are different acts, and anticipation is not a reason to move code.
Until then this is a bookmark.

One consequence of waiting: the source packages are internal to their current
home, so Go's internal rule means none of these names is public API yet. Every
exported name gets chosen at the moment of the move rather than inherited from
the private original.

## Dependencies

`gocudrv`, and nothing else. That is a permanent constraint on the design, not a
description of the current state.

## License

MIT. See [LICENSE](LICENSE).
