<img src="logo.svg" width="110" align="right" alt="go-cudakit logo">

# go-cudakit

Module path `github.com/eitamlabs/go-cudakit`.

Everything a `gocudrv` program writes before its first kernel launch: an
OS-locked CUDA worker thread, device buffers, pitched 2D planes, alias checks
between kernel arguments, and precompiled PTX embedded in the binary. Pure Go,
no cgo; a shipped binary needs an NVIDIA driver, not the CUDA toolkit.

## Status

Empty, deliberately. The code exists and runs in a private application today. It
moves here when a second program compiles against it, and not before.

## Dependencies

`gocudrv`, and nothing else.

## License

MIT. See [LICENSE](LICENSE).
