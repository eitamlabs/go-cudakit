// Package ptxtest provides the committed PTX fixture used by cudakit tests.
package ptxtest

import (
	"embed"
	"io/fs"
)

//go:embed increment.cu assets/build.json assets/*.ptx
var files embed.FS

// Files returns the embedded source and artifact filesystem.
func Files() fs.FS { return files }
