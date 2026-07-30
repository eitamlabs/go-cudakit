package ptxtest

import (
	"io/fs"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/eitamlabs/go-cudakit/ptx"
)

func TestAssetsVerify(t *testing.T) {
	assets, err := ptx.Open(files, "assets")
	if err != nil {
		t.Fatalf("Open embedded assets: %v", err)
	}
	if err := assets.VerifySources(files); err != nil {
		t.Fatalf("VerifySources embedded assets: %v", err)
	}
	build, err := fs.ReadFile(files, "assets/build.json")
	if err != nil {
		t.Fatalf("read build record: %v", err)
	}
	image, err := fs.ReadFile(files, "assets/increment.ptx")
	if err != nil {
		t.Fatalf("read PTX: %v", err)
	}
	source, err := fs.ReadFile(files, "increment.cu")
	if err != nil {
		t.Fatalf("read source: %v", err)
	}
	tests := []struct {
		name   string
		mutate func(fstest.MapFS)
		want   string
	}{
		{name: "PTX copy", mutate: func(copy fstest.MapFS) {
			copy["assets/increment.ptx"].Data[0] ^= 1
		}, want: "sha256"},
		{name: "source copy", mutate: func(copy fstest.MapFS) {
			copy["increment.cu"].Data[0] ^= 1
		}, want: "source increment.cu sha256"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			copy := fstest.MapFS{
				"assets/build.json":    &fstest.MapFile{Data: append([]byte(nil), build...)},
				"assets/increment.ptx": &fstest.MapFile{Data: append([]byte(nil), image...)},
				"increment.cu":         &fstest.MapFile{Data: append([]byte(nil), source...)},
			}
			tc.mutate(copy)
			got, openErr := ptx.Open(copy, "assets")
			if openErr == nil {
				openErr = got.VerifySources(copy)
			}
			if openErr == nil || !strings.Contains(openErr.Error(), tc.want) {
				t.Fatalf("corrupt copy error = %v, want %q", openErr, tc.want)
			}
		})
	}
}
