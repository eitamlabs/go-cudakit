package ptx

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io/fs"
	"strings"
	"testing"
	"testing/fstest"
)

const (
	testSource = "extern \"C\" __global__ void increment() {}\n"
	testPTX    = ".version 7.5\n.target sm_75\n.address_size 64\n.visible .entry increment(\n)\n{\n ret;\n}\n"
)

type faultFS struct {
	base        fstest.MapFS
	readFileErr map[string]error
	readDirErr  map[string]error
}

func (f faultFS) Open(name string) (fs.File, error) { return f.base.Open(name) }

func (f faultFS) ReadFile(name string) ([]byte, error) {
	if err := f.readFileErr[name]; err != nil {
		return nil, err
	}
	return f.base.ReadFile(name)
}

func (f faultFS) ReadDir(name string) ([]fs.DirEntry, error) {
	if err := f.readDirErr[name]; err != nil {
		return nil, err
	}
	return f.base.ReadDir(name)
}

func TestOpenStrictJSON(t *testing.T) {
	valid := testFiles(t)
	tests := []struct {
		name string
		data string
		want string
	}{
		{name: "malformed", data: "{", want: "EOF"},
		{name: "trailing", data: string(valid["assets/build.json"].Data) + `{}`, want: "trailing"},
		{name: "duplicate", data: strings.Replace(
			string(valid["assets/build.json"].Data), `"version":1`, `"version":1,"version":1`, 1),
			want: "duplicate JSON key"},
		{name: "unknown", data: strings.Replace(
			string(valid["assets/build.json"].Data), `"version":1`, `"version":1,"extra":true`, 1),
			want: "unknown field"},
		{name: "version", data: strings.Replace(
			string(valid["assets/build.json"].Data), `"version":1`, `"version":2`, 1),
			want: "unsupported version"},
		{name: "case-folded duplicate", data: strings.Replace(
			string(valid["assets/build.json"].Data), `"version":1`, `"version":2,"Version":1`, 1),
			want: "duplicate JSON key"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			files := cloneFiles(valid)
			files["assets/build.json"].Data = []byte(tc.data)
			_, err := Open(files, "assets")
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Open error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestOpenRejectsCorruption(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Build, fstest.MapFS)
		want   string
	}{
		{name: "empty nvcc", mutate: func(b *Build, _ fstest.MapFS) { b.NVCC = "" }, want: "empty nvcc"},
		{name: "empty arch", mutate: func(b *Build, _ fstest.MapFS) { b.Arch = "" }, want: "architecture"},
		{name: "empty modules", mutate: func(b *Build, _ fstest.MapFS) { b.Modules = nil }, want: "module list"},
		{name: "invalid name", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Name = "bad/name"
		}, want: "invalid name"},
		{name: "source filename", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Source = "other.cu"
		}, want: "want \"increment.cu\""},
		{name: "ptx filename", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].PTX = "other.ptx"
		}, want: "want \"increment.ptx\""},
		{name: "source digest", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].SourceSHA256 = strings.ToUpper(b.Modules[0].SourceSHA256)
		}, want: "invalid source sha256"},
		{name: "ptx digest", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].PTXSHA256 = ""
		}, want: "invalid PTX sha256"},
		{name: "empty flag", mutate: func(b *Build, _ fstest.MapFS) {
			b.Flags = append(b.Flags, "")
		}, want: "invalid flag"},
		{name: "duplicate flag", mutate: func(b *Build, _ fstest.MapFS) {
			b.Flags = append(b.Flags, b.Flags[0])
		}, want: "duplicate flag"},
		{name: "empty symbols", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Symbols = nil
		}, want: "empty symbol list"},
		{name: "invalid symbol", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Symbols[0] = "bad symbol"
		}, want: "invalid symbol"},
		{name: "duplicate symbol", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Symbols = append(b.Modules[0].Symbols, "increment")
		}, want: "duplicate symbol"},
		{name: "duplicate module", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules = append(b.Modules, b.Modules[0])
		}, want: "duplicate module"},
		{name: "missing ptx", mutate: func(_ *Build, files fstest.MapFS) {
			delete(files, "assets/increment.ptx")
		}, want: "read assets/increment.ptx"},
		{name: "ptx mismatch", mutate: func(_ *Build, files fstest.MapFS) {
			files["assets/increment.ptx"].Data[0] ^= 1
		}, want: "sha256"},
		{name: "orphan ptx", mutate: func(_ *Build, files fstest.MapFS) {
			files["assets/orphan.ptx"] = &fstest.MapFile{Data: []byte(testPTX)}
		}, want: "orphan PTX"},
		{name: "symbol set", mutate: func(b *Build, _ fstest.MapFS) {
			b.Modules[0].Symbols[0] = "other"
		}, want: "differ from recorded"},
		{name: "duplicate entry masks a symbol", mutate: func(b *Build, files fstest.MapFS) {
			data := []byte(testPTX + "\n.visible .entry increment(\n)\n")
			files["assets/increment.ptx"] = &fstest.MapFile{Data: data}
			b.Modules[0].PTXSHA256 = digest(data)
			b.Modules[0].Symbols = []string{"increment", "other"}
		}, want: "differ from recorded"},
		{name: "entry hidden in a comment", mutate: func(b *Build, files fstest.MapFS) {
			data := []byte("/*\n.visible .entry ghost(\n*/\n" + testPTX)
			files["assets/increment.ptx"] = &fstest.MapFile{Data: data}
			b.Modules[0].PTXSHA256 = digest(data)
			b.Modules[0].Symbols = []string{"ghost", "increment"}
		}, want: "differ from recorded"},
		{name: "empty flag list", mutate: func(b *Build, _ fstest.MapFS) {
			b.Flags = nil
		}, want: "empty flag list"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			files := testFiles(t)
			build := readBuild(t, files)
			tc.mutate(&build, files)
			writeBuild(t, files, build)
			_, err := Open(files, "assets")
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Open error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestOpenRejectsIOFailures(t *testing.T) {
	files := testFiles(t)
	tests := []struct {
		name string
		fsys fs.FS
		dir  string
		want string
	}{
		{name: "nil filesystem", want: "nil filesystem"},
		{name: "invalid directory", fsys: files, dir: "../assets", want: "invalid directory"},
		{name: "missing build", fsys: fstest.MapFS{}, dir: "assets", want: "build.json"},
		{name: "unreadable directory", fsys: faultFS{
			base: files, readDirErr: map[string]error{"assets": fs.ErrPermission},
		}, dir: "assets", want: "permission denied"},
		{name: "unreadable ptx", fsys: faultFS{
			base: files, readFileErr: map[string]error{"assets/increment.ptx": fs.ErrPermission},
		}, dir: "assets", want: "permission denied"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Open(tc.fsys, tc.dir)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Open error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestBuildComputeCapability(t *testing.T) {
	tests := []struct {
		arch       string
		major      int
		minor      int
		shouldFail bool
	}{
		{arch: "compute_75", major: 7, minor: 5},
		{arch: "compute_90", major: 9, minor: 0},
		{arch: "compute_120", major: 12, minor: 0},
		{arch: "compute_9", shouldFail: true},
		{arch: "compute_075", shouldFail: true},
		{arch: "compute_00", shouldFail: true},
		{arch: "sm_75", shouldFail: true},
		{arch: "", shouldFail: true},
		{arch: "compute_75a", shouldFail: true},
		{arch: "compute_" + strings.Repeat("9", 100), shouldFail: true},
	}
	for _, tc := range tests {
		t.Run(tc.arch, func(t *testing.T) {
			major, minor, err := (Build{Arch: tc.arch}).ComputeCapability()
			if tc.shouldFail && err == nil {
				t.Fatalf("ComputeCapability = %d, %d, nil", major, minor)
			}
			if !tc.shouldFail && (err != nil || major != tc.major || minor != tc.minor) {
				t.Fatalf("ComputeCapability = %d, %d, %v, want %d, %d",
					major, minor, err, tc.major, tc.minor)
			}
		})
	}
}

func TestOpenSnapshotsMutableFS(t *testing.T) {
	files := testFiles(t)
	assets, err := Open(files, "assets")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	image, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("Image: %v", err)
	}
	wantBytes := image.Bytes()
	wantBuild := assets.Build()
	files["assets/increment.ptx"].Data[0] ^= 1
	files["assets/build.json"].Data = []byte("{}")
	got, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("Image after mutation: %v", err)
	}
	if string(got.Bytes()) != string(wantBytes) {
		t.Fatal("image changed after filesystem mutation")
	}
	if assets.Build().NVCC != wantBuild.NVCC {
		t.Fatal("build changed after filesystem mutation")
	}
}

func TestAccessorsReturnDeepCopies(t *testing.T) {
	assets, err := Open(testFiles(t), "assets")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	build := assets.Build()
	build.Flags[0] = "changed"
	build.Modules[0].Symbols[0] = "changed"
	image, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("Image: %v", err)
	}
	imageBuild := image.Build()
	module := image.Module()
	data := image.Bytes()
	imageBuild.Flags[0] = "changed"
	imageBuild.Modules[0].Symbols[0] = "changed"
	module.Symbols[0] = "changed"
	data[0] ^= 1
	freshBuild := assets.Build()
	freshImage, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("fresh Image: %v", err)
	}
	if freshBuild.Flags[0] == "changed" || freshBuild.Modules[0].Symbols[0] == "changed" {
		t.Fatal("Assets.Build shares mutable slices")
	}
	if freshImage.Build().Flags[0] == "changed" ||
		freshImage.Module().Symbols[0] == "changed" ||
		freshImage.Bytes()[0] != testPTX[0] {
		t.Fatal("Image accessor shares mutable storage")
	}
	if image.Build().Flags[0] == "changed" ||
		image.Module().Symbols[0] == "changed" ||
		image.Bytes()[0] != testPTX[0] {
		t.Fatal("Image accessors share storage with earlier returns")
	}
}

func TestVerifySources(t *testing.T) {
	assets, err := Open(testFiles(t), "assets")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	tests := []struct {
		name   string
		src    fs.FS
		want   string
		wantOK bool
	}{
		{name: "good", src: fstest.MapFS{
			"increment.cu": &fstest.MapFile{Data: []byte(testSource)},
		}, wantOK: true},
		{name: "missing", src: fstest.MapFS{
			"other.txt": &fstest.MapFile{Data: []byte("other")},
		}, want: "increment.cu"},
		{name: "mismatch", src: fstest.MapFS{
			"increment.cu": &fstest.MapFile{Data: []byte("changed")},
		}, want: "sha256"},
		{name: "unlisted", src: fstest.MapFS{
			"increment.cu": &fstest.MapFile{Data: []byte(testSource)},
			"other.cu":     &fstest.MapFile{Data: []byte("other")},
		}, want: "unlisted source"},
		{name: "unreadable directory", src: faultFS{
			base:       fstest.MapFS{"increment.cu": &fstest.MapFile{Data: []byte(testSource)}},
			readDirErr: map[string]error{".": fs.ErrPermission},
		}, want: "permission denied"},
		{name: "unreadable source", src: faultFS{
			base:        fstest.MapFS{"increment.cu": &fstest.MapFile{Data: []byte(testSource)}},
			readFileErr: map[string]error{"increment.cu": fs.ErrPermission},
		}, want: "permission denied"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := assets.VerifySources(tc.src)
			if tc.wantOK && err != nil {
				t.Fatalf("VerifySources: %v", err)
			}
			if !tc.wantOK && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("VerifySources error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestImageUnknown(t *testing.T) {
	assets, err := Open(testFiles(t), "assets")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := assets.Image("missing"); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("Image error = %v", err)
	}
}

func testFiles(t *testing.T) fstest.MapFS {
	t.Helper()
	build := Build{
		Version: FormatVersion,
		NVCC:    "Build cuda_test",
		Arch:    "compute_75",
		Flags:   []string{"--ptx", "--gpu-architecture=compute_75", "--fmad=false"},
		Modules: []Module{{
			Name:         "increment",
			Source:       "increment.cu",
			SourceSHA256: testDigest(testSource),
			PTX:          "increment.ptx",
			PTXSHA256:    testDigest(testPTX),
			Symbols:      []string{"increment"},
		}},
	}
	files := fstest.MapFS{
		"assets/increment.ptx": &fstest.MapFile{Data: []byte(testPTX)},
	}
	writeBuild(t, files, build)
	return files
}

func cloneFiles(files fstest.MapFS) fstest.MapFS {
	out := make(fstest.MapFS, len(files))
	for name, file := range files {
		copy := *file
		copy.Data = append([]byte(nil), file.Data...)
		out[name] = &copy
	}
	return out
}

func readBuild(t *testing.T, files fstest.MapFS) Build {
	t.Helper()
	var build Build
	if err := json.Unmarshal(files["assets/build.json"].Data, &build); err != nil {
		t.Fatalf("decode build: %v", err)
	}
	return build
}

func writeBuild(t *testing.T, files fstest.MapFS, build Build) {
	t.Helper()
	data, err := json.Marshal(build)
	if err != nil {
		t.Fatalf("encode build: %v", err)
	}
	files["assets/build.json"] = &fstest.MapFile{Data: data}
}

func testDigest(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}
