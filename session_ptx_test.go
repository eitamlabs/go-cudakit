package cudakit

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/eitamlabs/go-cudakit/internal/ptxtest"
	"github.com/eitamlabs/go-cudakit/ptx"
	gocuda "github.com/eitamring/gocudrv/cuda"
)

func TestSessionModuleValidation(t *testing.T) {
	image := fixtureImage(t)
	tests := []struct {
		name string
		call func() error
		want string
	}{
		{name: "zero image", call: func() error {
			return new(Session).LoadModule(ptx.Image{})
		}, want: "zero image"},
		{name: "invalid session", call: func() error {
			return new(Session).LoadModule(image)
		}, want: "invalid session"},
		{name: "unloaded module", call: func() error {
			_, err := new(Session).Function("increment", "increment")
			return err
		}, want: "not loaded"},
		{name: "empty symbol", call: func() error {
			_, err := new(Session).Function("increment", "")
			return err
		}, want: "empty symbol"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.call()
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestSessionIncrementLifecycle(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	image := fixtureImage(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	err := w.Do(context.Background(), func(s *Session) error {
		if err := s.LoadModule(image); err != nil {
			return err
		}
		if err := s.LoadModule(image); err != nil {
			return fmt.Errorf("duplicate load: %w", err)
		}
		if count := s.LoadedModuleCount(); count != 1 {
			return fmt.Errorf("loaded module count = %d, want 1", count)
		}
		function, err := s.Function("increment", "increment")
		if err != nil {
			return err
		}
		cached, err := s.Function("increment", "increment")
		if err != nil {
			return err
		}
		if cached != function {
			return fmt.Errorf("Function did not return cached pointer")
		}
		return launchIncrement(s, function)
	})
	if err != nil {
		t.Fatalf("increment lifecycle: %v", err)
	}
}

func TestSessionRejectsDifferentImage(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	first := fixtureImage(t)
	second := changedFixtureImage(t, func(data []byte) []byte {
		index := bytes.Index(data, []byte("Generated"))
		if index < 0 {
			t.Fatal("fixture has no Generated comment")
		}
		data[index] = 'g'
		return data
	})
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	err := w.Do(context.Background(), func(s *Session) error {
		if err := s.LoadModule(first); err != nil {
			return err
		}
		err := s.LoadModule(second)
		if err == nil {
			return fmt.Errorf("different image load succeeded")
		}
		firstDigest := first.Module().PTXSHA256
		secondDigest := second.Module().PTXSHA256
		text := err.Error()
		if !strings.Contains(text, firstDigest) || !strings.Contains(text, secondDigest) {
			return fmt.Errorf("duplicate error lacks both digests: %w", err)
		}
		if count := s.LoadedModuleCount(); count != 1 {
			return fmt.Errorf("loaded module count = %d, want 1", count)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("different image rejection: %v", err)
	}
}

func TestSessionRejectsUndeclaredSymbol(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	image := fixtureImage(t)
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	err := w.Do(context.Background(), func(s *Session) error {
		if err := s.LoadModule(image); err != nil {
			return err
		}
		_, err := s.Function("increment", "missing")
		if err == nil || !strings.Contains(err.Error(), "not declared") {
			return fmt.Errorf("Function error = %v, want undeclared symbol", err)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("undeclared symbol rejection: %v", err)
	}
}

func TestSessionJITErrorProvenance(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	image := changedFixtureImage(t, func(data []byte) []byte {
		changed := bytes.Replace(data, []byte("ret;"), []byte("wat;"), 1)
		if bytes.Equal(changed, data) {
			t.Fatal("fixture has no ret instruction")
		}
		return changed
	})
	w := newTestWorker(t, device)
	defer closeWorker(t, w)

	err := w.Do(context.Background(), func(s *Session) error {
		err := s.LoadModule(image)
		if err == nil {
			return fmt.Errorf("invalid PTX loaded")
		}
		return verifyJITError(image, err)
	})
	if err != nil {
		t.Fatalf("JIT provenance: %v", err)
	}
}

func launchIncrement(s *Session, function *gocuda.Function) error {
	const size = 257
	source := make([]byte, size)
	for index := range source {
		source[index] = byte(index*17 + 3)
	}
	input, err := s.AllocBuffer(size)
	if err != nil {
		return err
	}
	defer func() { _ = input.Close() }()
	output, err := s.AllocBuffer(size)
	if err != nil {
		return err
	}
	defer func() { _ = output.Close() }()
	if err := input.H2D(context.Background(), source); err != nil {
		return err
	}
	err = function.Launch(context.Background(), gocuda.LaunchConfig1D(size, 128),
		gocuda.ArgDevicePtr(input.DevicePtr()),
		gocuda.ArgDevicePtr(output.DevicePtr()),
		gocuda.ArgValue(int32(size)))
	if err != nil {
		return err
	}
	if err := s.Context().Synchronize(context.Background()); err != nil {
		return err
	}
	got := make([]byte, size)
	if err := output.D2H(context.Background(), got); err != nil {
		return err
	}
	for index, value := range got {
		if want := source[index] + 1; value != want {
			return fmt.Errorf("output[%d] = %d, want %d", index, value, want)
		}
	}
	return nil
}

func verifyJITError(image ptx.Image, loadErr error) error {
	build := image.Build()
	module := image.Module()
	text := loadErr.Error()
	wants := []string{
		`module "` + module.Name + `"`,
		`source "` + module.Source + `"`,
		`ptx "` + module.PTX + `"`,
		"recorded sha256 " + module.PTXSHA256,
		"computed sha256 " + module.PTXSHA256,
		`arch "` + build.Arch + `"`,
		`nvcc "` + build.NVCC + `"`,
		"bytes " + strconv.Itoa(len(image.Bytes())),
		"driver error:",
		"jit error:",
	}
	wants = append(wants, build.Flags...)
	for _, want := range wants {
		if !strings.Contains(text, want) {
			return fmt.Errorf("load error lacks %q: %w", want, loadErr)
		}
	}
	index := strings.Index(text, "jit error:")
	if index < 0 || strings.TrimSpace(text[index+len("jit error:"):]) == "" {
		return fmt.Errorf("load error has empty JIT log: %w", loadErr)
	}
	return nil
}

func fixtureImage(t *testing.T) ptx.Image {
	t.Helper()
	assets, err := ptx.Open(ptxtest.Files(), "assets")
	if err != nil {
		t.Fatalf("Open fixture: %v", err)
	}
	image, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("fixture Image: %v", err)
	}
	return image
}

func changedFixtureImage(t *testing.T, mutate func([]byte) []byte) ptx.Image {
	t.Helper()
	original := fixtureImage(t)
	data := mutate(original.Bytes())
	build := original.Build()
	sum := sha256.Sum256(data)
	build.Modules[0].PTXSHA256 = hex.EncodeToString(sum[:])
	record, err := json.Marshal(build)
	if err != nil {
		t.Fatalf("encode changed build: %v", err)
	}
	files := fstest.MapFS{
		"assets/build.json":    &fstest.MapFile{Data: record},
		"assets/increment.ptx": &fstest.MapFile{Data: data},
	}
	assets, err := ptx.Open(files, "assets")
	if err != nil {
		t.Fatalf("Open changed fixture: %v", err)
	}
	image, err := assets.Image("increment")
	if err != nil {
		t.Fatalf("changed fixture Image: %v", err)
	}
	return image
}
