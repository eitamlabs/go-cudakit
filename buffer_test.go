package cudakit

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"
)

func TestAllocBufferValidation(t *testing.T) {
	var s *Session
	tests := []struct {
		name string
		size int
		want string
	}{
		{name: "negative one", size: -1, want: "-1"},
		{name: "negative seven", size: -7, want: "-7"},
		{name: "zero", size: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			buf, err := s.AllocBuffer(tc.size)
			if tc.want != "" {
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("AllocBuffer(%d) error = %v, want size in error", tc.size, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("AllocBuffer(0): %v", err)
			}
			if buf.DevicePtr() != 0 || buf.Size() != 0 {
				t.Fatalf("empty buffer = ptr %d size %d", buf.DevicePtr(), buf.Size())
			}
			if err := buf.Close(); err != nil {
				t.Fatalf("first Close: %v", err)
			}
			if err := buf.Close(); err != nil {
				t.Fatalf("second Close: %v", err)
			}
		})
	}
}

func TestBufferSizeMismatch(t *testing.T) {
	buf := &Buffer{}
	tests := []struct {
		name string
		copy func() error
		want string
	}{
		{name: "H2D mismatch", copy: func() error {
			return buf.H2D(context.Background(), []byte{1})
		}, want: "length 1, want 0"},
		{name: "D2H mismatch", copy: func() error {
			return buf.D2H(context.Background(), make([]byte, 1))
		}, want: "length 1, want 0"},
		{name: "H2D empty", copy: func() error {
			return buf.H2D(context.Background(), nil)
		}},
		{name: "D2H empty", copy: func() error {
			return buf.D2H(context.Background(), nil)
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.copy()
			if tc.want == "" && err != nil {
				t.Fatalf("copy error = %v, want nil", err)
			}
			if tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("copy error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestBufferRoundTrip(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	device := requireCUDA(t)
	w, err := NewWorker(context.Background(), device)
	if err != nil {
		t.Fatalf("new worker on device %d: %v", device, err)
	}
	defer closeWorker(t, w)

	const size = 257
	err = w.Do(context.Background(), func(s *Session) error {
		buf, err := s.AllocBuffer(size)
		if err != nil {
			return err
		}
		src := make([]byte, size)
		for i := range src {
			src[i] = byte(i*31 + 7)
		}
		if err := buf.H2D(context.Background(), src); err != nil {
			return err
		}
		dst := make([]byte, size)
		if err := buf.D2H(context.Background(), dst); err != nil {
			return err
		}
		if !bytes.Equal(dst, src) {
			return fmt.Errorf("round trip mismatch")
		}
		if err := buf.Close(); err != nil {
			return err
		}
		if err := buf.Close(); err != nil {
			return err
		}
		err = buf.H2D(context.Background(), src)
		if err == nil || !strings.Contains(err.Error(), "length 257, want 0") {
			return fmt.Errorf("H2D after Close = %v, want size mismatch", err)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("buffer round trip: %v", err)
	}
}
