// Package ptx verifies and snapshots precompiled PTX artifacts.
package ptx

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path"
	"strconv"
	"strings"
)

// FormatVersion is the supported build record version.
const FormatVersion = 1

// Build describes the toolchain and modules in an artifact set.
type Build struct {
	Version int      `json:"version"`
	NVCC    string   `json:"nvcc"`
	Arch    string   `json:"arch"`
	Flags   []string `json:"flags"`
	Modules []Module `json:"modules"`
}

// Module describes one source and PTX pair.
type Module struct {
	Name         string   `json:"name"`
	Source       string   `json:"source"`
	SourceSHA256 string   `json:"sourceSha256"`
	PTX          string   `json:"ptx"`
	PTXSHA256    string   `json:"ptxSha256"`
	Symbols      []string `json:"symbols"`
}

// Assets is an immutable verified snapshot.
type Assets struct {
	build  Build
	images map[string]Image
}

// Image is an immutable loadable PTX snapshot with its provenance.
type Image struct {
	build  Build
	module Module
	data   []byte
}

// Open reads and verifies an artifact directory into an immutable snapshot.
func Open(fsys fs.FS, dir string) (*Assets, error) {
	if fsys == nil {
		return nil, errors.New("ptx: nil filesystem")
	}
	if dir == "" || !fs.ValidPath(dir) {
		return nil, fmt.Errorf("ptx: invalid directory %q", dir)
	}
	data, err := fs.ReadFile(fsys, path.Join(dir, "build.json"))
	if err != nil {
		return nil, fmt.Errorf("ptx: read %s: %w", path.Join(dir, "build.json"), err)
	}
	var build Build
	if err := decodeBuild(data, &build); err != nil {
		return nil, fmt.Errorf("ptx: parse %s: %w", path.Join(dir, "build.json"), err)
	}
	if err := validateBuild(build); err != nil {
		return nil, fmt.Errorf("ptx: validate %s: %w", path.Join(dir, "build.json"), err)
	}
	entries, err := fs.ReadDir(fsys, dir)
	if err != nil {
		return nil, fmt.Errorf("ptx: read directory %s: %w", dir, err)
	}
	images := make(map[string]Image, len(build.Modules))
	listed := make(map[string]bool, len(build.Modules))
	for _, module := range build.Modules {
		ptxPath := path.Join(dir, module.PTX)
		image, err := fs.ReadFile(fsys, ptxPath)
		if err != nil {
			return nil, fmt.Errorf("ptx: read %s: %w", ptxPath, err)
		}
		if got := digest(image); got != module.PTXSHA256 {
			return nil, fmt.Errorf("ptx: %s sha256 %s, want %s", ptxPath, got, module.PTXSHA256)
		}
		if err := verifySymbols(module, image); err != nil {
			return nil, fmt.Errorf("ptx: %s: %w", ptxPath, err)
		}
		images[module.Name] = newImage(build, module, image)
		listed[module.PTX] = true
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".ptx") && !listed[entry.Name()] {
			return nil, fmt.Errorf("ptx: orphan PTX %q", entry.Name())
		}
	}
	return &Assets{build: cloneBuild(build), images: images}, nil
}

// Build returns a deep copy of the verified build record.
func (a *Assets) Build() Build {
	if a == nil {
		return Build{}
	}
	return cloneBuild(a.build)
}

// Image returns a deep copy of the named verified image.
func (a *Assets) Image(name string) (Image, error) {
	if a == nil {
		return Image{}, errors.New("ptx: nil assets")
	}
	image, ok := a.images[name]
	if !ok {
		return Image{}, fmt.Errorf("ptx: unknown module %q", name)
	}
	return newImage(image.build, image.module, image.data), nil
}

// VerifySources verifies every recorded source and rejects unlisted CUDA files.
func (a *Assets) VerifySources(src fs.FS) error {
	if a == nil {
		return errors.New("ptx: nil assets")
	}
	if src == nil {
		return errors.New("ptx: nil source filesystem")
	}
	entries, err := fs.ReadDir(src, ".")
	if err != nil {
		return fmt.Errorf("ptx: read source directory: %w", err)
	}
	listed := make(map[string]bool, len(a.build.Modules))
	for _, module := range a.build.Modules {
		data, err := fs.ReadFile(src, module.Source)
		if err != nil {
			return fmt.Errorf("ptx: read source %s: %w", module.Source, err)
		}
		if got := digest(data); got != module.SourceSHA256 {
			return fmt.Errorf("ptx: source %s sha256 %s, want %s",
				module.Source, got, module.SourceSHA256)
		}
		listed[module.Source] = true
	}
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".cu") && !listed[entry.Name()] {
			return fmt.Errorf("ptx: unlisted source %q", entry.Name())
		}
	}
	return nil
}

// Build returns a deep copy of the image build record.
func (i Image) Build() Build { return cloneBuild(i.build) }

// Module returns a deep copy of the image module record.
func (i Image) Module() Module { return cloneModule(i.module) }

// Bytes returns a copy of the verified PTX bytes.
func (i Image) Bytes() []byte { return bytes.Clone(i.data) }

// ComputeCapability parses a compute_XX architecture.
func (b Build) ComputeCapability() (major, minor int, err error) {
	const prefix = "compute_"
	if !strings.HasPrefix(b.Arch, prefix) {
		return 0, 0, fmt.Errorf("ptx: invalid architecture %q", b.Arch)
	}
	digits := strings.TrimPrefix(b.Arch, prefix)
	if len(digits) < 2 || !allDigits(digits) || digits[0] == '0' {
		return 0, 0, fmt.Errorf("ptx: invalid architecture %q", b.Arch)
	}
	major, err = strconv.Atoi(digits[:len(digits)-1])
	if err != nil {
		return 0, 0, fmt.Errorf("ptx: invalid architecture %q: %w", b.Arch, err)
	}
	minor = int(digits[len(digits)-1] - '0')
	return major, minor, nil
}

func validateBuild(build Build) error {
	if build.Version != FormatVersion {
		return fmt.Errorf("unsupported version %d", build.Version)
	}
	if strings.TrimSpace(build.NVCC) == "" {
		return errors.New("empty nvcc")
	}
	if _, _, err := build.ComputeCapability(); err != nil {
		return err
	}
	if len(build.Modules) == 0 {
		return errors.New("empty module list")
	}
	if len(build.Flags) == 0 {
		return errors.New("empty flag list")
	}
	if err := uniqueStrings("flag", build.Flags, false); err != nil {
		return err
	}
	names := make(map[string]bool, len(build.Modules))
	sources := make(map[string]bool, len(build.Modules))
	files := make(map[string]bool, len(build.Modules))
	for _, module := range build.Modules {
		if err := validateModule(module); err != nil {
			return fmt.Errorf("module %q: %w", module.Name, err)
		}
		if names[module.Name] {
			return fmt.Errorf("duplicate module name %q", module.Name)
		}
		if sources[module.Source] {
			return fmt.Errorf("duplicate source %q", module.Source)
		}
		if files[module.PTX] {
			return fmt.Errorf("duplicate PTX %q", module.PTX)
		}
		names[module.Name], sources[module.Source], files[module.PTX] = true, true, true
	}
	return nil
}

func validateModule(module Module) error {
	if !identifier(module.Name, false) {
		return errors.New("invalid name")
	}
	if module.Source != module.Name+".cu" {
		return fmt.Errorf("source %q, want %q", module.Source, module.Name+".cu")
	}
	if module.PTX != module.Name+".ptx" {
		return fmt.Errorf("PTX %q, want %q", module.PTX, module.Name+".ptx")
	}
	if !validDigest(module.SourceSHA256) {
		return fmt.Errorf("invalid source sha256 %q", module.SourceSHA256)
	}
	if !validDigest(module.PTXSHA256) {
		return fmt.Errorf("invalid PTX sha256 %q", module.PTXSHA256)
	}
	return uniqueStrings("symbol", module.Symbols, true)
}

func uniqueStrings(kind string, values []string, symbol bool) error {
	seen := make(map[string]bool, len(values))
	for _, value := range values {
		if strings.TrimSpace(value) == "" || symbol && !identifier(value, true) {
			return fmt.Errorf("invalid %s %q", kind, value)
		}
		if seen[value] {
			return fmt.Errorf("duplicate %s %q", kind, value)
		}
		seen[value] = true
	}
	if symbol && len(values) == 0 {
		return errors.New("empty symbol list")
	}
	return nil
}

func verifySymbols(module Module, data []byte) error {
	found := ptxSymbols(data)
	set := make(map[string]bool, len(found))
	for _, symbol := range found {
		set[symbol] = true
	}
	if len(set) != len(module.Symbols) {
		return fmt.Errorf("symbols %v differ from recorded %v", found, module.Symbols)
	}
	for _, symbol := range module.Symbols {
		if !set[symbol] {
			return fmt.Errorf("symbols %v differ from recorded %v", found, module.Symbols)
		}
	}
	return nil
}

func ptxSymbols(data []byte) []string {
	var symbols []string
	for _, line := range strings.Split(stripComments(string(data)), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 3 || fields[0] != ".visible" || fields[1] != ".entry" {
			continue
		}
		name := strings.TrimSuffix(fields[2], "(")
		if identifier(name, true) {
			symbols = append(symbols, name)
		}
	}
	return symbols
}

func stripComments(text string) string {
	var b strings.Builder
	for i := 0; i < len(text); {
		switch {
		case strings.HasPrefix(text[i:], "/*"):
			end := strings.Index(text[i+2:], "*/")
			if end < 0 {
				return b.String()
			}
			b.WriteByte('\n')
			i += end + 4
		case strings.HasPrefix(text[i:], "//"):
			nl := strings.IndexByte(text[i:], '\n')
			if nl < 0 {
				return b.String()
			}
			i += nl
		default:
			b.WriteByte(text[i])
			i++
		}
	}
	return b.String()
}

func identifier(value string, dollar bool) bool {
	if value == "" {
		return false
	}
	for index, char := range []byte(value) {
		first := char == '_' || char >= 'A' && char <= 'Z' || char >= 'a' && char <= 'z'
		rest := first || char >= '0' && char <= '9' || dollar && char == '$'
		start := first || dollar && char == '$'
		if index == 0 && !start || index > 0 && !rest {
			return false
		}
	}
	return true
}

func validDigest(value string) bool {
	if len(value) != sha256.Size*2 {
		return false
	}
	for _, char := range []byte(value) {
		digit := char >= '0' && char <= '9'
		if !digit && (char < 'a' || char > 'f') {
			return false
		}
	}
	return true
}

func allDigits(value string) bool {
	for _, char := range []byte(value) {
		if char < '0' || char > '9' {
			return false
		}
	}
	return true
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func cloneBuild(build Build) Build {
	out := build
	out.Flags = append([]string(nil), build.Flags...)
	out.Modules = make([]Module, len(build.Modules))
	for index, module := range build.Modules {
		out.Modules[index] = cloneModule(module)
	}
	return out
}

func cloneModule(module Module) Module {
	out := module
	out.Symbols = append([]string(nil), module.Symbols...)
	return out
}

func newImage(build Build, module Module, data []byte) Image {
	return Image{build: cloneBuild(build), module: cloneModule(module), data: bytes.Clone(data)}
}

func decodeBuild(data []byte, build *Build) error {
	if err := rejectDuplicateKeys(data); err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(build); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("trailing JSON value")
		}
		return err
	}
	return nil
}

func rejectDuplicateKeys(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := scanJSONValue(dec); err != nil {
		return err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("trailing JSON value")
		}
		return err
	}
	return nil
}

func scanJSONValue(dec *json.Decoder) error {
	token, err := dec.Token()
	if err != nil {
		return err
	}
	delim, ok := token.(json.Delim)
	if !ok {
		return nil
	}
	if delim == '[' {
		for dec.More() {
			if err := scanJSONValue(dec); err != nil {
				return err
			}
		}
		_, err = dec.Token()
		return err
	}
	if delim != '{' {
		return errors.New("unexpected JSON delimiter")
	}
	keys := make(map[string]bool)
	for dec.More() {
		token, err = dec.Token()
		if err != nil {
			return err
		}
		key, ok := token.(string)
		if !ok {
			return errors.New("invalid JSON object key")
		}
		folded := strings.ToLower(key)
		if keys[folded] {
			return fmt.Errorf("duplicate JSON key %q", key)
		}
		keys[folded] = true
		if err := scanJSONValue(dec); err != nil {
			return err
		}
	}
	_, err = dec.Token()
	return err
}
