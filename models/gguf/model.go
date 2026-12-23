package gguf

import (
	"path"
	"path/filepath"
	"strings"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/pkg/errors"
)

// DefaultGGUFQuantPreference lists quantization tags in community-preferred default selection order
// when a HuggingFace repository contains multiple .gguf variants and no explicit file was requested.
var DefaultGGUFQuantPreference = []string{
	"Q4_K_M",
	"Q4_K_S",
	"Q4_K",
	"Q5_K_M",
	"Q5_K_S",
	"Q8_0",
	"Q6_K",
	"Q5_1",
	"Q5_0",
	"Q4_1",
	"Q4_0",
	"IQ4_NL",
	"Q3_K_M",
	"Q3_K_L",
	"Q3_K_S",
	"Q2_K",
	"F16",
	"BF16",
	"F32",
}

// SelectGGUFFile selects the preferred primary .gguf file from a list of repository filenames.
//
// It prefers non-mmproj model files matching [DefaultGGUFQuantPreference] (starting with Q4_K_M),
// falling back to files[0] if none match. Returns "" if files is empty.
func SelectGGUFFile(files []string) string {
	if len(files) == 0 {
		return ""
	}
	if len(files) == 1 {
		return files[0]
	}

	// Exclude auxiliary vision projector ("mmproj*") and speculative drafter ("dflash*") files
	// unless no other .gguf files exist.
	candidates := make([]string, 0, len(files))
	for _, f := range files {
		base := strings.ToLower(filepath.Base(f))
		if !strings.HasPrefix(base, "mmproj") && !strings.HasPrefix(base, "dflash") {
			candidates = append(candidates, f)
		}
	}
	if len(candidates) == 0 {
		candidates = files
	}

	for _, tag := range DefaultGGUFQuantPreference {
		for _, f := range candidates {
			if matchesGGUFQuantTag(f, tag) {
				return f
			}
		}
	}
	return candidates[0]
}

// SelectGGUFFileForVariant selects a .gguf file from files matching variant.
//
// If variant is empty, it falls back to [SelectGGUFFile].
// Otherwise, it matches in order:
//  1. Exact relative path (case-sensitive, then case-insensitive; also trying variant+".gguf").
//  2. Basename match (case-insensitive, with or without ".gguf" suffix).
//  3. Delimited quantization tag match (e.g., "Q4_K_M", "UD-Q4_K_XL", "BF16") or parent directory match.
//
// Auxiliary multimodal projector files ("mmproj*") are excluded unless variant itself mentions "mmproj".
// Returns an error listing available files when zero or multiple ambiguous files match.
func SelectGGUFFileForVariant(files []string, variant string) (string, error) {
	if len(files) == 0 {
		return "", errors.Errorf("gguf: no .gguf files available")
	}
	variant = strings.TrimSpace(variant)
	if variant == "" {
		return SelectGGUFFile(files), nil
	}

	wantMMProj := strings.Contains(strings.ToLower(variant), "mmproj")
	wantDFlash := strings.Contains(strings.ToLower(variant), "dflash")
	candidates := make([]string, 0, len(files))
	for _, f := range files {
		base := strings.ToLower(path.Base(filepath.ToSlash(f)))
		if !wantMMProj && strings.HasPrefix(base, "mmproj") {
			continue
		}
		if !wantDFlash && strings.HasPrefix(base, "dflash") {
			continue
		}
		candidates = append(candidates, f)
	}
	if len(candidates) == 0 {
		return "", errors.Errorf("gguf: no .gguf file matches variant %q; available files: %s",
			variant, strings.Join(files, ", "))
	}

	withGGUF := variant
	if !strings.HasSuffix(strings.ToLower(withGGUF), ".gguf") {
		withGGUF += ".gguf"
	}

	// Pass 1a: exact relative path (case-sensitive).
	for _, f := range candidates {
		norm := filepath.ToSlash(f)
		if norm == variant || norm == withGGUF {
			return f, nil
		}
	}

	// Pass 1b: exact relative path (case-insensitive).
	var matches []string
	for _, f := range candidates {
		norm := filepath.ToSlash(f)
		if strings.EqualFold(norm, variant) || strings.EqualFold(norm, withGGUF) {
			matches = append(matches, f)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return "", errors.Errorf("gguf: variant %q is ambiguous, matches %d files: %s",
			variant, len(matches), strings.Join(matches, ", "))
	}

	// Pass 2: basename match (case-insensitive, with or without .gguf).
	for _, f := range candidates {
		base := path.Base(filepath.ToSlash(f))
		if strings.EqualFold(base, variant) || strings.EqualFold(base, withGGUF) {
			matches = append(matches, f)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return "", errors.Errorf("gguf: variant %q is ambiguous, matches %d files: %s",
			variant, len(matches), strings.Join(matches, ", "))
	}

	// Pass 3: delimited quantization tag or parent directory match.
	tag := variant
	if strings.HasSuffix(strings.ToLower(tag), ".gguf") {
		tag = tag[:len(tag)-len(".gguf")]
	}
	for _, f := range candidates {
		norm := filepath.ToSlash(f)
		dir := path.Base(path.Dir(norm))
		if matchesGGUFQuantTag(norm, tag) || (dir != "." && dir != "/" && strings.EqualFold(dir, tag)) {
			matches = append(matches, f)
		}
	}
	if len(matches) == 1 {
		return matches[0], nil
	}
	if len(matches) > 1 {
		return "", errors.Errorf("gguf: variant %q is ambiguous, matches %d files: %s",
			variant, len(matches), strings.Join(matches, ", "))
	}

	return "", errors.Errorf("gguf: no .gguf file matches variant %q; available files: %s",
		variant, strings.Join(candidates, ", "))
}

// matchesGGUFQuantTag checks whether a .gguf filename carries tag as a delimited token
// (e.g. "model-Q4_K_M.gguf", "model.Q4_K_M.gguf", "model_f16.gguf", or "Q4_K_M.gguf").
func matchesGGUFQuantTag(filename, tag string) bool {
	base := filepath.Base(filename)
	if strings.HasSuffix(strings.ToLower(base), ".gguf") {
		base = base[:len(base)-len(".gguf")]
	}
	upper := strings.ToUpper(base)
	tag = strings.ToUpper(tag)

	isDelim := func(b byte) bool {
		return b == '-' || b == '.' || b == '_'
	}

	searchFrom := 0
	for searchFrom <= len(upper)-len(tag) {
		idx := strings.Index(upper[searchFrom:], tag)
		if idx < 0 {
			return false
		}
		pos := searchFrom + idx
		end := pos + len(tag)
		leftOK := pos == 0 || isDelim(upper[pos-1])
		rightOK := end == len(upper) || isDelim(upper[end])
		if leftOK && rightOK {
			return true
		}
		searchFrom = pos + 1
	}
	return false
}

// Model represents a GGUF model, optionally backed by a HuggingFace repo.
// For multimodal models (e.g., LLaVA), extras holds additional GGUF files
// (such as the vision encoder/projector). File is the primary file used for
// config metadata; tensors are looked up across all files.
type Model struct {
	Repo          *hub.Repo
	File          *File
	preferredFile string
	extras        []extraEntry
	reader        *Reader
	mu            sync.Mutex
}

// extraEntry pairs an extra GGUF file with its lazily-initialized reader.
type extraEntry struct {
	file   *File
	reader *Reader
}

// TensorAndName holds a tensor name and its GoMLX tensor data.
type TensorAndName struct {
	Name   string
	Tensor *tensors.Tensor
}

// New creates a Model from a HuggingFace repo, downloading and parsing the GGUF file.
func New(repo *hub.Repo) (*Model, error) {
	m := NewEmpty(repo)
	if err := m.Load(); err != nil {
		return nil, err
	}
	return m, nil
}

// NewFromFile creates a Model directly from a local GGUF file path.
func NewFromFile(path string) (*Model, error) {
	f, err := Open(path)
	if err != nil {
		return nil, err
	}
	return &Model{File: f}, nil
}

// NewEmpty creates an empty Model for manual control. Call Load() to download and parse.
func NewEmpty(repo *hub.Repo) *Model {
	return &Model{Repo: repo}
}

// WithFile configures a specific .gguf filename in the repository to load when Load() is called.
func (m *Model) WithFile(filename string) *Model {
	m.preferredFile = filename
	return m
}

// Load downloads the preferred .gguf file from the repo (see [Model.WithFile],
// [hub.Repo.Variant], [SelectGGUFFileForVariant], and [SelectGGUFFile]) and parses it.
func (m *Model) Load() error {
	if m.preferredFile != "" {
		return m.loadFiles([]string{m.preferredFile})
	}
	files, err := m.ggufFileNames()
	if err != nil {
		return err
	}
	if len(files) == 0 {
		return errors.Errorf("gguf: no .gguf file found in repository")
	}
	selected, err := SelectGGUFFileForVariant(files, m.Repo.Variant())
	if err != nil {
		return err
	}
	return m.loadFiles([]string{selected})
}

// LoadAll downloads all .gguf files from the repo.
// The first file becomes File (primary, used for config metadata);
// additional files are stored as extras and searched for tensors.
// This is needed for multimodal models like LLaVA that split the text
// model and vision encoder into separate GGUF files.
func (m *Model) LoadAll() error {
	files, err := m.ggufFileNames()
	if err != nil {
		return err
	}
	if len(files) == 0 {
		return errors.Errorf("gguf: no .gguf files found in repository")
	}
	return m.loadFiles(files)
}

// LoadFiles downloads specific .gguf files from the repo by name.
// The first file becomes File (primary); additional files become extras.
func (m *Model) LoadFiles(filenames ...string) error {
	if m.Repo == nil {
		return errors.Errorf("gguf: repo is nil")
	}
	if len(filenames) == 0 {
		return errors.Errorf("gguf: no filenames specified")
	}
	return m.loadFiles(filenames)
}

// ListGGUFFiles returns the names of all .gguf files in the repo.
func (m *Model) ListGGUFFiles() ([]string, error) {
	return m.ggufFileNames()
}

// ggufFileNames returns the names of all .gguf files in the repo.
func (m *Model) ggufFileNames() ([]string, error) {
	if m.Repo == nil {
		return nil, errors.Errorf("gguf: repo is nil")
	}
	var files []string
	for filename, err := range m.Repo.IterFileNames() {
		if err != nil {
			return nil, errors.Wrapf(err, "gguf: list repo files")
		}
		if filepath.Ext(filename) == ".gguf" {
			files = append(files, filename)
		}
	}
	return files, nil
}

func (m *Model) loadFiles(filenames []string) error {
	m.extras = nil
	localPaths, err := m.Repo.DownloadFiles(filenames...)
	if err != nil {
		return errors.Wrap(err, "gguf: download files")
	}
	for i, filename := range filenames {
		f, err := Open(localPaths[i])
		if err != nil {
			return errors.Wrapf(err, "gguf: parse %s", filename)
		}

		if i == 0 {
			m.File = f
		} else {
			m.extras = append(m.extras, extraEntry{file: f})
		}
	}
	return nil
}

// Close releases resources held by the Model, including any cached readers.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	var firstErr error
	if m.reader != nil {
		firstErr = m.reader.Close()
		m.reader = nil
	}
	for i := range m.extras {
		if r := m.extras[i].reader; r != nil {
			if err := r.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
			m.extras[i].reader = nil
		}
	}
	return firstErr
}

// getReader returns a cached Reader for the primary file, creating one if necessary.
func (m *Model) getReader() (*Reader, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.reader == nil {
		r, err := NewReader(m.File)
		if err != nil {
			return nil, err
		}
		m.reader = r
	}
	return m.reader, nil
}

// getExtraReader returns a cached Reader for the extra file at the given index, creating one if necessary.
func (m *Model) getExtraReader(i int) (*Reader, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.extras[i].reader == nil {
		r, err := NewReader(m.extras[i].file)
		if err != nil {
			return nil, err
		}
		m.extras[i].reader = r
	}
	return m.extras[i].reader, nil
}

// findTensor searches all files for the named tensor, returning its info
// and file index (0=primary, 1+=extra). Returns -1 if not found.
func (m *Model) findTensor(name string) (TensorInfo, int) {
	if m.File == nil {
		return TensorInfo{}, -1
	}
	if info, ok := m.File.GetTensorInfo(name); ok {
		return info, 0
	}
	for i := range m.extras {
		if info, ok := m.extras[i].file.GetTensorInfo(name); ok {
			return info, i + 1
		}
	}
	return TensorInfo{}, -1
}

// GetTensorInfo looks up tensor info by name across all files.
func (m *Model) GetTensorInfo(name string) (TensorInfo, bool) {
	info, idx := m.findTensor(name)
	return info, idx >= 0
}

// ListTensorNames returns all tensor names across all files.
func (m *Model) ListTensorNames() []string {
	if m.File == nil {
		return nil
	}
	names := m.File.ListTensorNames()
	for i := range m.extras {
		names = append(names, m.extras[i].file.ListTensorNames()...)
	}
	return names
}

// ExtraFiles returns the parsed File objects for any additional GGUF files
// beyond the primary (e.g., mmproj files for multimodal models).
func (m *Model) ExtraFiles() []*File {
	files := make([]*File, len(m.extras))
	for i := range m.extras {
		files[i] = m.extras[i].file
	}
	return files
}

// GetKeyValue looks up a metadata key-value pair.
func (m *Model) GetKeyValue(key string) (KeyValue, bool) {
	if m.File == nil {
		return KeyValue{}, false
	}
	return m.File.GetKeyValue(key)
}

// Architecture returns the model architecture string.
func (m *Model) Architecture() string {
	if m.File == nil {
		return ""
	}
	return m.File.Architecture()
}

// ReadTensor loads a single tensor by name, dequantizing if needed.
// Searches the primary file first, then extra files.
func (m *Model) ReadTensor(backend compute.Backend, tensorName string) (*TensorAndName, error) {
	if m.File == nil {
		return nil, errors.Errorf("gguf: model not loaded, call Load() first")
	}

	reader, err := m.readerForTensor(tensorName)
	if err != nil {
		return nil, err
	}

	t, err := reader.ReadTensor(backend, tensorName)
	if err != nil {
		return nil, err
	}
	return &TensorAndName{Name: tensorName, Tensor: t}, nil
}

// GetTensor loads a single tensor by name, dequantizing if needed.
//
// Deprecated: use ReadTensor instead.
func (m *Model) GetTensor(backend compute.Backend, tensorName string) (*TensorAndName, error) {
	return m.ReadTensor(backend, tensorName)
}

// ReadTensorRaw loads a single tensor by name as a raw dtypes.Uint8 GoMLX tensor
// with shape info.GoMLXRawShape() (e.g., [N, bytesPerRow] for 2D GGML quantized weights)
// without dequantization.
// Searches the primary file first, then extra files.
func (m *Model) ReadTensorRaw(backend compute.Backend, tensorName string) (*TensorAndName, error) {
	if m.File == nil {
		return nil, errors.Errorf("gguf: model not loaded, call Load() first")
	}

	reader, err := m.readerForTensor(tensorName)
	if err != nil {
		return nil, err
	}

	t, err := reader.ReadTensorRaw(backend, tensorName)
	if err != nil {
		return nil, err
	}
	return &TensorAndName{Name: tensorName, Tensor: t}, nil
}

// ReadTensorBytes loads raw bytes for a tensor without dequantization.
// Searches the primary file first, then extra files.
func (m *Model) ReadTensorBytes(tensorName string) ([]byte, *TensorInfo, error) {
	if m.File == nil {
		return nil, nil, errors.Errorf("gguf: model not loaded, call Load() first")
	}

	reader, err := m.readerForTensor(tensorName)
	if err != nil {
		return nil, nil, err
	}

	return reader.ReadTensorBytes(tensorName)
}

// readerForTensor returns the reader for the file containing the named tensor.
func (m *Model) readerForTensor(name string) (*Reader, error) {
	_, idx := m.findTensor(name)
	if idx < 0 {
		return nil, errors.Errorf("gguf: tensor %q not found", name)
	}
	if idx == 0 {
		return m.getReader()
	}
	return m.getExtraReader(idx - 1)
}

// IterTensors returns an iterator over all tensors across all files as GoMLX tensors.
// Tensors are read sequentially sorted by offset for optimal I/O.
//
// Tensors are loaded into the backend directly (e.g.: GPU, or a shared memory tensor on CPU, etc).
// If the backend is nil, it instead loads them in host memory.
func (m *Model) IterTensors(backend compute.Backend) func(yield func(TensorAndName, error) bool) {
	return func(yield func(TensorAndName, error) bool) {
		if m.File == nil {
			yield(TensorAndName{}, errors.Errorf("gguf: model not loaded, call Load() first"))
			return
		}

		// Iterate primary file.
		reader, err := m.getReader()
		if err != nil {
			yield(TensorAndName{}, err)
			return
		}
		for _, info := range m.File.TensorInfos {
			t, err := reader.ReadTensor(backend, info.Name)
			if err != nil {
				yield(TensorAndName{}, err)
				return
			}
			if !yield(TensorAndName{Name: info.Name, Tensor: t}, nil) {
				return
			}
		}

		// Iterate extra files.
		for i := range m.extras {
			r, err := m.getExtraReader(i)
			if err != nil {
				yield(TensorAndName{}, err)
				return
			}
			for _, info := range m.extras[i].file.TensorInfos {
				t, err := r.ReadTensor(backend, info.Name)
				if err != nil {
					yield(TensorAndName{}, err)
					return
				}
				if !yield(TensorAndName{Name: info.Name, Tensor: t}, nil) {
					return
				}
			}
		}
	}
}

// IterTensorsFromRepo creates a Model from a repo and iterates over all tensors.
//
// Tensors are loaded into the backend directly (e.g.: GPU, or a shared memory tensor on CPU, etc).
// If the backend is nil, it instead loads them in host memory.
func IterTensorsFromRepo(backend compute.Backend, repo *hub.Repo) func(yield func(TensorAndName, error) bool) {
	return func(yield func(TensorAndName, error) bool) {
		m, err := New(repo)
		if err != nil {
			yield(TensorAndName{}, err)
			return
		}
		defer m.Close()
		for tn, err := range m.IterTensors(backend) {
			if err != nil {
				yield(TensorAndName{}, err)
				return
			}
			if !yield(tn, nil) {
				return
			}
		}
	}
}
