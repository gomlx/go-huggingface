package safetensors

import (
	"io"
	"iter"
	"os"
	"sync"

	"github.com/edsrzf/mmap-go"
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/pkg/errors"
)

// TensorReader provides access to tensor data via mmap or standard file I/O.
type TensorReader struct {
	mmapBuf    mmap.MMap
	file       *os.File
	fileSize   int64
	dataOffset int64
	Header     *Header
}

// NewTensorReader creates a new TensorReader for a specific .safetensors file.
// It uses mmap if m.UseMMap() is true, or standard file I/O (ReadAt) otherwise.
func (m *Model) NewTensorReader(fileName string) (*TensorReader, error) {
	localPath, err := m.Repo.DownloadFile(fileName)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to download %s", fileName)
	}

	// Open file once, stat it, and validate the header against the file size.
	f, err := os.Open(localPath)
	if err != nil {
		return nil, errors.Wrapf(err, "failed to open %s", localPath)
	}

	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, errors.Wrapf(err, "failed to stat %s", localPath)
	}
	fileSize := fi.Size()

	header, dataOffset, err := parseHeaderFromReaderWithSize(f, fileSize)
	if err != nil {
		f.Close()
		return nil, errors.Wrapf(err, "failed to parse header for %s", localPath)
	}

	var mmapBuf mmap.MMap
	if m.UseMMap() && fileSize > 0 {
		mmapBuf, err = mmap.Map(f, mmap.RDONLY, 0)
		if err != nil {
			f.Close()
			return nil, errors.Wrapf(err, "failed to mmap %s", localPath)
		}
	}

	// Create TensorReader
	return &TensorReader{
		mmapBuf:    mmapBuf,
		file:       f,
		fileSize:   fileSize,
		dataOffset: dataOffset,
		Header:     header,
	}, nil
}

// Close closes the underlying file and unmaps the memory-mapped buffer (if any).
func (sr *TensorReader) Close() error {
	var err1, err2 error
	if sr.mmapBuf != nil {
		err1 = sr.mmapBuf.Unmap()
		sr.mmapBuf = nil
	}
	if sr.file != nil {
		err2 = sr.file.Close()
		sr.file = nil
	}
	if err1 != nil {
		return err1
	}
	return err2
}

// ReadTensorRawBytes returns the metadata and raw data bytes for tensorName directly from the
// underlying mmap or file without requiring a GoMLX DType mapping (useful for quantized scale
// dtypes such as F8_E4M3 that are decoded on the host during loading).
func (sr *TensorReader) ReadTensorRawBytes(tensorName string) (*TensorMetadata, []byte, error) {
	meta, ok := sr.Header.Tensors[tensorName]
	if !ok {
		return nil, nil, errors.Errorf("tensor %q not found in safetensors header", tensorName)
	}
	dataSize := sr.fileSize
	if sr.mmapBuf != nil {
		dataSize = int64(len(sr.mmapBuf))
	}
	start, end := meta.DataOffsets[0], meta.DataOffsets[1]
	dataSectionSize := dataSize - sr.dataOffset
	if start < 0 || end < start || end > dataSectionSize {
		return nil, nil, errors.Errorf("tensor %q data offsets [%d:%d] out of range for %d-byte data section", tensorName, start, end, dataSectionSize)
	}
	nBytes := end - start
	if nBytes > maxAllocBytes() {
		return nil, nil, errors.Errorf("tensor %q byte size %d exceeds limit %d", tensorName, nBytes, maxAllocBytes())
	}
	tensorOffset := sr.dataOffset + start
	if sr.mmapBuf != nil {
		return meta, sr.mmapBuf[tensorOffset : tensorOffset+nBytes], nil
	}
	buf := make([]byte, nBytes)
	if nBytes > 0 {
		n, err := sr.file.ReadAt(buf, tensorOffset)
		if err != nil && err != io.EOF {
			return nil, nil, errors.Wrapf(err, "failed to read raw bytes for tensor %q", tensorName)
		}
		if int64(n) != nBytes {
			return nil, nil, errors.Errorf("short read for tensor %q: got %d bytes, expected %d", tensorName, n, nBytes)
		}
	}
	return meta, buf, nil
}

// resolveTensorRange validates a tensor's shape, byte size, and data_offsets against
// the file's data section [dataOffset, dataSize] without integer overflow.
func resolveTensorRange(meta *TensorMetadata, dataOffset, dataSize int64) (shape shapes.Shape, tensorOffset, tensorEnd int64, err error) {
	if dataOffset < 0 || dataSize < 0 || dataOffset > dataSize {
		return shapes.Shape{}, 0, 0, errors.Errorf("tensor %q data offset %d out of range for %d-byte file", meta.Name, dataOffset, dataSize)
	}

	shape, err = meta.GoMLXShape()
	if err != nil {
		return shapes.Shape{}, 0, 0, err
	}

	expectedBytes := shape.ByteSize()
	if expectedBytes < 0 || expectedBytes > maxAllocBytes() {
		return shapes.Shape{}, 0, 0, errors.Errorf("tensor %q shape %s byte size %d exceeds limit %d", meta.Name, shape, expectedBytes, maxAllocBytes())
	}

	start, end := meta.DataOffsets[0], meta.DataOffsets[1]
	dataSectionSize := dataSize - dataOffset
	// data_offsets come from the (untrusted) file header, so validate they fall
	// within the file/mapped data section before slicing or reading: otherwise a crafted
	// header could read out of the header, overflow int64, or panic with slice-out-of-range.
	if start < 0 || end < start || end > dataSectionSize {
		return shapes.Shape{}, 0, 0, errors.Errorf("tensor %q data offsets [%d:%d] out of range for %d-byte data section", meta.Name, start, end, dataSectionSize)
	}
	if end-start != expectedBytes {
		return shapes.Shape{}, 0, 0, errors.Errorf("tensor %q shape %s expected %d bytes, but got %d bytes in file", meta.Name, shape, expectedBytes, end-start)
	}

	return shape, dataOffset + start, dataOffset + end, nil
}

// readTensorFromFileAt reads a tensor of the given shape from r at tensorOffset.
// For host (nil) or shared-buffer backends, it reads directly into the tensor's memory without an intermediate buffer.
// For non-shared-buffer backends (e.g., discrete accelerators), it reads into scratchBuf (growing it if needed)
// and transfers it to the backend via tensors.FromRaw.
func readTensorFromFileAt(backend compute.Backend, r io.ReaderAt, tensorName string, shape shapes.Shape, tensorOffset int64, scratchBuf *[]byte) (*tensors.Tensor, error) {
	expectedBytes64 := shape.ByteSize()
	if expectedBytes64 < 0 || expectedBytes64 > maxAllocBytes() {
		return nil, errors.Errorf("tensor %q (%s) byte size %d exceeds limit %d", tensorName, shape, expectedBytes64, maxAllocBytes())
	}
	expectedBytes := int(expectedBytes64)
	if backend == nil || backend.HasSharedBuffers() {
		t, err := tensors.FromShapeForBackend(backend, 0, shape)
		if err != nil {
			return nil, errors.WithMessagef(err, "failed to allocate tensor %q (%s)", tensorName, shape)
		}
		if expectedBytes == 0 {
			return t, nil
		}
		var readErr error
		t.MutableBytes(func(buf []byte) {
			n, err := r.ReadAt(buf, tensorOffset)
			if err != nil && err != io.EOF {
				readErr = errors.Wrapf(err, "failed to read tensor %q (%s) from file", tensorName, shape)
			} else if n != len(buf) {
				readErr = errors.Errorf("short read for tensor %q (%s): got %d bytes, expected %d", tensorName, shape, n, len(buf))
			}
		})
		if readErr != nil {
			t.FinalizeAll()
			return nil, readErr
		}
		return t, nil
	}

	// Non-shared-buffer backend (e.g. discrete GPU): read into a temporary buffer and upload via FromRaw.
	var buf []byte
	if scratchBuf != nil {
		if cap(*scratchBuf) < expectedBytes {
			*scratchBuf = make([]byte, expectedBytes)
		} else {
			*scratchBuf = (*scratchBuf)[:expectedBytes]
		}
		buf = *scratchBuf
	} else {
		buf = make([]byte, expectedBytes)
	}
	if expectedBytes > 0 {
		n, err := r.ReadAt(buf, tensorOffset)
		if err != nil && err != io.EOF {
			return nil, errors.Wrapf(err, "failed to read tensor %q (%s) from file", tensorName, shape)
		} else if n != expectedBytes {
			return nil, errors.Errorf("short read for tensor %q (%s): got %d bytes, expected %d", tensorName, shape, n, expectedBytes)
		}
	}
	t, err := tensors.FromRaw(backend, 0, shape, buf)
	if err != nil {
		return nil, errors.WithMessagef(err, "failed to create tensor %q (%s) from bytes", tensorName, shape)
	}
	return t, nil
}

// ReadTensor reads a tensor by name from the file.
func (mr *TensorReader) ReadTensor(backend compute.Backend, tensorName string) (*tensors.Tensor, error) {
	meta, ok := mr.Header.Tensors[tensorName]
	if !ok {
		return nil, errors.Errorf("tensor %s not found", tensorName)
	}

	if mr.mmapBuf == nil && mr.file == nil {
		return nil, errors.New("file is not open or mmaped")
	}

	dataSize := mr.fileSize
	if mr.mmapBuf != nil {
		dataSize = int64(len(mr.mmapBuf))
	}

	shape, tensorOffset, tensorEnd, err := resolveTensorRange(meta, mr.dataOffset, dataSize)
	if err != nil {
		return nil, err
	}

	if mr.mmapBuf != nil {
		readBuffer := mr.mmapBuf[tensorOffset:tensorEnd]
		t, err := tensors.FromRaw(backend, 0, shape, readBuffer)
		if err != nil {
			return nil, errors.WithMessagef(err, "failed to create tensor %q (%s) from bytes", tensorName, shape)
		}
		return t, nil
	}

	return readTensorFromFileAt(backend, mr.file, tensorName, shape, tensorOffset, nil)
}

// IterTensors reads multiple tensors from the file, yielding them one by one.
// It uses a 2-stage pipeline (parse, upload to device) so that while a tensor
// is being parsed, the previous one is being moved to device in parallel.
func (mr *TensorReader) IterTensors(backend compute.Backend, tensorNames []string) iter.Seq2[TensorAndName, error] {
	return func(yield func(TensorAndName, error) bool) {
		done := make(chan struct{})
		var wg sync.WaitGroup

		defer wg.Wait()
		defer close(done)

		type tensorData struct {
			name       string
			tensor     *tensors.Tensor
			err        error
			shape      shapes.Shape
			readBuffer []byte
			offset     int64
		}

		chParse := make(chan tensorData, 10)
		wg.Go(func() {
			defer close(chParse)
			dataSize := mr.fileSize
			if mr.mmapBuf != nil {
				dataSize = int64(len(mr.mmapBuf))
			}

			for _, name := range tensorNames {
				select {
				case <-done:
					return
				default:
				}

				meta, ok := mr.Header.Tensors[name]
				if !ok {
					select {
					case chParse <- tensorData{err: errors.Errorf("tensor %s not found", name)}:
					case <-done:
					}
					return
				}

				shape, tensorOffset, tensorEnd, err := resolveTensorRange(meta, mr.dataOffset, dataSize)
				if err != nil {
					select {
					case chParse <- tensorData{err: err}:
					case <-done:
					}
					return
				}

				var readBuffer []byte
				if mr.mmapBuf != nil {
					readBuffer = mr.mmapBuf[tensorOffset:tensorEnd]
				}

				select {
				case <-done:
					return
				case chParse <- tensorData{
					name:       name,
					shape:      shape,
					readBuffer: readBuffer,
					offset:     tensorOffset,
				}:
				}
			}
		})

		chOut := make(chan tensorData, 10)
		wg.Go(func() {
			defer close(chOut)
			var scratchBuf []byte
			for {
				select {
				case <-done:
					return
				case data, ok := <-chParse:
					if !ok {
						return
					}
					if data.err != nil {
						select {
						case <-done:
						case chOut <- data:
						}
						return
					}

					switch {
					case mr.mmapBuf != nil:
						data.tensor, data.err = tensors.FromRaw(backend, 0, data.shape, data.readBuffer)
						if data.err != nil {
							data.err = errors.WithMessagef(data.err, "failed to create tensor %q (%s) from bytes", data.name, data.shape)
						}
					case mr.file != nil:
						data.tensor, data.err = readTensorFromFileAt(backend, mr.file, data.name, data.shape, data.offset, &scratchBuf)
					default:
						data.err = errors.New("file is not open or mmaped")
					}

					select {
					case <-done:
						return
					case chOut <- data:
						if data.err != nil {
							return
						}
					}
				}
			}
		})

		defer wg.Wait()
		for data := range chOut {
			if data.err != nil {
				yield(TensorAndName{}, data.err)
				return
			}
			if !yield(TensorAndName{Name: data.name, Tensor: data.tensor}, nil) {
				return
			}
		}
	}
}
