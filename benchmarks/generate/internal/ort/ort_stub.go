//go:build !cgo || (!linux && !darwin)

package ort

import (
	"fmt"

	"github.com/gomlx/compute/dtypes"
)

type ElemType int

const (
	ElemFloat32  ElemType = 1
	ElemFloat16  ElemType = 10
	ElemBFloat16 ElemType = 16
	ElemInt32    ElemType = 6
	ElemInt64    ElemType = 7
)

func ElemTypeFromDType(dt dtypes.DType) (ElemType, error) {
	return 0, fmt.Errorf("ort: requires CGO_ENABLED=1 on linux or darwin")
}

func Init(libPath string) (string, error) {
	return "", fmt.Errorf("ort: requires CGO_ENABLED=1 on linux or darwin")
}

type Session struct{}
type MemoryInfo struct{}
type Allocator struct{}
type Value struct{}
type IoBinding struct{}

func NewSession(modelPath, ep string, cudaOpts map[string]string) (*Session, error) {
	return nil, fmt.Errorf("ort: requires CGO_ENABLED=1 on linux or darwin")
}
func (*Session) Close()                                                        {}
func NewCPUMemoryInfo() (*MemoryInfo, error)                                   { return nil, fmt.Errorf("ort: unavailable") }
func NewCUDAMemoryInfo(deviceID int) (*MemoryInfo, error)                      { return nil, fmt.Errorf("ort: unavailable") }
func (*MemoryInfo) Close()                                                     {}
func (*Session) NewAllocator(mem *MemoryInfo) (*Allocator, error)              { return nil, fmt.Errorf("ort: unavailable") }
func (*Allocator) Close()                                                      {}
func NewTensor(alloc *Allocator, shape []int64, dt ElemType) (*Value, error)   { return nil, fmt.Errorf("ort: unavailable") }
func NewCPUTensorInt64(mem *MemoryInfo, shape, data []int64) (*Value, error)   { return nil, fmt.Errorf("ort: unavailable") }
func NewCPUTensorInt32(mem *MemoryInfo, shape []int64, data []int32) (*Value, error) { return nil, fmt.Errorf("ort: unavailable") }
func (*Value) Close()                                                          {}
func (*Value) ArgMaxLastToken() (int, error)                                   { return 0, fmt.Errorf("ort: unavailable") }
func (*Session) NewIoBinding() (*IoBinding, error)                             { return nil, fmt.Errorf("ort: unavailable") }
func (*IoBinding) Close()                                                      {}
func (*IoBinding) BindInput(name string, val *Value) error                     { return fmt.Errorf("ort: unavailable") }
func (*IoBinding) BindOutput(name string, val *Value) error                    { return fmt.Errorf("ort: unavailable") }
func (*IoBinding) BindOutputToDevice(name string, mem *MemoryInfo) error       { return fmt.Errorf("ort: unavailable") }
func (*IoBinding) ClearBoundInputs()                                           {}
func (*IoBinding) ClearBoundOutputs()                                          {}
func (*IoBinding) Run() error                                                  { return fmt.Errorf("ort: unavailable") }
func (*IoBinding) GetBoundOutputValues() ([]*Value, error)                     { return nil, fmt.Errorf("ort: unavailable") }
