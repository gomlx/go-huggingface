//go:build cgo && (linux || darwin)

package ort

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdlib.h>
#include <stdint.h>
#include "onnxruntime_c_api.h"

typedef const OrtApiBase* (*OrtGetApiBaseFn)(void);

static const OrtApi* ort_get_api(void* get_api_base_ptr, uint32_t version) {
	OrtGetApiBaseFn fn = (OrtGetApiBaseFn)get_api_base_ptr;
	return fn()->GetApi(version);
}

static const char* ort_get_version(void* get_api_base_ptr) {
	OrtGetApiBaseFn fn = (OrtGetApiBaseFn)get_api_base_ptr;
	return fn()->GetVersionString();
}

static const char* ort_error_msg(const OrtApi* api, const OrtStatus* s) { return api->GetErrorMessage(s); }
static void ort_release_status(const OrtApi* api, OrtStatus* s) { api->ReleaseStatus(s); }

static OrtStatus* ort_create_env(const OrtApi* api, OrtLoggingLevel lvl, const char* id, OrtEnv** out) {
	return api->CreateEnv(lvl, id, out);
}
static void ort_release_env(const OrtApi* api, OrtEnv* env) { api->ReleaseEnv(env); }

static OrtStatus* ort_create_session_options(const OrtApi* api, OrtSessionOptions** out) {
	return api->CreateSessionOptions(out);
}
static void ort_release_session_options(const OrtApi* api, OrtSessionOptions* opts) {
	api->ReleaseSessionOptions(opts);
}
static OrtStatus* ort_set_graph_opt_level(const OrtApi* api, OrtSessionOptions* opts, GraphOptimizationLevel lvl) {
	return api->SetSessionGraphOptimizationLevel(opts, lvl);
}
static OrtStatus* ort_set_log_severity(const OrtApi* api, OrtSessionOptions* opts, int lvl) {
	return api->SetSessionLogSeverityLevel(opts, lvl);
}
static OrtStatus* ort_create_cuda_opts(const OrtApi* api, OrtCUDAProviderOptionsV2** out) {
	return api->CreateCUDAProviderOptions(out);
}
static OrtStatus* ort_update_cuda_opts(const OrtApi* api, OrtCUDAProviderOptionsV2* opts, const char* const* keys, const char* const* vals, size_t n) {
	return api->UpdateCUDAProviderOptions(opts, keys, vals, n);
}
static OrtStatus* ort_append_cuda_ep(const OrtApi* api, OrtSessionOptions* opts, const OrtCUDAProviderOptionsV2* cuda_opts) {
	return api->SessionOptionsAppendExecutionProvider_CUDA_V2(opts, cuda_opts);
}
static void ort_release_cuda_opts(const OrtApi* api, OrtCUDAProviderOptionsV2* opts) {
	api->ReleaseCUDAProviderOptions(opts);
}

static OrtStatus* ort_create_session(const OrtApi* api, const OrtEnv* env, const char* model_path, const OrtSessionOptions* opts, OrtSession** out) {
	return api->CreateSession(env, model_path, opts, out);
}
static void ort_release_session(const OrtApi* api, OrtSession* s) { api->ReleaseSession(s); }

static OrtStatus* ort_create_cpu_mem_info(const OrtApi* api, OrtMemoryInfo** out) {
	return api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, out);
}
static OrtStatus* ort_create_mem_info(const OrtApi* api, const char* name, int device_id, OrtMemoryInfo** out) {
	return api->CreateMemoryInfo(name, OrtArenaAllocator, device_id, OrtMemTypeDefault, out);
}
static void ort_release_mem_info(const OrtApi* api, OrtMemoryInfo* info) { api->ReleaseMemoryInfo(info); }

static OrtStatus* ort_get_default_allocator(const OrtApi* api, OrtAllocator** out) {
	return api->GetAllocatorWithDefaultOptions(out);
}
static OrtStatus* ort_create_allocator(const OrtApi* api, const OrtSession* session, const OrtMemoryInfo* mem_info, OrtAllocator** out) {
	return api->CreateAllocator(session, mem_info, out);
}
static void ort_release_allocator(const OrtApi* api, OrtAllocator* alloc) { api->ReleaseAllocator(alloc); }
static OrtStatus* ort_allocator_free(const OrtApi* api, OrtAllocator* alloc, void* p) {
	return api->AllocatorFree(alloc, p);
}

static OrtStatus* ort_create_tensor_as_value(const OrtApi* api, OrtAllocator* alloc, const int64_t* shape, size_t shape_len, ONNXTensorElementDataType dt, OrtValue** out) {
	return api->CreateTensorAsOrtValue(alloc, shape, shape_len, dt, out);
}
static OrtStatus* ort_create_tensor_with_data(const OrtApi* api, const OrtMemoryInfo* mem_info, void* data, size_t data_bytes, const int64_t* shape, size_t shape_len, ONNXTensorElementDataType dt, OrtValue** out) {
	return api->CreateTensorWithDataAsOrtValue(mem_info, data, data_bytes, shape, shape_len, dt, out);
}
static OrtStatus* ort_get_tensor_mutable_data(const OrtApi* api, OrtValue* val, void** out) {
	return api->GetTensorMutableData(val, out);
}
static void ort_release_value(const OrtApi* api, OrtValue* val) { api->ReleaseValue(val); }

static OrtStatus* ort_get_tensor_type_and_shape(const OrtApi* api, const OrtValue* val, OrtTensorTypeAndShapeInfo** out) {
	return api->GetTensorTypeAndShape(val, out);
}
static OrtStatus* ort_get_tensor_elem_type(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType* out) {
	return api->GetTensorElementType(info, out);
}
static OrtStatus* ort_get_dims_count(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, size_t* out) {
	return api->GetDimensionsCount(info, out);
}
static OrtStatus* ort_get_dims(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t n) {
	return api->GetDimensions(info, dims, n);
}
static void ort_release_type_and_shape(const OrtApi* api, OrtTensorTypeAndShapeInfo* info) {
	api->ReleaseTensorTypeAndShapeInfo(info);
}

static OrtStatus* ort_create_io_binding(const OrtApi* api, OrtSession* session, OrtIoBinding** out) {
	return api->CreateIoBinding(session, out);
}
static void ort_release_io_binding(const OrtApi* api, OrtIoBinding* b) { api->ReleaseIoBinding(b); }
static OrtStatus* ort_bind_input(const OrtApi* api, OrtIoBinding* b, const char* name, const OrtValue* val) {
	return api->BindInput(b, name, val);
}
static OrtStatus* ort_bind_output(const OrtApi* api, OrtIoBinding* b, const char* name, const OrtValue* val) {
	return api->BindOutput(b, name, val);
}
static OrtStatus* ort_bind_output_to_device(const OrtApi* api, OrtIoBinding* b, const char* name, const OrtMemoryInfo* mem) {
	return api->BindOutputToDevice(b, name, mem);
}
static void ort_clear_bound_inputs(const OrtApi* api, OrtIoBinding* b) { api->ClearBoundInputs(b); }
static void ort_clear_bound_outputs(const OrtApi* api, OrtIoBinding* b) { api->ClearBoundOutputs(b); }
static OrtStatus* ort_run_with_binding(const OrtApi* api, OrtSession* session, const OrtIoBinding* b) {
	return api->RunWithBinding(session, NULL, b);
}
static OrtStatus* ort_sync_bound_outputs(const OrtApi* api, OrtIoBinding* b) {
	return api->SynchronizeBoundOutputs(b);
}
static OrtStatus* ort_get_bound_output_values(const OrtApi* api, const OrtIoBinding* b, OrtAllocator* alloc, OrtValue*** out, size_t* count) {
	return api->GetBoundOutputValues(b, alloc, out, count);
}
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
)

// ElemType maps to ONNXTensorElementDataType.
type ElemType C.ONNXTensorElementDataType

const (
	ElemFloat32  ElemType = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
	ElemFloat16  ElemType = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
	ElemBFloat16 ElemType = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
	ElemInt32    ElemType = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
	ElemInt64    ElemType = C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
)

// ElemTypeFromDType converts a GoMLX DType to an ORT ElemType.
func ElemTypeFromDType(dt dtypes.DType) (ElemType, error) {
	switch dt {
	case dtypes.Float32:
		return ElemFloat32, nil
	case dtypes.Float16:
		return ElemFloat16, nil
	case dtypes.BFloat16:
		return ElemBFloat16, nil
	case dtypes.Int32:
		return ElemInt32, nil
	case dtypes.Int64:
		return ElemInt64, nil
	default:
		return 0, fmt.Errorf("ort: unsupported dtype %s", dt)
	}
}

var (
	initMu     sync.Mutex
	ortAPI     *C.OrtApi
	ortEnv     *C.OrtEnv
	ortVersion string
)

func statusErr(op string, status *C.OrtStatus) error {
	if status == nil {
		return nil
	}
	msg := C.GoString(C.ort_error_msg(ortAPI, status))
	C.ort_release_status(ortAPI, status)
	return fmt.Errorf("ort %s: %s", op, msg)
}

// FindLibraryPath locates libonnxruntime.so/.dylib from override, ORT_SO_PATH, or standard install paths.
func FindLibraryPath(override string) (string, error) {
	if override != "" {
		return override, nil
	}
	if env := os.Getenv("ORT_SO_PATH"); env != "" {
		return env, nil
	}
	libName := "libonnxruntime.so"
	if runtime.GOOS == "darwin" {
		libName = "libonnxruntime.dylib"
	}
	home, _ := os.UserHomeDir()
	candidates := []string{
		filepath.Join(home, ".local", "lib", "onnxruntime", libName),
		filepath.Join(home, ".local", "lib", libName),
		filepath.Join("/usr/local/lib", libName),
		filepath.Join("/usr/lib", libName),
		libName,
	}
	for _, c := range candidates {
		if c == libName {
			return c, nil
		}
		if _, err := os.Stat(c); err == nil {
			return c, nil
		}
	}
	return libName, nil
}

// Init loads libonnxruntime via dlopen and initializes the global OrtEnv.
func Init(libPath string) (string, error) {
	initMu.Lock()
	defer initMu.Unlock()
	if ortAPI != nil {
		return ortVersion, nil
	}
	resolved, err := FindLibraryPath(libPath)
	if err != nil {
		return "", err
	}
	cPath := C.CString(resolved)
	defer C.free(unsafe.Pointer(cPath))

	C.dlerror()
	handle := C.dlopen(cPath, C.RTLD_LAZY|C.RTLD_LOCAL)
	if handle == nil {
		return "", fmt.Errorf("ort: dlopen(%q): %s", resolved, C.GoString(C.dlerror()))
	}
	symName := C.CString("OrtGetApiBase")
	defer C.free(unsafe.Pointer(symName))
	C.dlerror()
	basePtr := C.dlsym(handle, symName)
	if errC := C.dlerror(); errC != nil || basePtr == nil {
		return "", fmt.Errorf("ort: dlsym(OrtGetApiBase): %s", C.GoString(errC))
	}

	if v := C.ort_get_version(basePtr); v != nil {
		ortVersion = C.GoString(v)
	}
	const maxAPI, minAPI = 26, 17
	for ver := uint32(maxAPI); ver >= minAPI; ver-- {
		if api := C.ort_get_api(basePtr, C.uint32_t(ver)); api != nil {
			ortAPI = api
			break
		}
	}
	if ortAPI == nil {
		return "", fmt.Errorf("ort: no compatible OrtApi version in [%d..%d]", minAPI, maxAPI)
	}

	logID := C.CString("gomlx-generate-ort")
	defer C.free(unsafe.Pointer(logID))
	if err := statusErr("CreateEnv", C.ort_create_env(ortAPI, C.ORT_LOGGING_LEVEL_WARNING, logID, &ortEnv)); err != nil {
		ortAPI = nil
		return "", err
	}
	return ortVersion, nil
}

// Session wraps an OrtSession.
type Session struct {
	s *C.OrtSession
}

// NewSession loads an ONNX model from disk (automatically resolving external .data files)
// with the requested execution provider ("cuda" or "cpu").
func NewSession(modelPath, ep string, cudaOpts map[string]string) (*Session, error) {
	if ortAPI == nil || ortEnv == nil {
		return nil, fmt.Errorf("ort: Init must be called before NewSession")
	}
	var opts *C.OrtSessionOptions
	if err := statusErr("CreateSessionOptions", C.ort_create_session_options(ortAPI, &opts)); err != nil {
		return nil, err
	}
	defer C.ort_release_session_options(ortAPI, opts)

	_ = statusErr("SetSessionGraphOptimizationLevel", C.ort_set_graph_opt_level(ortAPI, opts, C.ORT_ENABLE_ALL))
	_ = statusErr("SetSessionLogSeverityLevel", C.ort_set_log_severity(ortAPI, opts, 3)) // Error only

	if ep == "cuda" {
		var cudaProviderOpts *C.OrtCUDAProviderOptionsV2
		if err := statusErr("CreateCUDAProviderOptions", C.ort_create_cuda_opts(ortAPI, &cudaProviderOpts)); err != nil {
			return nil, err
		}
		defer C.ort_release_cuda_opts(ortAPI, cudaProviderOpts)

		if len(cudaOpts) > 0 {
			cKeys := make([]*C.char, 0, len(cudaOpts))
			cVals := make([]*C.char, 0, len(cudaOpts))
			for k, v := range cudaOpts {
				cKeys = append(cKeys, C.CString(k))
				cVals = append(cVals, C.CString(v))
			}
			defer func() {
				for i := range cKeys {
					C.free(unsafe.Pointer(cKeys[i]))
					C.free(unsafe.Pointer(cVals[i]))
				}
			}()
			if err := statusErr("UpdateCUDAProviderOptions", C.ort_update_cuda_opts(
				ortAPI, cudaProviderOpts, &cKeys[0], &cVals[0], C.size_t(len(cKeys)),
			)); err != nil {
				return nil, err
			}
		}
		if err := statusErr("AppendExecutionProvider_CUDA_V2", C.ort_append_cuda_ep(ortAPI, opts, cudaProviderOpts)); err != nil {
			return nil, err
		}
	} else if ep != "cpu" && ep != "" {
		return nil, fmt.Errorf("ort: unsupported execution provider %q (supported: cuda, cpu)", ep)
	}

	cPath := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cPath))
	var session *C.OrtSession
	if err := statusErr("CreateSession", C.ort_create_session(ortAPI, ortEnv, cPath, opts, &session)); err != nil {
		return nil, err
	}
	return &Session{s: session}, nil
}

// Close releases the underlying OrtSession.
func (s *Session) Close() {
	if s != nil && s.s != nil {
		C.ort_release_session(ortAPI, s.s)
		s.s = nil
	}
}

// MemoryInfo wraps an OrtMemoryInfo.
type MemoryInfo struct {
	m *C.OrtMemoryInfo
}

// NewCPUMemoryInfo creates a CPU OrtMemoryInfo.
func NewCPUMemoryInfo() (*MemoryInfo, error) {
	var m *C.OrtMemoryInfo
	if err := statusErr("CreateCpuMemoryInfo", C.ort_create_cpu_mem_info(ortAPI, &m)); err != nil {
		return nil, err
	}
	return &MemoryInfo{m: m}, nil
}

// NewCUDAMemoryInfo creates a CUDA OrtMemoryInfo for the given GPU device ID.
func NewCUDAMemoryInfo(deviceID int) (*MemoryInfo, error) {
	cName := C.CString("Cuda")
	defer C.free(unsafe.Pointer(cName))
	var m *C.OrtMemoryInfo
	if err := statusErr("CreateMemoryInfo(Cuda)", C.ort_create_mem_info(ortAPI, cName, C.int(deviceID), &m)); err != nil {
		return nil, err
	}
	return &MemoryInfo{m: m}, nil
}

// Close releases the OrtMemoryInfo.
func (m *MemoryInfo) Close() {
	if m != nil && m.m != nil {
		C.ort_release_mem_info(ortAPI, m.m)
		m.m = nil
	}
}

// Allocator wraps an OrtAllocator.
type Allocator struct {
	a     *C.OrtAllocator
	owned bool
}

// DefaultAllocator returns ORT's default CPU allocator (not owned).
func DefaultAllocator() (*Allocator, error) {
	var a *C.OrtAllocator
	if err := statusErr("GetAllocatorWithDefaultOptions", C.ort_get_default_allocator(ortAPI, &a)); err != nil {
		return nil, err
	}
	return &Allocator{a: a, owned: false}, nil
}

// NewAllocator creates a session-bound allocator for the given MemoryInfo (e.g., CUDA).
func (s *Session) NewAllocator(mem *MemoryInfo) (*Allocator, error) {
	var a *C.OrtAllocator
	if err := statusErr("CreateAllocator", C.ort_create_allocator(ortAPI, s.s, mem.m, &a)); err != nil {
		return nil, err
	}
	return &Allocator{a: a, owned: true}, nil
}

// Close releases an owned OrtAllocator.
func (a *Allocator) Close() {
	if a != nil && a.a != nil && a.owned {
		C.ort_release_allocator(ortAPI, a.a)
		a.a = nil
	}
}

// Value wraps an OrtValue tensor.
type Value struct {
	v *C.OrtValue
}

// NewTensor allocates a new ORT-managed tensor on the allocator's device (CPU or CUDA).
func NewTensor(alloc *Allocator, shape []int64, elemType ElemType) (*Value, error) {
	var shapePtr *C.int64_t
	if len(shape) > 0 {
		shapePtr = (*C.int64_t)(unsafe.Pointer(&shape[0]))
	}
	var v *C.OrtValue
	if err := statusErr("CreateTensorAsOrtValue", C.ort_create_tensor_as_value(
		ortAPI, alloc.a, shapePtr, C.size_t(len(shape)), C.ONNXTensorElementDataType(elemType), &v,
	)); err != nil {
		return nil, err
	}
	return &Value{v: v}, nil
}

// NewCPUTensorInt64 creates an OrtValue wrapping a Go []int64 slice (caller must keep data alive while in use).
func NewCPUTensorInt64(cpuMem *MemoryInfo, shape []int64, data []int64) (*Value, error) {
	var dataPtr unsafe.Pointer
	if len(data) > 0 {
		dataPtr = unsafe.Pointer(&data[0])
	}
	var shapePtr *C.int64_t
	if len(shape) > 0 {
		shapePtr = (*C.int64_t)(unsafe.Pointer(&shape[0]))
	}
	var v *C.OrtValue
	if err := statusErr("CreateTensorWithDataAsOrtValue(int64)", C.ort_create_tensor_with_data(
		ortAPI, cpuMem.m, dataPtr, C.size_t(len(data)*8), shapePtr, C.size_t(len(shape)),
		C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &v,
	)); err != nil {
		return nil, err
	}
	return &Value{v: v}, nil
}

// NewCPUTensorInt32 creates an OrtValue wrapping a Go []int32 slice.
func NewCPUTensorInt32(cpuMem *MemoryInfo, shape []int64, data []int32) (*Value, error) {
	var dataPtr unsafe.Pointer
	if len(data) > 0 {
		dataPtr = unsafe.Pointer(&data[0])
	}
	var shapePtr *C.int64_t
	if len(shape) > 0 {
		shapePtr = (*C.int64_t)(unsafe.Pointer(&shape[0]))
	}
	var v *C.OrtValue
	if err := statusErr("CreateTensorWithDataAsOrtValue(int32)", C.ort_create_tensor_with_data(
		ortAPI, cpuMem.m, dataPtr, C.size_t(len(data)*4), shapePtr, C.size_t(len(shape)),
		C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &v,
	)); err != nil {
		return nil, err
	}
	return &Value{v: v}, nil
}

// Close releases the OrtValue.
func (v *Value) Close() {
	if v != nil && v.v != nil {
		C.ort_release_value(ortAPI, v.v)
		v.v = nil
	}
}

// TypeAndShape returns the tensor's element type and dimensions.
func (v *Value) TypeAndShape() (ElemType, []int64, error) {
	var info *C.OrtTensorTypeAndShapeInfo
	if err := statusErr("GetTensorTypeAndShape", C.ort_get_tensor_type_and_shape(ortAPI, v.v, &info)); err != nil {
		return 0, nil, err
	}
	defer C.ort_release_type_and_shape(ortAPI, info)

	var dt C.ONNXTensorElementDataType
	if err := statusErr("GetTensorElementType", C.ort_get_tensor_elem_type(ortAPI, info, &dt)); err != nil {
		return 0, nil, err
	}
	var rank C.size_t
	if err := statusErr("GetDimensionsCount", C.ort_get_dims_count(ortAPI, info, &rank)); err != nil {
		return 0, nil, err
	}
	dims := make([]int64, int(rank))
	if rank > 0 {
		if err := statusErr("GetDimensions", C.ort_get_dims(ortAPI, info, (*C.int64_t)(unsafe.Pointer(&dims[0])), rank)); err != nil {
			return 0, nil, err
		}
	}
	return ElemType(dt), dims, nil
}

// ArgMaxLastToken computes greedy argmax over the last sequence position of a CPU logits tensor
// shaped [1, seqLen, vocabSize].
func (v *Value) ArgMaxLastToken() (int, error) {
	elemType, dims, err := v.TypeAndShape()
	if err != nil {
		return 0, err
	}
	if len(dims) != 3 || dims[0] != 1 || dims[1] < 1 || dims[2] < 1 {
		return 0, fmt.Errorf("ort: expected logits shape [1, seq, vocab], got %v", dims)
	}
	seqLen := int(dims[1])
	vocabSize := int(dims[2])
	offset := (seqLen - 1) * vocabSize

	var rawPtr unsafe.Pointer
	if err := statusErr("GetTensorMutableData", C.ort_get_tensor_mutable_data(ortAPI, v.v, &rawPtr)); err != nil {
		return 0, err
	}

	bestIdx := 0
	bestVal := float32(math.Inf(-1))
	switch elemType {
	case ElemFloat16:
		data := unsafe.Slice((*uint16)(rawPtr), seqLen*vocabSize)
		row := data[offset : offset+vocabSize]
		for i, bits := range row {
			val := float16.FromBits(bits).Float32()
			if val > bestVal {
				bestVal = val
				bestIdx = i
			}
		}
	case ElemBFloat16:
		data := unsafe.Slice((*uint16)(rawPtr), seqLen*vocabSize)
		row := data[offset : offset+vocabSize]
		for i, bits := range row {
			val := bfloat16.FromBits(bits).Float32()
			if val > bestVal {
				bestVal = val
				bestIdx = i
			}
		}
	case ElemFloat32:
		data := unsafe.Slice((*float32)(rawPtr), seqLen*vocabSize)
		row := data[offset : offset+vocabSize]
		for i, val := range row {
			if val > bestVal {
				bestVal = val
				bestIdx = i
			}
		}
	default:
		return 0, fmt.Errorf("ort: unsupported logits elem type %d", elemType)
	}
	return bestIdx, nil
}

// IoBinding wraps an OrtIoBinding for zero-copy device-resident KV cache execution.
type IoBinding struct {
	b       *C.OrtIoBinding
	session *Session
}

// NewIoBinding creates an IoBinding associated with the session.
func (s *Session) NewIoBinding() (*IoBinding, error) {
	var b *C.OrtIoBinding
	if err := statusErr("CreateIoBinding", C.ort_create_io_binding(ortAPI, s.s, &b)); err != nil {
		return nil, err
	}
	return &IoBinding{b: b, session: s}, nil
}

// Close releases the OrtIoBinding.
func (b *IoBinding) Close() {
	if b != nil && b.b != nil {
		C.ort_release_io_binding(ortAPI, b.b)
		b.b = nil
	}
}

// BindInput binds an OrtValue to a named graph input.
func (b *IoBinding) BindInput(name string, val *Value) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	return statusErr("BindInput("+name+")", C.ort_bind_input(ortAPI, b.b, cName, val.v))
}

// BindOutput binds a pre-allocated OrtValue to a named graph output (for past_present_share_buffer).
func (b *IoBinding) BindOutput(name string, val *Value) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	return statusErr("BindOutput("+name+")", C.ort_bind_output(ortAPI, b.b, cName, val.v))
}

// BindOutputToDevice instructs ORT to allocate the named output on the specified device.
func (b *IoBinding) BindOutputToDevice(name string, mem *MemoryInfo) error {
	cName := C.CString(name)
	defer C.free(unsafe.Pointer(cName))
	return statusErr("BindOutputToDevice("+name+")", C.ort_bind_output_to_device(ortAPI, b.b, cName, mem.m))
}

// ClearBoundInputs clears all bound inputs.
func (b *IoBinding) ClearBoundInputs() {
	C.ort_clear_bound_inputs(ortAPI, b.b)
}

// ClearBoundOutputs clears all bound outputs.
func (b *IoBinding) ClearBoundOutputs() {
	C.ort_clear_bound_outputs(ortAPI, b.b)
}

// Run executes the session with the current bindings and synchronizes outputs.
func (b *IoBinding) Run() error {
	if err := statusErr("RunWithBinding", C.ort_run_with_binding(ortAPI, b.session.s, b.b)); err != nil {
		return err
	}
	return statusErr("SynchronizeBoundOutputs", C.ort_sync_bound_outputs(ortAPI, b.b))
}

// GetBoundOutputValues returns newly owned Value handles for all bound outputs.
// Caller must Close() every returned Value.
func (b *IoBinding) GetBoundOutputValues() ([]*Value, error) {
	alloc, err := DefaultAllocator()
	if err != nil {
		return nil, err
	}
	var rawVals **C.OrtValue
	var count C.size_t
	if err := statusErr("GetBoundOutputValues", C.ort_get_bound_output_values(ortAPI, b.b, alloc.a, &rawVals, &count)); err != nil {
		return nil, err
	}
	if count == 0 {
		return nil, nil
	}
	cSlice := unsafe.Slice(rawVals, int(count))
	res := make([]*Value, int(count))
	for i, cv := range cSlice {
		res[i] = &Value{v: cv}
	}
	_ = statusErr("AllocatorFree(GetBoundOutputValues)", C.ort_allocator_free(ortAPI, alloc.a, unsafe.Pointer(rawVals)))
	return res, nil
}
