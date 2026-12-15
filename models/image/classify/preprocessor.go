// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package classify implements HuggingFace SafeTensors image classification models
// (ViT / DeiT and ResNet) and image preprocessing for GoMLX.
package classify

import (
	"encoding/json"
	"fmt"
	"image"
	"math"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes/float16"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/gomlx/core/tensors"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"golang.org/x/image/draw"
)

// Default ImageNet normalization constants.
var (
	ImageNetDefaultMean = [3]float32{0.485, 0.456, 0.406}
	ImageNetDefaultStd  = [3]float32{0.229, 0.224, 0.225}
)

// InterpMode selects the CPU image interpolation kernel used when resizing images.
type InterpMode int

const (
	// InterpAuto chooses CatmullRom (bicubic) for PIL resample=3, and BiLinear otherwise.
	InterpAuto InterpMode = iota
	// InterpBilinear uses bilinear interpolation (fast, good quality).
	InterpBilinear
	// InterpCatmullRom uses Catmull-Rom bicubic interpolation (matches PIL bicubic).
	InterpCatmullRom
	// InterpApproxBilinear uses faster approximate bilinear interpolation.
	InterpApproxBilinear
)

// ParseInterpMode parses a CLI string ("auto", "bilinear", "bicubic", "catmullrom", "approx").
func ParseInterpMode(s string) (InterpMode, error) {
	switch s {
	case "", "auto":
		return InterpAuto, nil
	case "bilinear", "linear":
		return InterpBilinear, nil
	case "bicubic", "catmullrom", "cubic":
		return InterpCatmullRom, nil
	case "approx", "approx_bilinear":
		return InterpApproxBilinear, nil
	default:
		return InterpAuto, fmt.Errorf("unknown interpolation mode %q (want auto, bilinear, bicubic, approx)", s)
	}
}

// String returns the human-readable name of InterpMode.
func (m InterpMode) String() string {
	switch m {
	case InterpBilinear:
		return "bilinear"
	case InterpCatmullRom:
		return "bicubic"
	case InterpApproxBilinear:
		return "approx_bilinear"
	default:
		return "auto"
	}
}

// SizeSpec handles HuggingFace's polymorphic preprocessor size field, which may be:
//   - a single integer (e.g. 224)
//   - {"height": 224, "width": 224}
//   - {"shortest_edge": 224}
type SizeSpec struct {
	Height       int `json:"height,omitempty"`
	Width        int `json:"width,omitempty"`
	ShortestEdge int `json:"shortest_edge,omitempty"`
}

// UnmarshalJSON parses either an integer or an object into SizeSpec.
func (s *SizeSpec) UnmarshalJSON(data []byte) error {
	var single int
	if err := json.Unmarshal(data, &single); err == nil {
		s.Height = single
		s.Width = single
		return nil
	}
	type alias SizeSpec
	var obj alias
	if err := json.Unmarshal(data, &obj); err != nil {
		return err
	}
	*s = SizeSpec(obj)
	return nil
}

// PreprocessorConfig holds image preprocessing parameters parsed from HuggingFace's
// preprocessor_config.json (or constructed manually).
type PreprocessorConfig struct {
	DoResize      *bool      `json:"do_resize,omitempty"`
	DoCenterCrop  *bool      `json:"do_center_crop,omitempty"`
	DoRescale     *bool      `json:"do_rescale,omitempty"`
	DoNormalize   *bool      `json:"do_normalize,omitempty"`
	Size          SizeSpec   `json:"size,omitempty"`
	CropSize      SizeSpec   `json:"crop_size,omitempty"`
	CropPct       float64    `json:"crop_pct,omitempty"`
	RescaleFactor *float64   `json:"rescale_factor,omitempty"`
	ImageMean     []float32  `json:"image_mean,omitempty"`
	ImageStd      []float32  `json:"image_std,omitempty"`
	Resample      int        `json:"resample,omitempty"`
	Interp        InterpMode `json:"-"`
}

// DefaultPreprocessorConfig returns ImageNet-standard 224x224 preprocessing defaults.
func DefaultPreprocessorConfig() *PreprocessorConfig {
	t := true
	rf := 1.0 / 255.0
	return &PreprocessorConfig{
		DoResize:      &t,
		DoRescale:     &t,
		DoNormalize:   &t,
		Size:          SizeSpec{Height: 224, Width: 224},
		RescaleFactor: &rf,
		ImageMean:     []float32{ImageNetDefaultMean[0], ImageNetDefaultMean[1], ImageNetDefaultMean[2]},
		ImageStd:      []float32{ImageNetDefaultStd[0], ImageNetDefaultStd[1], ImageNetDefaultStd[2]},
		Resample:      2,
	}
}

// LoadPreprocessorConfig reads preprocessor_config.json from repo, falling back to
// defaults if the file is absent.
func LoadPreprocessorConfig(repo *hub.Repo) (*PreprocessorConfig, error) {
	cfg := DefaultPreprocessorConfig()
	if repo == nil {
		return cfg, nil
	}
	data, err := repo.ReadFile("preprocessor_config.json")
	if err != nil {
		// Not every repo includes preprocessor_config.json; return defaults cleanly.
		return cfg, nil
	}
	parsed := &PreprocessorConfig{}
	if err := json.Unmarshal(data, parsed); err != nil {
		return nil, fmt.Errorf("failed to parse preprocessor_config.json: %w", err)
	}
	parsed.applyDefaults()
	return parsed, nil
}

func (p *PreprocessorConfig) applyDefaults() {
	if p.DoResize == nil {
		t := true
		p.DoResize = &t
	}
	if p.DoRescale == nil {
		t := true
		p.DoRescale = &t
	}
	if p.DoNormalize == nil {
		t := true
		p.DoNormalize = &t
	}
	if p.RescaleFactor == nil {
		rf := 1.0 / 255.0
		p.RescaleFactor = &rf
	}
	if len(p.ImageMean) != 3 {
		p.ImageMean = []float32{ImageNetDefaultMean[0], ImageNetDefaultMean[1], ImageNetDefaultMean[2]}
	}
	if len(p.ImageStd) != 3 {
		p.ImageStd = []float32{ImageNetDefaultStd[0], ImageNetDefaultStd[1], ImageNetDefaultStd[2]}
	}
}

// TargetSize returns the final (height, width) produced by this preprocessor.
func (p *PreprocessorConfig) TargetSize(fallbackH, fallbackW int) (height, width int) {
	if p.DoCenterCrop != nil && *p.DoCenterCrop {
		if p.CropSize.Height > 0 && p.CropSize.Width > 0 {
			return p.CropSize.Height, p.CropSize.Width
		}
		if p.CropSize.ShortestEdge > 0 {
			return p.CropSize.ShortestEdge, p.CropSize.ShortestEdge
		}
	}
	if p.Size.Height > 0 && p.Size.Width > 0 {
		return p.Size.Height, p.Size.Width
	}
	if p.Size.ShortestEdge > 0 {
		return p.Size.ShortestEdge, p.Size.ShortestEdge
	}
	if fallbackH > 0 && fallbackW > 0 {
		return fallbackH, fallbackW
	}
	return 224, 224
}

// InputSpec describes the exact single-image tensor layout, dimensions, dtype, and
// preprocessing configuration expected by an image classification model.
type InputSpec struct {
	Height       int
	Width        int
	Channels     int
	ChannelsAxis timages.ChannelsAxisConfig
	DType        dtypes.DType
	Preprocessor *PreprocessorConfig
}

// SingleImageShape returns the 3D shape of a single preprocessed image:
// [H, W, C] for ChannelsLast or [C, H, W] for ChannelsFirst.
func (s InputSpec) SingleImageShape() shapes.Shape {
	if s.ChannelsAxis == timages.ChannelsFirst {
		return shapes.Make(s.DType, s.Channels, s.Height, s.Width)
	}
	return shapes.Make(s.DType, s.Height, s.Width, s.Channels)
}

// BatchShape returns the 4D shape of a batch of batchSize preprocessed images.
func (s InputSpec) BatchShape(batchSize int) shapes.Shape {
	if s.ChannelsAxis == timages.ChannelsFirst {
		return shapes.Make(s.DType, batchSize, s.Channels, s.Height, s.Width)
	}
	return shapes.Make(s.DType, batchSize, s.Height, s.Width, s.Channels)
}

// String formats InputSpec for logging and cache key generation.
func (s InputSpec) String() string {
	layout := "NHWC"
	if s.ChannelsAxis == timages.ChannelsFirst {
		layout = "NCHW"
	}
	return fmt.Sprintf("%dx%dx%d (%s, %s)", s.Height, s.Width, s.Channels, layout, s.DType)
}

func (p *PreprocessorConfig) scaler() draw.Scaler {
	mode := p.Interp
	if mode == InterpAuto {
		if p.Resample == 3 {
			mode = InterpCatmullRom
		} else {
			mode = InterpBilinear
		}
	}
	switch mode {
	case InterpCatmullRom:
		return draw.CatmullRom
	case InterpApproxBilinear:
		return draw.ApproxBiLinear
	default:
		return draw.BiLinear
	}
}

// ResizeImage resizes (and optionally center-crops) img to an *image.RGBA of size
// (spec.Width, spec.Height) following spec.Preprocessor.
func ResizeImage(img image.Image, spec InputSpec) *image.RGBA {
	p := spec.Preprocessor
	if p == nil {
		p = DefaultPreprocessorConfig()
	}
	targetW, targetH := spec.Width, spec.Height
	srcBounds := img.Bounds()
	srcW, srcH := srcBounds.Dx(), srcBounds.Dy()
	scaler := p.scaler()

	// Determine whether to do shortest-edge resize + center crop (e.g. ResNet / ConvNeXt).
	useCenterCrop := (p.DoCenterCrop != nil && *p.DoCenterCrop) || (p.CropPct > 0 && p.CropPct < 1.0)
	if useCenterCrop && srcW > 0 && srcH > 0 {
		resizeShort := p.Size.ShortestEdge
		if resizeShort <= 0 {
			if p.CropPct > 0 && p.CropPct < 1.0 {
				resizeShort = int(math.Floor(float64(max(targetH, targetW)) / p.CropPct))
			} else {
				resizeShort = max(targetH, targetW)
			}
		}
		var interW, interH int
		if srcW < srcH {
			interW = resizeShort
			interH = max(1, int(math.Round(float64(srcH)*float64(resizeShort)/float64(srcW))))
		} else {
			interH = resizeShort
			interW = max(1, int(math.Round(float64(srcW)*float64(resizeShort)/float64(srcH))))
		}
		// Ensure intermediate image is at least as large as target crop.
		if interW < targetW {
			interW = targetW
		}
		if interH < targetH {
			interH = targetH
		}

		// Map the target center crop directly back to source coordinates to avoid allocating
		// an intermediate full-size RGBA buffer.
		cropX0 := (interW - targetW) / 2
		cropY0 := (interH - targetH) / 2
		scaleX := float64(srcW) / float64(interW)
		scaleY := float64(srcH) / float64(interH)
		sx0 := srcBounds.Min.X + int(math.Round(float64(cropX0)*scaleX))
		sy0 := srcBounds.Min.Y + int(math.Round(float64(cropY0)*scaleY))
		sx1 := srcBounds.Min.X + int(math.Round(float64(cropX0+targetW)*scaleX))
		sy1 := srcBounds.Min.Y + int(math.Round(float64(cropY0+targetH)*scaleY))
		if sx1 <= sx0 {
			sx1 = sx0 + 1
		}
		if sy1 <= sy0 {
			sy1 = sy0 + 1
		}
		srcCrop := image.Rect(sx0, sy0, sx1, sy1).Intersect(srcBounds)
		dst := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
		scaler.Scale(dst, dst.Bounds(), img, srcCrop, draw.Src, nil)
		return dst
	}

	dst := image.NewRGBA(image.Rect(0, 0, targetW, targetH))
	scaler.Scale(dst, dst.Bounds(), img, srcBounds, draw.Src, nil)
	return dst
}

// PreprocessImage resizes, rescales, normalizes, and converts img into a 3D GoMLX host
// tensor matching spec (shape [H, W, 3] for ChannelsLast or [3, H, W] for ChannelsFirst).
func PreprocessImage(img image.Image, spec InputSpec) (*tensors.Tensor, error) {
	if spec.Channels != 3 {
		return nil, fmt.Errorf("classify.PreprocessImage: unsupported channel count %d (expected 3)", spec.Channels)
	}
	rgba := ResizeImage(img, spec)
	p := spec.Preprocessor
	if p == nil {
		p = DefaultPreprocessorConfig()
	}

	rescale := float32(1.0 / 255.0)
	if p.DoRescale != nil && !*p.DoRescale {
		rescale = 1.0
	} else if p.RescaleFactor != nil && *p.RescaleFactor > 0 {
		rescale = float32(*p.RescaleFactor)
	}

	var scale, offset [3]float32
	if p.DoNormalize != nil && *p.DoNormalize && len(p.ImageMean) == 3 && len(p.ImageStd) == 3 {
		for c := range 3 {
			invStd := 1.0 / p.ImageStd[c]
			scale[c] = rescale * invStd
			offset[c] = -p.ImageMean[c] * invStd
		}
	} else {
		for c := range 3 {
			scale[c] = rescale
			offset[c] = 0
		}
	}

	t := tensors.FromShape(spec.SingleImageShape())
	h, w := spec.Height, spec.Width
	pix := rgba.Pix
	stride := rgba.Stride
	chw := spec.ChannelsAxis == timages.ChannelsFirst

	switch spec.DType {
	case dtypes.Float32:
		tensors.MutableFlatData[float32](t, func(flat []float32) {
			if chw {
				plane := h * w
				for y := range h {
					row := pix[y*stride:]
					base := y * w
					for x := range w {
						pOff := x * 4
						idx := base + x
						flat[idx] = float32(row[pOff])*scale[0] + offset[0]
						flat[plane+idx] = float32(row[pOff+1])*scale[1] + offset[1]
						flat[2*plane+idx] = float32(row[pOff+2])*scale[2] + offset[2]
					}
				}
			} else {
				for y := range h {
					row := pix[y*stride:]
					base := y * w * 3
					for x := range w {
						pOff := x * 4
						idx := base + x*3
						flat[idx] = float32(row[pOff])*scale[0] + offset[0]
						flat[idx+1] = float32(row[pOff+1])*scale[1] + offset[1]
						flat[idx+2] = float32(row[pOff+2])*scale[2] + offset[2]
					}
				}
			}
		})
	case dtypes.Float16:
		tensors.MutableFlatData[float16.Float16](t, func(flat []float16.Float16) {
			if chw {
				plane := h * w
				for y := range h {
					row := pix[y*stride:]
					base := y * w
					for x := range w {
						pOff := x * 4
						idx := base + x
						flat[idx] = float16.FromFloat32(float32(row[pOff])*scale[0] + offset[0])
						flat[plane+idx] = float16.FromFloat32(float32(row[pOff+1])*scale[1] + offset[1])
						flat[2*plane+idx] = float16.FromFloat32(float32(row[pOff+2])*scale[2] + offset[2])
					}
				}
			} else {
				for y := range h {
					row := pix[y*stride:]
					base := y * w * 3
					for x := range w {
						pOff := x * 4
						idx := base + x*3
						flat[idx] = float16.FromFloat32(float32(row[pOff])*scale[0] + offset[0])
						flat[idx+1] = float16.FromFloat32(float32(row[pOff+1])*scale[1] + offset[1])
						flat[idx+2] = float16.FromFloat32(float32(row[pOff+2])*scale[2] + offset[2])
					}
				}
			}
		})
	case dtypes.BFloat16:
		tensors.MutableFlatData[bfloat16.BFloat16](t, func(flat []bfloat16.BFloat16) {
			if chw {
				plane := h * w
				for y := range h {
					row := pix[y*stride:]
					base := y * w
					for x := range w {
						pOff := x * 4
						idx := base + x
						flat[idx] = bfloat16.FromFloat32(float32(row[pOff])*scale[0] + offset[0])
						flat[plane+idx] = bfloat16.FromFloat32(float32(row[pOff+1])*scale[1] + offset[1])
						flat[2*plane+idx] = bfloat16.FromFloat32(float32(row[pOff+2])*scale[2] + offset[2])
					}
				}
			} else {
				for y := range h {
					row := pix[y*stride:]
					base := y * w * 3
					for x := range w {
						pOff := x * 4
						idx := base + x*3
						flat[idx] = bfloat16.FromFloat32(float32(row[pOff])*scale[0] + offset[0])
						flat[idx+1] = bfloat16.FromFloat32(float32(row[pOff+1])*scale[1] + offset[1])
						flat[idx+2] = bfloat16.FromFloat32(float32(row[pOff+2])*scale[2] + offset[2])
					}
				}
			}
		})
	default:
		t.MustFinalizeAll()
		return nil, fmt.Errorf("classify.PreprocessImage: unsupported dtype %s", spec.DType)
	}
	return t, nil
}
