// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"path"
	"strings"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/image/classify"
	"github.com/gomlx/gomlx/core/graph"
	timages "github.com/gomlx/gomlx/core/tensors/images"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/onnx-gomlx/onnx"
	"github.com/gomlx/onnx-gomlx/onnx/parser"
)

// hasSafetensors reports whether repo contains any .safetensors file.
func hasSafetensors(repo *hub.Repo) bool {
	for fileName, err := range repo.IterFileNames() {
		if err != nil {
			return false
		}
		if strings.HasSuffix(fileName, ".safetensors") {
			return true
		}
	}
	return false
}

// findONNXFile locates an ONNX model file in repo, preferring explicitFile if given,
// then model.onnx, onnx/model.onnx, or the first .onnx file found.
func findONNXFile(repo *hub.Repo, explicitFile string) (string, bool) {
	if explicitFile != "" {
		return explicitFile, true
	}
	var allONNX []string
	for fileName, err := range repo.IterFileNames() {
		if err != nil {
			return "", false
		}
		if strings.HasSuffix(fileName, ".onnx") {
			allONNX = append(allONNX, fileName)
		}
	}
	if len(allONNX) == 0 {
		return "", false
	}
	for _, preferred := range []string{"model.onnx", "onnx/model.onnx"} {
		for _, f := range allONNX {
			if f == preferred {
				return f, true
			}
		}
	}
	return allONNX[0], true
}

// loadedONNXClassifier wraps an ONNX image classification model with its auto-detected
// InputSpec and optional id2label map.
type loadedONNXClassifier struct {
	onnxFile  string
	onnxModel onnx.Model
	inputName string
	inputSpec classify.InputSpec
	id2label  map[int]string
}

func loadONNXClassifier(repo *hub.Repo, onnxFile string, forceFloat32 bool) (*loadedONNXClassifier, error) {
	// Download external data sidecar (.onnx_data / .onnx.data) if present.
	onnxDir := path.Dir(onnxFile)
	base := path.Base(onnxFile)
	for fileName, err := range repo.IterFileNames() {
		if err != nil {
			break
		}
		if path.Dir(fileName) == onnxDir &&
			(strings.HasPrefix(path.Base(fileName), base+"_data") || strings.HasPrefix(path.Base(fileName), base+".data")) {
			if _, dlErr := repo.DownloadFile(fileName); dlErr != nil {
				return nil, fmt.Errorf("failed downloading ONNX external data %q: %w", fileName, dlErr)
			}
		}
	}

	localPath, err := repo.DownloadFile(onnxFile)
	if err != nil {
		return nil, fmt.Errorf("failed downloading ONNX file %q: %w", onnxFile, err)
	}
	onnxModel, err := parser.ParseFile(localPath)
	if err != nil {
		return nil, fmt.Errorf("failed parsing ONNX file %q: %w", localPath, err)
	}

	inputNames, inputShapes := onnxModel.Inputs()
	if len(inputNames) == 0 {
		return nil, fmt.Errorf("ONNX model %q has no inputs", onnxFile)
	}

	// Pick the 4D image input (or first input as fallback).
	inputIdx := 0
	for i, s := range inputShapes {
		if s.Rank() == 4 {
			inputIdx = i
			break
		}
	}
	inputName := inputNames[inputIdx]
	inShape := inputShapes[inputIdx]

	preproc, err := classify.LoadPreprocessorConfig(repo)
	if err != nil {
		return nil, err
	}
	h, w := preproc.TargetSize(224, 224)

	// Infer layout (NCHW vs NHWC) and static H/W from the ONNX input shape when available.
	layout := timages.ChannelsFirst
	channels := 3
	if inShape.Rank() == 4 {
		d1, d2, d3 := inShape.Dimensions[1], inShape.Dimensions[2], inShape.Dimensions[3]
		if d3 == 3 && d1 != 3 {
			layout = timages.ChannelsLast
			if d1 > 0 {
				h = d1
			}
			if d2 > 0 {
				w = d2
			}
		} else {
			layout = timages.ChannelsFirst
			if d1 > 0 {
				channels = d1
			}
			if d2 > 0 {
				h = d2
			}
			if d3 > 0 {
				w = d3
			}
		}
	}

	dt := inShape.DType
	if dt == dtypes.InvalidDType || forceFloat32 {
		dt = dtypes.Float32
	}

	return &loadedONNXClassifier{
		onnxFile:  onnxFile,
		onnxModel: onnxModel,
		inputName: inputName,
		inputSpec: classify.InputSpec{
			Height:       h,
			Width:        w,
			Channels:     channels,
			ChannelsAxis: layout,
			DType:        dt,
			Preprocessor: preproc,
		},
		id2label: classify.LoadID2Label(repo),
	}, nil
}

func (c *loadedONNXClassifier) Forward(scope *model.Scope, images *graph.Node) *graph.Node {
	g := images.Graph()
	scope.SetTraining(g, false)
	outputs := c.onnxModel.CallGraph(scope, g, map[string]*graph.Node{
		c.inputName: images,
	})
	return outputs[0]
}

func (c *loadedONNXClassifier) Label(classID int) string {
	if c.id2label == nil {
		return ""
	}
	return c.id2label[classID]
}
