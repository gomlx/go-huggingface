// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseONNXFileDType(t *testing.T) {
	cases := []struct {
		file     string
		wantTag  string
		explicit bool
	}{
		{"model.onnx", "", false},
		{"onnx/model.onnx", "", false},
		{"inference.onnx", "", false},
		{"model_fp32.onnx", "f32", true},
		{"onnx/model_f32.onnx", "f32", true},
		{"model_fp16.onnx", "f16", true},
		{"onnx/model_fp16.onnx", "f16", true},
		{"onnx/model-f16.onnx", "f16", true},
		{"onnx/model_bf16.onnx", "bf16", true},
		{"onnx/model_bfloat16.onnx", "bf16", true},
		{"onnx/model_int8.onnx", "int8", true},
		{"onnx/model_uint8.onnx", "uint8", true},
		{"onnx/model_q8.onnx", "q8", true},
		{"onnx/model_quantized.onnx", "quantized", true},
		{"onnx/model_q4.onnx", "q4", true},
		{"onnx/model_q4f16.onnx", "q4f16", true},
		{"onnx/model_q4_f16.onnx", "q4f16", true},
		{"onnx/model_q4_fp16.onnx", "q4f16", true},
		{"onnx/model_bnb4.onnx", "bnb4", true},
		{"onnx/model_fp8_e4m3.onnx", "fp8_e4m3", true},
		{"fp16/model.onnx", "f16", true},
		{"cpu-int4/model.onnx", "int4", true},
	}

	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			gotTag, gotExplicit := parseONNXFileDType(tc.file)
			assert.Equal(t, tc.wantTag, gotTag)
			assert.Equal(t, tc.explicit, gotExplicit)
		})
	}
}

func TestMonitoredONNXRepos(t *testing.T) {
	mobilenetFiles := []onnxFileEntry{
		{name: "onnx/model.onnx", size: 13_400_000},
		{name: "onnx/model_bnb4.onnx", size: 13_400_000},
		{name: "onnx/model_fp16.onnx", size: 6_700_000},
		{name: "onnx/model_int8.onnx", size: 3_500_000},
		{name: "onnx/model_q4.onnx", size: 13_400_000},
		{name: "onnx/model_quantized.onnx", size: 3_500_000},
		{name: "onnx/model_uint8.onnx", size: 3_500_000},
	}

	for _, repoID := range []string{
		"onnx-community/mobilenet_v2_1.0_224",
		"onnx-community/mobilenetv3_small_100.lamb_in1k",
		"onnx-community/mobilenetv4_conv_small.e2400_r224_in1k",
	} {
		t.Run(repoID, func(t *testing.T) {
			variants := parseONNXVariants(mobilenetFiles)
			var gotDTypes []string
			for _, v := range variants {
				gotDTypes = append(gotDTypes, v.dtype)
			}
			assert.Equal(t, []string{"f32", "f16", "q8", "int8", "uint8", "q4", "bnb4"}, gotDTypes)

			// Empty -dtype must error and list all recognized versions.
			_, err := selectModelVariant(repoID, variants, "")
			require.Error(t, err)
			for _, dt := range gotDTypes {
				assert.Contains(t, err.Error(), dt)
			}
			assert.Contains(t, err.Error(), "quantized")

			// Verify every version and common aliases select the right file.
			selections := map[string]string{
				"f32":       "onnx/model.onnx",
				"FP32":      "onnx/model.onnx",
				"float32":   "onnx/model.onnx",
				"f16":       "onnx/model_fp16.onnx",
				"fp16":      "onnx/model_fp16.onnx",
				"F16":       "onnx/model_fp16.onnx",
				"q8":        "onnx/model_quantized.onnx",
				"quantized": "onnx/model_quantized.onnx",
				"int8":      "onnx/model_int8.onnx",
				"i8":        "onnx/model_int8.onnx",
				"uint8":     "onnx/model_uint8.onnx",
				"u8":        "onnx/model_uint8.onnx",
				"Q4":        "onnx/model_q4.onnx",
				"bnb4":      "onnx/model_bnb4.onnx",
			}
			for req, wantFile := range selections {
				sel, err := selectModelVariant(repoID, variants, req)
				require.NoError(t, err, "request %q", req)
				assert.Equal(t, wantFile, sel.file, "request %q", req)
			}

			// Unsupported dtype must error cleanly and list available options.
			_, err = selectModelVariant(repoID, variants, "bf16")
			require.Error(t, err)
			assert.Contains(t, err.Error(), "not available")
			assert.Contains(t, err.Error(), "f16")
		})
	}

	t.Run("Xenova/convnext-tiny-224", func(t *testing.T) {
		files := append(append([]onnxFileEntry(nil), mobilenetFiles...), onnxFileEntry{
			name: "onnx/model_q4f16.onnx",
			size: 19_200_000,
		})
		variants := parseONNXVariants(files)
		var gotDTypes []string
		for _, v := range variants {
			gotDTypes = append(gotDTypes, v.dtype)
		}
		assert.Equal(t, []string{"f32", "f16", "q8", "int8", "uint8", "q4f16", "q4", "bnb4"}, gotDTypes)

		_, err := selectModelVariant("Xenova/convnext-tiny-224", variants, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "q4f16")

		for _, req := range []string{"q4f16", "Q4F16", "q4_f16", "q4-fp16"} {
			sel, err := selectModelVariant("Xenova/convnext-tiny-224", variants, req)
			require.NoError(t, err, "request %q", req)
			assert.Equal(t, "onnx/model_q4f16.onnx", sel.file)
		}
	})

	t.Run("PaddlePaddle/PP-OCRv6_small_det_onnx", func(t *testing.T) {
		files := []onnxFileEntry{{name: "inference.onnx", size: 9_400_000}}
		variants := parseONNXVariants(files)
		require.Len(t, variants, 1)
		assert.Equal(t, "f32", variants[0].dtype)

		// Single variant auto-selects when -dtype is empty.
		sel, err := selectModelVariant("PaddlePaddle/PP-OCRv6_small_det_onnx", variants, "")
		require.NoError(t, err)
		assert.Equal(t, "inference.onnx", sel.file)

		// Explicit f32/fp32 also works; f16 fails cleanly.
		sel, err = selectModelVariant("PaddlePaddle/PP-OCRv6_small_det_onnx", variants, "fp32")
		require.NoError(t, err)
		assert.Equal(t, "inference.onnx", sel.file)

		_, err = selectModelVariant("PaddlePaddle/PP-OCRv6_small_det_onnx", variants, "f16")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "inference.onnx")
	})
}

func writeTestFile(t *testing.T, dir, relPath, content string) {
	t.Helper()
	full := filepath.Join(dir, relPath)
	require.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
	require.NoError(t, os.WriteFile(full, []byte(content), 0o644))
}

func TestDiscoverModelVariantsLocalRepos(t *testing.T) {
	t.Run("microsoft/resnet-50 (SafeTensors only)", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, dir, "config.json", `{
			"model_type": "resnet",
			"torch_dtype": "float32",
			"depths": [3, 4, 6, 3],
			"hidden_sizes": [256, 512, 1024, 2048],
			"num_labels": 1000
		}`)
		writeTestFile(t, dir, "model.safetensors", "dummy-weights")

		repo := hub.NewLocal(dir)
		variants, err := discoverModelVariants(repo)
		require.NoError(t, err)
		require.Len(t, variants, 1)
		assert.Equal(t, "f32", variants[0].dtype)
		assert.Equal(t, "safetensors", variants[0].kind)
		assert.Equal(t, "resnet", variants[0].detail)

		// Single variant auto-selects when -dtype is empty.
		sel, err := selectModelVariant("microsoft/resnet-50", variants, "")
		require.NoError(t, err)
		assert.Equal(t, "safetensors", sel.kind)
		assert.Equal(t, "f32", sel.dtype)

		// Explicit f16 fails cleanly.
		_, err = selectModelVariant("microsoft/resnet-50", variants, "f16")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "f32")
	})

	t.Run("google/vit-base-patch16-224 (SafeTensors only, omitted torch_dtype)", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, dir, "config.json", `{
			"model_type": "vit",
			"image_size": 224,
			"patch_size": 16,
			"hidden_size": 768,
			"num_hidden_layers": 12,
			"num_attention_heads": 12,
			"num_labels": 1000
		}`)
		writeTestFile(t, dir, "model.safetensors", "dummy-weights")

		repo := hub.NewLocal(dir)
		variants, err := discoverModelVariants(repo)
		require.NoError(t, err)
		require.Len(t, variants, 1)
		assert.Equal(t, "f32", variants[0].dtype)
		assert.Equal(t, "safetensors", variants[0].kind)
		assert.Equal(t, "vit", variants[0].detail)

		sel, err := selectModelVariant("google/vit-base-patch16-224", variants, "")
		require.NoError(t, err)
		assert.Equal(t, "f32", sel.dtype)
	})

	t.Run("bwbrook/tasmania-mewc-hgnetv2-b4 (unsupported SafeTensors + f32 & f16 ONNX)", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, dir, "config.json", `{
			"name": "rfkd_hgnetv2_b4_s1",
			"backbone": "hgnetv2_b4.ssld_stage2_ft_in1k",
			"img_size": 288
		}`)
		writeTestFile(t, dir, "model.safetensors", "unsupported-timm-weights")
		writeTestFile(t, dir, "model.onnx", "onnx-f32")
		writeTestFile(t, dir, "model_fp16.onnx", "onnx-f16")

		repo := hub.NewLocal(dir)
		variants, err := discoverModelVariants(repo)
		require.NoError(t, err)
		require.Len(t, variants, 2)
		assert.Equal(t, "f32", variants[0].dtype)
		assert.Equal(t, "model.onnx", variants[0].file)
		assert.Equal(t, "f16", variants[1].dtype)
		assert.Equal(t, "model_fp16.onnx", variants[1].file)

		// Empty -dtype must error and list both f32 and f16.
		_, err = selectModelVariant("bwbrook/tasmania-mewc-hgnetv2-b4", variants, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "model.onnx")
		assert.Contains(t, err.Error(), "model_fp16.onnx")

		selF16, err := selectModelVariant("bwbrook/tasmania-mewc-hgnetv2-b4", variants, "f16")
		require.NoError(t, err)
		assert.Equal(t, "model_fp16.onnx", selF16.file)

		selF32, err := selectModelVariant("bwbrook/tasmania-mewc-hgnetv2-b4", variants, "fp32")
		require.NoError(t, err)
		assert.Equal(t, "model.onnx", selF32.file)
	})

	t.Run("external ONNX data sidecar size aggregation", func(t *testing.T) {
		dir := t.TempDir()
		writeTestFile(t, dir, "onnx/model.onnx", "1234")
		writeTestFile(t, dir, "onnx/model.onnx_data", "1234567890")
		writeTestFile(t, dir, "onnx/model_fp16.onnx", "12")
		writeTestFile(t, dir, "onnx/model_fp16.onnx.data", "12345")

		repo := hub.NewLocal(dir)
		variants, err := discoverModelVariants(repo)
		require.NoError(t, err)
		require.Len(t, variants, 2)
		assert.Equal(t, int64(14), variants[0].size)
		assert.Equal(t, int64(7), variants[1].size)
	})

	t.Run("both explicit q8 and quantized ONNX files stay distinct", func(t *testing.T) {
		variants := parseONNXVariants([]onnxFileEntry{
			{name: "onnx/model.onnx"},
			{name: "onnx/model_q8.onnx"},
			{name: "onnx/model_quantized.onnx"},
		})
		require.Len(t, variants, 3)

		selQ8, err := selectModelVariant("example/repo", variants, "q8")
		require.NoError(t, err)
		assert.Equal(t, "onnx/model_q8.onnx", selQ8.file)

		selQuant, err := selectModelVariant("example/repo", variants, "quantized")
		require.NoError(t, err)
		assert.Equal(t, "onnx/model_quantized.onnx", selQuant.file)
	})
}

func TestResolveRequestedDType(t *testing.T) {
	dt, err := resolveRequestedDType("", "", "")
	require.NoError(t, err)
	assert.Equal(t, "", dt)

	dt, err = resolveRequestedDType("f16", "", "")
	require.NoError(t, err)
	assert.Equal(t, "f16", dt)

	dt, err = resolveRequestedDType("", "fp16", "")
	require.NoError(t, err)
	assert.Equal(t, "fp16", dt)

	// Agreeing aliases are allowed.
	dt, err = resolveRequestedDType("f16", "fp16", "")
	require.NoError(t, err)
	assert.Equal(t, "f16", dt)

	// Conflicting -dtype and :variant fail.
	_, err = resolveRequestedDType("f16", "q4", "")
	require.Error(t, err)

	// -onnx_file combined with -dtype or :variant fails.
	_, err = resolveRequestedDType("f16", "", "onnx/model_fp16.onnx")
	require.Error(t, err)
	_, err = resolveRequestedDType("", "f16", "onnx/model_fp16.onnx")
	require.Error(t, err)
}
