package main

import (
	"testing"

	"github.com/gomlx/go-huggingface/internal/ollamaclient"
)

func TestHasOllamaDraft(t *testing.T) {
	if hasOllamaDraft(nil) {
		t.Fatalf("expected hasOllamaDraft(nil)=false")
	}
	withDraft := &ollamaclient.ShowResponse{
		Modelfile: "# Modelfile\nFROM /blobs/target\nDRAFT /blobs/dflash\nTEMPLATE {{ .Prompt }}\n",
	}
	if !hasOllamaDraft(withDraft) {
		t.Fatalf("expected hasOllamaDraft=true for Modelfile with DRAFT line")
	}
	withLower := &ollamaclient.ShowResponse{
		Modelfile: "from /blobs/target\n  draft /blobs/dflash\n",
	}
	if !hasOllamaDraft(withLower) {
		t.Fatalf("expected hasOllamaDraft=true for lowercase indented draft line")
	}
	withMLXTensors := &ollamaclient.ShowResponse{
		Modelfile: "FROM muse-glimmer-1.5:30b-nvfp4\n",
		Tensors: []ollamaclient.ShowTensor{
			{Name: "model.embed_tokens.weight"},
			{Name: "draft.fc.weight"},
		},
	}
	if !hasOllamaDraft(withMLXTensors) {
		t.Fatalf("expected hasOllamaDraft=true when verbose tensors include draft.* (mlx)")
	}
	withoutDraft := &ollamaclient.ShowResponse{
		Modelfile: "# Modelfile\nFROM /blobs/target\nPARAMETER temperature 1\n",
		Tensors: []ollamaclient.ShowTensor{
			{Name: "model.embed_tokens.weight"},
		},
	}
	if hasOllamaDraft(withoutDraft) {
		t.Fatalf("expected hasOllamaDraft=false when neither DRAFT line nor draft.* tensors exist")
	}
}

func TestParseOllamaDraftNumPredict(t *testing.T) {
	params := "top_k 64\ndraft_num_predict 7\ntemperature 1\n"
	n, ok := parseOllamaDraftNumPredict(params)
	if !ok || n != 7 {
		t.Fatalf("got (%d, %v), want (7, true)", n, ok)
	}
	if _, ok := parseOllamaDraftNumPredict("top_k 64\ntemperature 1\n"); ok {
		t.Fatalf("expected ok=false when draft_num_predict is absent")
	}
}

func TestResolveOllamaDraftBlock(t *testing.T) {
	// No draft layer -> disabled.
	if b, dnp := resolveOllamaDraftBlock(false, "llamacpp", "", 0, "#auto"); b != 0 || dnp != nil {
		t.Fatalf("no draft: got (%d, %v), want (0, nil)", b, dnp)
	}
	// Default llamacpp with DRAFT -> block=5, draft_num_predict=4.
	if b, dnp := resolveOllamaDraftBlock(true, "llamacpp", "top_k 64", 0, "#auto"); b != 5 || dnp == nil || *dnp != 4 {
		t.Fatalf("default llamacpp: got (%d, %v), want (5, 4)", b, dnp)
	}
	// Modelfile explicit draft_num_predict 7 -> block=8, draft_num_predict=7.
	if b, dnp := resolveOllamaDraftBlock(true, "llamacpp", "draft_num_predict 7", 0, "#auto"); b != 8 || dnp == nil || *dnp != 7 {
		t.Fatalf("modelfile dnp=7: got (%d, %v), want (8, 7)", b, dnp)
	}
	// CLI -draft_block=16 overrides default -> block=16, draft_num_predict=15.
	if b, dnp := resolveOllamaDraftBlock(true, "llamacpp", "", 16, "#auto"); b != 16 || dnp == nil || *dnp != 15 {
		t.Fatalf("cli block=16: got (%d, %v), want (16, 15)", b, dnp)
	}
	// CLI -draft_block=1 or -draft=none disables drafting -> block=0, draft_num_predict=0.
	if b, dnp := resolveOllamaDraftBlock(true, "llamacpp", "", 1, "#auto"); b != 0 || dnp == nil || *dnp != 0 {
		t.Fatalf("cli block=1: got (%d, %v), want (0, 0)", b, dnp)
	}
	if b, dnp := resolveOllamaDraftBlock(true, "llamacpp", "", 0, "none"); b != 0 || dnp == nil || *dnp != 0 {
		t.Fatalf("cli draft=none: got (%d, %v), want (0, 0)", b, dnp)
	}
	// Default mlx runner -> block=8, draft_num_predict=nil.
	if b, dnp := resolveOllamaDraftBlock(true, "mlx", "", 0, "#auto"); b != 8 || dnp != nil {
		t.Fatalf("default mlx: got (%d, %v), want (8, nil)", b, dnp)
	}
}

func TestResolveDraftBlockSize(t *testing.T) {
	if got := resolveDraftBlockSize(8, 5, 16); got != 8 {
		t.Fatalf("CLI override should win: got %d, want 8", got)
	}
	if got := resolveDraftBlockSize(0, 5, 16); got != 5 {
		t.Fatalf("teacher draft_block should override model default: got %d, want 5", got)
	}
	if got := resolveDraftBlockSize(0, 0, 16); got != 16 {
		t.Fatalf("model default should be used when CLI and teacher are unset: got %d, want 16", got)
	}
}

func TestSavedBaselinesDraftBlock(t *testing.T) {
	for _, path := range []string{
		"saved/ollama-gpu-muse-glimmer-1.5-30b-Q4_K-dolly-raw.json",
		"saved/ollama-gpu-muse-glimmer-1.5-30b-Q4_K-swebench-raw.json",
	} {
		sb, err := loadBenchmark(path)
		if err != nil {
			t.Fatalf("loadBenchmark(%q): %v", path, err)
		}
		if sb.Flags.DraftBlock != 5 {
			t.Fatalf("%q: got draft_block=%d, want 5", path, sb.Flags.DraftBlock)
		}
	}
	sbNoDraft, err := loadBenchmark("saved/ollama-gpu-muse-glimmer-1.5-30b-Q4_K-dolly-raw-nodraft.json")
	if err != nil {
		t.Fatalf("loadBenchmark(nodraft): %v", err)
	}
	if sbNoDraft.Flags.DraftBlock != 0 {
		t.Fatalf("nodraft baseline: got draft_block=%d, want 0", sbNoDraft.Flags.DraftBlock)
	}
}
