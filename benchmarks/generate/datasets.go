package main

import (
	"fmt"
	"iter"
	"strings"

	"github.com/gomlx/go-huggingface/datasets"
	"github.com/gomlx/go-huggingface/datasets/dolly"
	"github.com/gomlx/go-huggingface/datasets/swebench"
)

const (
	datasetDolly    = "dolly"
	datasetSWEBench = "swebench"
)

// promptExample is a normalized dataset record used across all supported datasets in benchmarks/generate.
type promptExample struct {
	Category       string
	Instruction    string
	ContextLabel   string
	Context        string
	ReferenceLabel string
	Reference      string
	Prompt         string
}

func normalizeDatasetName(name string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", datasetDolly:
		return datasetDolly, nil
	case datasetSWEBench:
		return datasetSWEBench, nil
	default:
		return "", fmt.Errorf("unknown -dataset %q: supported values are %q and %q", name, datasetDolly, datasetSWEBench)
	}
}

func iterDatasetExamples(datasetName string) (iter.Seq2[promptExample, error], error) {
	normalized, err := normalizeDatasetName(datasetName)
	if err != nil {
		return nil, err
	}
	switch normalized {
	case datasetDolly:
		ds := datasets.New(dolly.ID)
		return func(yield func(promptExample, error) bool) {
			for record, err := range datasets.IterParquetFromDataset[dolly.Record](ds, dolly.Config, dolly.TrainSplit) {
				if err != nil {
					yield(promptExample{}, err)
					return
				}
				instr := strings.TrimSpace(record.Instruction)
				ctx := strings.TrimSpace(record.Context)
				var sb strings.Builder
				sb.WriteString(instr)
				if ctx != "" {
					sb.WriteString("\n\nContext:\n")
					sb.WriteString(ctx)
				}
				ex := promptExample{
					Category:       record.Category,
					Instruction:    instr,
					ContextLabel:   "Context",
					Context:        ctx,
					ReferenceLabel: "Reference Response",
					Reference:      strings.TrimSpace(record.Response),
					Prompt:         sb.String(),
				}
				if !yield(ex, nil) {
					return
				}
			}
		}, nil

	case datasetSWEBench:
		ds := datasets.New(swebench.ID)
		return func(yield func(promptExample, error) bool) {
			for record, err := range datasets.IterParquetFromDataset[swebench.Record](ds, swebench.Config, swebench.TestSplit) {
				if err != nil {
					yield(promptExample{}, err)
					return
				}
				problem := strings.TrimSpace(record.ProblemStatement)
				hints := strings.TrimSpace(record.HintsText)
				var sb strings.Builder
				fmt.Fprintf(&sb, "Resolve the following GitHub issue in repository `%s` (instance `%s`", record.Repo, record.InstanceID)
				if record.Version != "" {
					fmt.Fprintf(&sb, ", version `%s`", record.Version)
				}
				sb.WriteString("). Provide an explanation and a unified diff patch.\n\n## Problem Statement\n")
				sb.WriteString(problem)
				if hints != "" {
					sb.WriteString("\n\n## Hints / Discussion\n")
					sb.WriteString(hints)
				}
				category := record.InstanceID
				if record.Repo != "" {
					category = fmt.Sprintf("%s | %s", record.Repo, record.InstanceID)
				}
				if record.Difficulty != "" {
					category = fmt.Sprintf("%s (%s)", category, record.Difficulty)
				}
				ex := promptExample{
					Category:       category,
					Instruction:    problem,
					ContextLabel:   "Hints / Discussion",
					Context:        hints,
					ReferenceLabel: "Reference Patch",
					Reference:      strings.TrimSpace(record.Patch),
					Prompt:         sb.String(),
				}
				if !yield(ex, nil) {
					return
				}
			}
		}, nil

	default:
		return nil, fmt.Errorf("unknown -dataset %q", datasetName)
	}
}
