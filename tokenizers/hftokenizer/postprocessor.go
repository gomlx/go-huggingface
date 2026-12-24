package hftokenizer

import (
	"slices"
	"unicode"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers/api"
)

// applyPostProcessor applies the post_processor to trim offsets and/or add special tokens
// (e.g., [CLS] prefix and [SEP] suffix for BERT-style models, or ByteLevel/Roberta offset trimming).
// This matches HuggingFace's PostProcessor::process(encoding, add_special_tokens) behavior:
// offset trimming (e.g. RobertaProcessing and ByteLevel) runs even when addSpecialTokens is false.
//
// Supported types: TemplateProcessing, BertProcessing, RobertaProcessing, ByteLevel, Sequence.
// As a fallback when addSpecialTokens is true, this also injects configured bos/eos tokens
// from tokenizer_config.json.
func (t *Tokenizer) applyPostProcessor(ids []int, spans []api.TokenSpan, addSpecialTokens bool) ([]int, []api.TokenSpan, []int) {
	outIDs := ids
	outSpans := spans
	var outSpecial []int

	if pp := t.tokenizer.PostProcessor; pp != nil {
		outIDs, outSpans, outSpecial = t.applySinglePostProcessor(pp, outIDs, outSpans, outSpecial, addSpecialTokens)
	}

	// Prepare outSpecial mask if it hasn't been instantiated
	if outSpecial == nil && len(outIDs) > 0 {
		outSpecial = make([]int, len(outIDs))
	}

	if addSpecialTokens && t.config != nil {
		if t.config.AddBosToken && t.bosID >= 0 {
			if len(outIDs) == 0 || outIDs[0] != t.bosID {
				outIDs = append([]int{t.bosID}, outIDs...)
				outSpans = append([]api.TokenSpan{{Start: -1, End: -1}}, outSpans...)
				outSpecial = append([]int{1}, outSpecial...)
			}
		}
		if t.config.AddEosToken && t.eosID >= 0 {
			if len(outIDs) == 0 || outIDs[len(outIDs)-1] != t.eosID {
				outIDs = append(outIDs, t.eosID)
				outSpans = append(outSpans, api.TokenSpan{Start: -1, End: -1})
				outSpecial = append(outSpecial, 1)
			}
		}
	}

	return outIDs, outSpans, outSpecial
}

func (t *Tokenizer) applySinglePostProcessor(pp *PostProcessor, ids []int, spans []api.TokenSpan, specialMask []int, addSpecialTokens bool) ([]int, []api.TokenSpan, []int) {
	switch pp.Type {
	case "TemplateProcessing":
		if !addSpecialTokens {
			return ids, spans, specialMask
		}
		return t.applyTemplateProcessing(pp, ids, spans, specialMask)
	case "BertProcessing":
		if !addSpecialTokens {
			return ids, spans, specialMask
		}
		return t.applyBertProcessing(pp, ids, spans, specialMask)
	case "RobertaProcessing":
		if pp.TrimOffsets == nil || *pp.TrimOffsets {
			addPrefixSpace := pp.AddPrefixSpace == nil || *pp.AddPrefixSpace
			spans = t.trimByteLevelOffsets(ids, spans, addPrefixSpace)
		}
		if !addSpecialTokens {
			return ids, spans, specialMask
		}
		return t.applyBertProcessing(pp, ids, spans, specialMask)
	case "ByteLevel":
		if pp.TrimOffsets == nil || *pp.TrimOffsets {
			addPrefixSpace := pp.AddPrefixSpace == nil || *pp.AddPrefixSpace
			spans = t.trimByteLevelOffsets(ids, spans, addPrefixSpace)
		}
		return ids, spans, specialMask
	case "Sequence":
		outIDs, outSpans, outSpecial := ids, spans, specialMask
		for i := range pp.Processors {
			outIDs, outSpans, outSpecial = t.applySinglePostProcessor(&pp.Processors[i], outIDs, outSpans, outSpecial, addSpecialTokens)
		}
		return outIDs, outSpans, outSpecial
	default:
		return ids, spans, specialMask
	}
}

// trimsOffsets reports whether pp excludes whitespace from the spans of tokens.
func (pp *PostProcessor) trimsOffsets() bool {
	if pp == nil {
		return false
	}
	switch pp.Type {
	case "RobertaProcessing", "ByteLevel":
		return pp.TrimOffsets == nil || *pp.TrimOffsets
	case "Sequence":
		return slices.ContainsFunc(pp.Processors, func(child PostProcessor) bool { return child.trimsOffsets() })
	default:
		return false
	}
}

// trimByteLevelOffsets trims leading and trailing spaces from ByteLevel token spans,
// matching HuggingFace tokenizers' byte_level::process_offsets.
func (t *Tokenizer) trimByteLevelOffsets(ids []int, spans []api.TokenSpan, addPrefixSpace bool) []api.TokenSpan {
	if len(spans) == 0 {
		return spans
	}
	byteLevelSpace := byteToUnicode[' ']
	trimmed := make([]api.TokenSpan, len(spans))
	copy(trimmed, spans)

	for i := 0; i < len(ids) && i < len(trimmed); i++ {
		span := trimmed[i]
		if span.Start < 0 || span.End < 0 {
			continue
		}
		tok := t.idToToken[ids[i]]
		if tok == "" {
			continue
		}

		leadingCount := 0
		leadingBytes := 0
		for _, r := range tok {
			if r == byteLevelSpace {
				leadingCount++
				leadingBytes++
			} else if unicode.IsSpace(r) {
				leadingCount++
				leadingBytes += utf8.RuneLen(r)
			} else {
				break
			}
		}

		trailingBytes := 0
		for rest := tok; len(rest) > 0; {
			r, size := utf8.DecodeLastRuneInString(rest)
			if r == byteLevelSpace {
				trailingBytes++
			} else if unicode.IsSpace(r) {
				trailingBytes += utf8.RuneLen(r)
			} else {
				break
			}
			rest = rest[:len(rest)-size]
		}

		if leadingBytes > 0 {
			isFirst := i == 0 || span.Start == 0
			if isFirst && addPrefixSpace && leadingCount == 1 {
				// Do not strip the single synthetic leading space added by add_prefix_space.
				leadingBytes = 0
			}
			span.Start = min(span.Start+leadingBytes, span.End)
		}
		if trailingBytes > 0 && span.End >= trailingBytes {
			span.End = max(span.End-trailingBytes, span.Start)
		}
		trimmed[i] = span
	}

	return trimmed
}

// applyTemplateProcessing handles TemplateProcessing post-processors.
func (t *Tokenizer) applyTemplateProcessing(pp *PostProcessor, ids []int, spans []api.TokenSpan, specialMask []int) ([]int, []api.TokenSpan, []int) {
	if len(pp.Single) == 0 {
		return ids, spans, specialMask
	}

	var outIDs []int
	var outSpans []api.TokenSpan
	var outSpecial []int

	for _, item := range pp.Single {
		if item.SpecialToken != nil {
			st, ok := pp.SpecialTokens[item.SpecialToken.ID]
			if ok && len(st.IDs) > 0 {
				outIDs = append(outIDs, st.IDs...)
				for range st.IDs {
					outSpans = append(outSpans, api.TokenSpan{Start: -1, End: -1})
					outSpecial = append(outSpecial, 1)
				}
			}
		} else if item.Sequence != nil {
			outIDs = append(outIDs, ids...)
			outSpans = append(outSpans, spans...)
			if len(specialMask) == len(ids) {
				outSpecial = append(outSpecial, specialMask...)
			} else {
				for range ids {
					outSpecial = append(outSpecial, 0)
				}
			}
		}
	}

	return outIDs, outSpans, outSpecial
}

// applyBertProcessing handles BertProcessing and RobertaProcessing post-processors.
// Format: {"type": "BertProcessing", "sep": ["[SEP]", 102], "cls": ["[CLS]", 101]}
func (t *Tokenizer) applyBertProcessing(pp *PostProcessor, ids []int, spans []api.TokenSpan, specialMask []int) (outIDs []int, outSpans []api.TokenSpan, outSpecialMask []int) {
	clsID, hasCLS := parseTokenIDTuple(pp.Cls)
	sepID, hasSEP := parseTokenIDTuple(pp.Sep)

	if !hasCLS && !hasSEP {
		return ids, spans, specialMask
	}

	syntheticSpan := api.TokenSpan{Start: -1, End: -1}

	outIDs = make([]int, 0, len(ids)+2)
	outSpans = make([]api.TokenSpan, 0, len(ids)+2)
	outSpecialMask = make([]int, 0, len(ids)+2)

	if hasCLS {
		outIDs = append(outIDs, clsID)
		outSpans = append(outSpans, syntheticSpan)
		outSpecialMask = append(outSpecialMask, 1)
	}
	outIDs = append(outIDs, ids...)
	outSpans = append(outSpans, spans...)
	if len(specialMask) == len(ids) {
		outSpecialMask = append(outSpecialMask, specialMask...)
	} else {
		for range ids {
			outSpecialMask = append(outSpecialMask, 0)
		}
	}
	if hasSEP {
		outIDs = append(outIDs, sepID)
		outSpans = append(outSpans, syntheticSpan)
		outSpecialMask = append(outSpecialMask, 1)
	}

	return outIDs, outSpans, outSpecialMask
}
