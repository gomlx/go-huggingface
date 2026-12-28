package main

import (
	"fmt"
	"time"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/compute/support"
	. "github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	mltransformer "github.com/gomlx/gomlx/ml/zoo/transformer"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
)

func (r *generatorRunner) newDraftPromptExec(useDynamic bool) (*model.Exec, error) {
	exec, err := model.NewExec(r.backend, r.store, func(scope *model.Scope, inputs []*Node) []*Node {
		tokens := inputs[0]
		var seqLenNode *Node
		var cacheInputs []*Node
		if useDynamic {
			cacheInputs = inputs[1:]
		} else {
			seqLenNode = inputs[1]
			cacheInputs = inputs[2:]
		}
		cache := r.kvCacheConfig.DeserializeNodes(cacheInputs)
		g := tokens.Graph()
		positionNode := Const(g, int32(0))
		promptCaptureLayers := r.draftTargetLayers
		if ld, ok := r.drafter.(*mltransformer.LoopDrafter); ok && len(promptCaptureLayers) == 0 && ld.InputCaptureLayer() >= 0 {
			promptCaptureLayers = []int{ld.InputCaptureLayer()}
		}
		logits, capturedHidden, updatedCache := r.hfModel.ForwardWithHiddenStates(
			scope, tokens, positionNode, seqLenNode, nil, cache, promptCaptureLayers, true,
		)
		serializedUpdatedCache, err := r.kvCacheConfig.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		var lastLogits *Node
		if logits.Shape().Dimensions[1] == shapes.DynamicDim {
			seqLen := DimensionSize(logits, 1)
			lastIdx := SubScalar(seqLen, 1)
			if logits.Shape().Dimensions[0] == 1 {
				flat := DynamicReshape(logits, DimensionSpecFor(logits, 1), StaticDim(logits.Shape().Dimensions[2]))
				lastLogits = ExpandDims(Gather(flat, lastIdx), 0)
			} else {
				transposed := Transpose(logits, 0, 1)
				lastLogits = Gather(transposed, lastIdx)
			}
		} else {
			lastLogits = Slice(logits, AxisRange(), AxisElem(-1), AxisRange())
			lastLogits = Squeeze(lastLogits, 1)
		}
		if r.draftSlidingWindow > 0 && capturedHidden != nil && capturedHidden.Shape().Dimensions[1] != shapes.DynamicDim && capturedHidden.Shape().Dimensions[1] > r.draftSlidingWindow+r.drafter.BlockSize() {
			// Only keep the tail within the draft model's sliding window (older tokens are masked out;
			// prompts > SlidingWindow+BlockSize are never right-padded so the last SlidingWindow rows are exact).
			seqLen := capturedHidden.Shape().Dimensions[1]
			capturedHidden = Slice(capturedHidden, AxisRange(), AxisRange(seqLen-r.draftSlidingWindow, seqLen), AxisRange())
		}
		nextToken := sample.SampleWithStrategy(scope, lastLogits, sample.StrategyGreedy, 0, 0, 0)
		if capturedHidden != nil {
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = nextToken
			res[1] = capturedHidden
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = nextToken
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create draft prompt exec: %w", err)
	}
	if *flagDonateStore {
		exec.DonateStore()
	}
	if useDynamic {
		exec.WithDynamicAxes([]string{"", "seq_len"})
	} else {
		exec.SetMaxCache(-1)
	}
	return exec, nil
}

func (r *generatorRunner) getDraftPromptExec(useDynamic bool) (*model.Exec, error) {
	if useDynamic && r.draftPromptExecDynamic != nil {
		return r.draftPromptExecDynamic, nil
	}
	if !useDynamic && r.draftPromptExec != nil {
		return r.draftPromptExec, nil
	}
	exec, err := r.newDraftPromptExec(useDynamic)
	if err != nil {
		return nil, err
	}
	if useDynamic {
		r.draftPromptExecDynamic = exec
		return r.draftPromptExecDynamic, nil
	}
	r.draftPromptExec = exec
	return r.draftPromptExec, nil
}

// verifyBlockBucket rounds a variable-length speculative candidate block up to an even
// bucket size (2, 4, 6, ..., maxBlock) so dynamic-confidence rounds avoid padding short
// blocks to maxBlock while keeping the compiled Verify executable cache tiny (<= 4 entries).
func verifyBlockBucket(actualBlock, maxBlock int) int {
	if actualBlock >= maxBlock || maxBlock <= 2 {
		return maxBlock
	}
	bucket := (actualBlock + 1) &^ 1
	if bucket < 2 {
		bucket = 2
	}
	if bucket > maxBlock {
		bucket = maxBlock
	}
	return bucket
}

func (r *generatorRunner) getDraftVerifyExec() (*model.Exec, error) {
	if r.draftVerifyExec != nil {
		return r.draftVerifyExec, nil
	}
	hasLinear := r.kvCacheConfig.HasLinearLayers()
	exec, err := model.NewExec(r.backend, r.store, func(scope *model.Scope, inputs []*Node) []*Node {
		blockTokens := inputs[0]  // [1, blockSize]
		positionNode := inputs[1] // scalar Int32
		var commitIdxNode *Node
		var cacheInputs []*Node
		if hasLinear {
			commitIdxNode = inputs[2] // scalar Int32 in [0, blockSize-1]
			cacheInputs = inputs[3:]
		} else {
			cacheInputs = inputs[2:]
		}
		cache := r.kvCacheConfig.DeserializeNodes(cacheInputs)
		logits, capturedHidden, updatedCache := r.hfModel.ForwardSpeculative(
			scope, blockTokens, positionNode, nil, nil, cache, commitIdxNode, r.draftTargetLayers, false,
		)
		// Compute greedy ArgMax on-device so only [1, blockSize] Int32 (64 bytes for block=16)
		// is transferred back to host instead of [1, blockSize, vocabSize] Float32 (~13 MB).
		predTokens := ArgMax(logits, -1, dtypes.Int32) // [1, blockSize]
		serializedUpdatedCache, err := r.kvCacheConfig.SerializeNodes(updatedCache)
		if err != nil {
			panic(err)
		}
		if capturedHidden != nil {
			res := make([]*Node, 2+len(serializedUpdatedCache))
			res[0] = predTokens
			res[1] = capturedHidden
			copy(res[2:], serializedUpdatedCache)
			return res
		}
		res := make([]*Node, 1+len(serializedUpdatedCache))
		res[0] = predTokens
		copy(res[1:], serializedUpdatedCache)
		return res
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create draft verify exec: %w", err)
	}
	if *flagDonateStore {
		exec.DonateStore()
	}
	r.draftVerifyExec = exec
	return r.draftVerifyExec, nil
}

// generateWithDraft runs KV-cached prefill (capturing intermediate target hidden states) followed
// by DFlash / DFlash2 speculative block drafting and parallel target verification.
//
// When ref != nil (teacher-forced mode), every accepted token is checked against ref.tokenIDs;
// if a mismatch occurs at offset k within a verified block, the committed prefix is truncated to
// k+1 tokens (exact match with ref up to that point) and the next anchor is forced to ref[step],
// preserving exact teacher-forced KV cache and hidden state trajectories while measuring true
// speculative verification throughput.
func (r *generatorRunner) generateWithDraft(record promptExample, maxPromptTokens, maxGenTokens int, ref *teacherRef) (genResult, error) {
	promptIDs := r.encodePrompt(record, maxPromptTokens)
	promptLen := len(promptIDs)
	blockSize := r.drafter.BlockSize()
	maxTotalLen := maxPromptTokens + maxGenTokens + blockSize

	initSeqLen := promptLen + maxGenTokens + blockSize
	if maxTotalLen > initSeqLen && maxTotalLen <= 4096 {
		initSeqLen = maxTotalLen
	} else {
		initSeqLen = min(support.TwoBitBucketLen(initSeqLen), maxTotalLen)
	}

	r.drafter.Reset()
	tokenDrafter, isTokenDrafter := r.drafter.(draft.TokenDrafter)
	loopDrafter, isLoopDrafter := r.drafter.(*mltransformer.LoopDrafter)
	hasLinear := r.kvCacheConfig.HasLinearLayers()
	hasHidden := len(r.draftTargetLayers) > 0
	shareLoopInputPrefill := isLoopDrafter && !hasHidden && loopDrafter.InputCaptureLayer() >= 0
	hasPromptHidden := hasHidden || shareLoopInputPrefill
	if isLoopDrafter {
		loopDrafter.WithInitSeqLen(initSeqLen)
	}

	var kvCacheTensors kvcache.KVCacheTensors
	var pendingHidden *tensors.Tensor
	defer func() {
		if pendingHidden != nil {
			pendingHidden.FinalizeAll()
		}
		for _, ct := range kvCacheTensors {
			if ct != nil {
				ct.FinalizeAll()
			}
		}
	}()

	kvCacheTensors = r.kvCacheConfig.InitializeTensors(1, r.numKVHeads, r.headDim, r.dtype, initSeqLen)
	kvSerialized, err := r.kvCacheConfig.SerializeTensors(kvCacheTensors)
	if err != nil {
		return genResult{}, err
	}
	minCacheCap := initSeqLen
	for _, scopePath := range r.kvCacheConfig.OrderedScopes {
		lt := r.kvCacheConfig.GetLayerType(scopePath)
		if lt == attention.LinearLayer {
			continue
		}
		if capLen := r.kvCacheConfig.CacheSeqLen(lt, initSeqLen); capLen < minCacheCap {
			minCacheCap = capLen
		}
	}
	slidingWindow := r.hfModel.Config.SlidingWindow
	localCapExceedsWindow := slidingWindow > 0 && r.kvCacheConfig.CacheSeqLen(attention.LocalLayer, initSeqLen) > slidingWindow
	useDynamicPrompt := r.backend.Capabilities().HasDynamicShapes() && promptLen <= minCacheCap && !localCapExceedsWindow

	bucketLen := promptLen
	if !useDynamicPrompt && promptLen <= minCacheCap {
		bucketLen = min(support.TwoBitBucketLen(promptLen), minCacheCap)
	}

	// Long static prompts (> minCacheCap) have unique shapes and large workspaces; compile an
	// ephemeral executor and release its graph workspace immediately after prefill so VRAM does
	// not accumulate across examples.
	ephemeralStaticPrompt := !useDynamicPrompt && promptLen > minCacheCap
	var promptExec *model.Exec
	if ephemeralStaticPrompt {
		promptExec, err = r.newDraftPromptExec(false)
		if err != nil {
			return genResult{}, err
		}
		defer func() {
			// Detach shared store before finalizing so donated backend constants remain live.
			promptExec.SetStore(nil)
			promptExec.Finalize()
		}()
	} else {
		promptExec, err = r.getDraftPromptExec(useDynamicPrompt)
		if err != nil {
			return genResult{}, err
		}
	}

	promptInt32 := make([]int32, bucketLen)
	for i, id := range promptIDs {
		promptInt32[i] = int32(id)
	}
	for i := promptLen; i < bucketLen; i++ {
		promptInt32[i] = int32(r.padTokenID)
	}
	promptTensor := tensors.FromFlatDataAndDimensions(promptInt32, 1, bucketLen)

	var seqLenTensor *tensors.Tensor
	var promptShapes []shapes.Shape
	var promptTag string
	if useDynamicPrompt {
		promptTag = "draft_prompt_dyn"
		promptShapes = make([]shapes.Shape, 1+len(kvSerialized))
		promptShapes[0] = promptTensor.Shape()
		for i, ct := range kvSerialized {
			promptShapes[i+1] = ct.Shape()
		}
	} else {
		promptTag = "draft_prompt"
		seqLenTensor = tensors.FromValue(int32(promptLen))
		promptShapes = make([]shapes.Shape, 2+len(kvSerialized))
		promptShapes[0] = promptTensor.Shape()
		promptShapes[1] = seqLenTensor.Shape()
		for i, ct := range kvSerialized {
			promptShapes[i+2] = ct.Shape()
		}
	}

	var compileTime time.Duration
	var compileCount int
	if ephemeralStaticPrompt {
		cStart := time.Now()
		if _, err := promptExec.Compile(promptShapes...); err != nil {
			promptTensor.FinalizeAll()
			if seqLenTensor != nil {
				seqLenTensor.FinalizeAll()
			}
			return genResult{}, fmt.Errorf("draft prompt compile failed: %w", err)
		}
		compileTime += time.Since(cStart)
		compileCount++
	} else if compiled, dur, err := r.ensureCompiled(promptExec, promptTag, useDynamicPrompt, promptShapes); err != nil {
		promptTensor.FinalizeAll()
		if seqLenTensor != nil {
			seqLenTensor.FinalizeAll()
		}
		return genResult{}, fmt.Errorf("draft prompt compile failed: %w", err)
	} else if compiled {
		compileTime += dur
		compileCount++
	}

	if isLoopDrafter {
		useSharedInput := shareLoopInputPrefill && bucketLen == promptLen
		if useSharedInput {
			prefillKey := fmt.Sprintf("loop_draft_prefill_shared:%v:%d", r.backend.Capabilities().HasDynamicShapes(), initSeqLen)
			if !r.backend.Capabilities().HasDynamicShapes() {
				prefillKey = fmt.Sprintf("loop_draft_prefill_shared:%d:%d", promptLen, initSeqLen)
			}
			if !r.compiledShapes[prefillKey] {
				cStart := time.Now()
				if err := loopDrafter.CompilePrefillFromInputH(r.backend, promptLen, kvCacheTensors, initSeqLen); err != nil {
					promptTensor.FinalizeAll()
					if seqLenTensor != nil {
						seqLenTensor.FinalizeAll()
					}
					return genResult{}, fmt.Errorf("loop_draft shared prefill compile failed: %w", err)
				}
				r.compiledShapes[prefillKey] = true
				compileTime += time.Since(cStart)
				compileCount++
			}
		} else {
			prefillKey := fmt.Sprintf("loop_draft_prefill:%v:%d", r.backend.Capabilities().HasDynamicShapes(), initSeqLen)
			if !r.backend.Capabilities().HasDynamicShapes() {
				prefillKey = fmt.Sprintf("loop_draft_prefill:%d:%d", promptLen, initSeqLen)
			}
			if !r.compiledShapes[prefillKey] {
				cStart := time.Now()
				if err := loopDrafter.CompilePrefill(r.backend, promptLen, initSeqLen); err != nil {
					promptTensor.FinalizeAll()
					if seqLenTensor != nil {
						seqLenTensor.FinalizeAll()
					}
					return genResult{}, fmt.Errorf("loop_draft prefill compile failed: %w", err)
				}
				r.compiledShapes[prefillKey] = true
				compileTime += time.Since(cStart)
				compileCount++
			}
		}
		stepKey := fmt.Sprintf("loop_draft_step:%d", initSeqLen)
		if !r.compiledShapes[stepKey] {
			cStart := time.Now()
			if err := loopDrafter.CompileStep(r.backend, initSeqLen); err != nil {
				promptTensor.FinalizeAll()
				if seqLenTensor != nil {
					seqLenTensor.FinalizeAll()
				}
				return genResult{}, fmt.Errorf("loop_draft step compile failed: %w", err)
			}
			r.compiledShapes[stepKey] = true
			compileTime += time.Since(cStart)
			compileCount++
		}
	}

	var promptInputs []any
	if useDynamicPrompt {
		promptInputs = make([]any, 1+len(kvSerialized))
		promptInputs[0] = promptTensor
	} else {
		promptInputs = make([]any, 2+len(kvSerialized))
		promptInputs[0] = promptTensor
		promptInputs[1] = seqLenTensor
	}
	kvOffset := len(promptInputs) - len(kvSerialized)
	for i, ct := range kvSerialized {
		donated, err := DonateTensorBuffer(ct, r.backend, 0)
		if err != nil {
			promptTensor.FinalizeAll()
			if seqLenTensor != nil {
				seqLenTensor.FinalizeAll()
			}
			return genResult{}, err
		}
		promptInputs[kvOffset+i] = donated
	}
	kvCacheTensors = nil

	prefillStart := time.Now()
	outputs, err := promptExec.Call(promptInputs...)
	promptTensor.FinalizeAll()
	if seqLenTensor != nil {
		seqLenTensor.FinalizeAll()
	}
	if err != nil {
		return genResult{}, fmt.Errorf("draft prompt prefill failed: %w", err)
	}

	firstToken := outputs[0]
	var sharedInputH *tensors.Tensor
	if hasPromptHidden {
		if shareLoopInputPrefill {
			sharedInputH = outputs[1]
		} else {
			pendingHidden = outputs[1]
		}
		kvCacheTensors = r.kvCacheConfig.DeserializeTensors(outputs[2:])
	} else {
		kvCacheTensors = r.kvCacheConfig.DeserializeTensors(outputs[1:])
	}

	predicted, err := extractSingleToken(firstToken)
	firstToken.FinalizeAll()
	if err != nil {
		if sharedInputH != nil {
			sharedInputH.FinalizeAll()
		}
		return genResult{}, err
	}

	if shareLoopInputPrefill && sharedInputH != nil && sharedInputH.Shape().Dimensions[1] == promptLen {
		pErr := loopDrafter.PrefillFromInputH(r.backend, sharedInputH, kvCacheTensors)
		sharedInputH.FinalizeAll()
		sharedInputH = nil
		if pErr != nil {
			return genResult{}, fmt.Errorf("draft shared prefill failed: %w", pErr)
		}
	} else {
		if sharedInputH != nil {
			sharedInputH.FinalizeAll()
			sharedInputH = nil
		}
		if isTokenDrafter {
			if err := tokenDrafter.Prefill(r.backend, promptInt32[:promptLen]); err != nil {
				return genResult{}, fmt.Errorf("draft prefill failed: %w", err)
			}
		}
	}

	// If prompt was right-padded to bucketLen > promptLen and exceeds the draft sliding window,
	// trim pendingHidden to [1, promptLen, D] so Propose's long-prompt tail trim keeps real prompt
	// tokens rather than padding. (When bucketLen <= SlidingWindow, dflash.Drafter masks out
	// trailing slots >= promptLen directly on-device without a host copy.)
	if pendingHidden != nil && pendingHidden.Shape().Dimensions[1] > promptLen &&
		r.draftSlidingWindow > 0 && pendingHidden.Shape().Dimensions[1] > r.draftSlidingWindow {
		trimmed, err := sliceHiddenPrefix(pendingHidden, promptLen)
		pendingHidden.FinalizeAll()
		pendingHidden = nil
		if err != nil {
			return genResult{}, err
		}
		pendingHidden = trimmed
	}

	ttft := time.Since(prefillStart)

	totalSteps := maxGenTokens
	if ref != nil {
		totalSteps = len(ref.tokenIDs)
		if ref.expectStop {
			totalSteps++
		}
		if totalSteps == 0 {
			totalSteps = 1
		}
	}

	allGenIDs := make([]int, 0, totalSteps)
	displayIDs := make([]int, 0, totalSteps)
	allGenIDs = append(allGenIDs, predicted)
	if !r.stopTokens[predicted] {
		displayIDs = append(displayIDs, predicted)
	}

	matchedTokens := 0
	firstMismatchStep := -1
	firstMismatchGot := 0
	firstMismatchWant := 0

	checkTeacherStep := func(step, pred int) {
		if ref == nil {
			return
		}
		if step < len(ref.tokenIDs) {
			want := ref.tokenIDs[step]
			if pred == want {
				matchedTokens++
			} else if firstMismatchStep == -1 {
				firstMismatchStep = step
				firstMismatchGot = pred
				firstMismatchWant = want
			}
		} else if ref.expectStop {
			if r.stopTokens[pred] {
				matchedTokens++
			} else if firstMismatchStep == -1 {
				firstMismatchStep = step
				firstMismatchGot = pred
				firstMismatchWant = -1
			}
		}
	}

	checkTeacherStep(0, predicted)
	stoppedOnEOS := r.stopTokens[predicted]

	var anchorToken int32
	var refTokens32 []int32
	if ref != nil {
		refTokens32 = make([]int32, len(ref.tokenIDs))
		for i, id := range ref.tokenIDs {
			refTokens32[i] = int32(id)
		}
		if len(refTokens32) > 0 {
			anchorToken = refTokens32[0]
		} else {
			anchorToken = int32(predicted)
		}
	} else {
		anchorToken = int32(predicted)
	}

	verifyExec, err := r.getDraftVerifyExec()
	if err != nil {
		return genResult{}, err
	}

	seqAxis := 2
	if r.kvCacheConfig.Layout == attention.LayoutBSHD {
		seqAxis = 1
	}

	var decodeTime time.Duration
	var decodeCPUTime time.Duration
	var draftSteps, draftProposed, draftAccepted int
	draftPosAccepted := make([]int, blockSize-1)

	anchorPos := promptLen
	prevCommitIdx := int32(0)
	if ref != nil || !stoppedOnEOS {
		for len(allGenIDs) < totalSteps {
			// Ensure target KV cache has capacity for [anchorPos, anchorPos+blockSize).
			padded, err := r.kvCacheConfig.PadTensors(kvCacheTensors, anchorPos+blockSize)
			if err != nil {
				return genResult{}, err
			}
			for path, oldT := range kvCacheTensors {
				if newT, ok := padded[path]; ok && newT != oldT {
					oldT.FinalizeAll()
				}
			}
			kvCacheTensors = padded

			kvSerialized, err := r.kvCacheConfig.SerializeTensors(kvCacheTensors)
			if err != nil {
				return genResult{}, err
			}

			// 1. Propose candidate block [anchorToken, d_1, ..., d_{B-1}] using drafter.
			proposeStart := time.Now()
			proposeCPUStart := support.CPUTime()
			candidateBlock, _, err := r.drafter.Propose(r.backend, anchorToken, anchorPos, pendingHidden)
			proposeElapsed := time.Since(proposeStart)
			proposeCPUElapsed := support.CPUTime() - proposeCPUStart
			if pendingHidden != nil {
				pendingHidden.FinalizeAll()
				pendingHidden = nil
			}
			if err != nil {
				return genResult{}, fmt.Errorf("draft Propose failed at pos %d: %w", anchorPos, err)
			}

			actualBlock := len(candidateBlock)
			if actualBlock < 2 || actualBlock > blockSize {
				return genResult{}, fmt.Errorf("draft Propose returned block length %d, expected [2, %d]", actualBlock, blockSize)
			}
			verifyLen := blockSize
			if !hasHidden {
				verifyLen = verifyBlockBucket(actualBlock, blockSize)
			}

			// Pre-compile verifyExec for this bucket length outside timed decode window.
			cacheInputOffset := 2
			if hasLinear {
				cacheInputOffset = 3
			}
			verifyShapes := make([]shapes.Shape, cacheInputOffset+len(kvSerialized))
			verifyShapes[0] = shapes.Make(dtypes.Int32, 1, verifyLen)
			verifyShapes[1] = shapes.Make(dtypes.Int32)
			if hasLinear {
				verifyShapes[2] = shapes.Make(dtypes.Int32)
			}
			for i, ct := range kvSerialized {
				verifyShapes[cacheInputOffset+i] = ct.Shape()
			}
			if compiled, dur, err := r.ensureCompiled(verifyExec, "draft_verify", false, verifyShapes); err != nil {
				return genResult{}, fmt.Errorf("draft verify compile failed: %w", err)
			} else if compiled {
				compileTime += dur
				compileCount++
			}

			stepStart := time.Now()
			stepCPUStart := support.CPUTime()

			// 2. Prepare verify inputs (pad dynamic-length candidateBlock to bucket verifyLen;
			// skip buffer donation for wrapping sliding-window layers; linear-attention layers use
			// history-buffered in-graph rollback and always donate).
			verifyTokens := make([]int32, verifyLen)
			copy(verifyTokens, candidateBlock)
			blockTensor := tensors.FromFlatDataAndDimensions(verifyTokens, 1, verifyLen)
			posTensor := tensors.FromValue(int32(anchorPos))
			var commitIdxTensor *tensors.Tensor
			verifyInputs := make([]any, cacheInputOffset+len(kvSerialized))
			verifyInputs[0] = blockTensor
			verifyInputs[1] = posTensor
			if hasLinear {
				commitIdxTensor = tensors.FromValue(prevCommitIdx)
				verifyInputs[2] = commitIdxTensor
			}

			var wrappedBackups kvcache.KVCacheTensors
			slidingWindow := r.hfModel.Config.SlidingWindow
			sinkPos := r.kvCacheConfig.SinkPositions
			for i, scopePath := range r.kvCacheConfig.OrderedScopes {
				kKey := scopePath + kvcache.KeySuffix
				vKey := scopePath + kvcache.ValueSuffix
				kT := kvSerialized[2*i]
				vT := kvSerialized[2*i+1]
				isLinear := r.kvCacheConfig.GetLayerType(scopePath) == attention.LinearLayer
				needsWrapBackup := false
				if !isLinear {
					cacheSeqLen := kT.Shape().Dimensions[seqAxis]
					// Only backup wrapping sliding-window slots if the cache lacks verifyLen slots
					// of headroom beyond SlidingWindow (when cacheSeqLen - sinkPos >= slidingWindow + verifyLen,
					// rejected draft slots only overwrite expired tokens strictly outside the window).
					needsWrapBackup = anchorPos+verifyLen > cacheSeqLen &&
						(slidingWindow <= 0 || cacheSeqLen-sinkPos < slidingWindow+verifyLen)
				}
				if needsWrapBackup {
					if wrappedBackups == nil {
						wrappedBackups = make(kvcache.KVCacheTensors)
					}
					wrappedBackups[kKey] = kT
					wrappedBackups[vKey] = vT
					verifyInputs[cacheInputOffset+2*i] = kT
					verifyInputs[cacheInputOffset+2*i+1] = vT
				} else {
					donatedK, err := DonateTensorBuffer(kT, r.backend, 0)
					if err != nil {
						blockTensor.FinalizeAll()
						posTensor.FinalizeAll()
						if commitIdxTensor != nil {
							commitIdxTensor.FinalizeAll()
						}
						return genResult{}, err
					}
					donatedV, err := DonateTensorBuffer(vT, r.backend, 0)
					if err != nil {
						blockTensor.FinalizeAll()
						posTensor.FinalizeAll()
						if commitIdxTensor != nil {
							commitIdxTensor.FinalizeAll()
						}
						return genResult{}, err
					}
					verifyInputs[cacheInputOffset+2*i] = donatedK
					verifyInputs[cacheInputOffset+2*i+1] = donatedV
				}
			}
			kvCacheTensors = nil

			// 3. Target parallel verification pass.
			verifyOutputs, err := verifyExec.Call(verifyInputs...)
			blockTensor.FinalizeAll()
			posTensor.FinalizeAll()
			if commitIdxTensor != nil {
				commitIdxTensor.FinalizeAll()
			}
			if err != nil {
				for _, bt := range wrappedBackups {
					bt.FinalizeAll()
				}
				return genResult{}, fmt.Errorf("draft verify failed at pos %d: %w", anchorPos, err)
			}

			predTensor := verifyOutputs[0]
			var verifyHidden *tensors.Tensor
			if hasHidden {
				verifyHidden = verifyOutputs[1]
				kvCacheTensors = r.kvCacheConfig.DeserializeTensors(verifyOutputs[2:])
			} else {
				kvCacheTensors = r.kvCacheConfig.DeserializeTensors(verifyOutputs[1:])
			}

			predIDs, err := tensors.CopyFlatData[int32](predTensor)
			predTensor.FinalizeAll()
			if err != nil {
				if verifyHidden != nil {
					verifyHidden.FinalizeAll()
				}
				for _, bt := range wrappedBackups {
					bt.FinalizeAll()
				}
				return genResult{}, err
			}

			// 4. Verify proposed draft block against teacher sequence (if teacher-forced) or target predictions.
			activePreds := predIDs[:actualBlock]
			var verifyRes draft.VerifyResult
			if ref != nil {
				stepStartIdx := len(allGenIDs)
				var teacherNext []int32
				if stepStartIdx < len(refTokens32) {
					teacherNext = refTokens32[stepStartIdx:]
				}
				verifyRes = draft.VerifyTeacherForcedPreds(candidateBlock, activePreds, teacherNext)
			} else {
				verifyRes = draft.VerifyGreedyPreds(candidateBlock, activePreds)
			}

			draftSteps++
			draftProposed += actualBlock - 1
			draftAccepted += verifyRes.NumDraftAccepted
			for i := 0; i < verifyRes.NumDraftAccepted && i < len(draftPosAccepted); i++ {
				draftPosAccepted[i]++
			}

			numCommitted := 1 + verifyRes.NumDraftAccepted
			if isTokenDrafter {
				tokenDrafter.Commit(numCommitted)
			}
			prevCommitIdx = int32(numCommitted - 1)
			var nextAnchor int32
			done := false

			for k := range len(verifyRes.AcceptedTokens) {
				if len(allGenIDs) >= totalSteps {
					done = true
					break
				}
				pred := int(verifyRes.TargetPredictions[k])
				stepIdx := len(allGenIDs)
				checkTeacherStep(stepIdx, pred)
				allGenIDs = append(allGenIDs, pred)
				if !r.stopTokens[pred] {
					displayIDs = append(displayIDs, pred)
				}
				nextAnchor = verifyRes.AcceptedTokens[k]

				if ref != nil {
					if stepIdx >= len(ref.tokenIDs) {
						// Final expected stop step reached.
						done = true
						break
					}
				} else {
					if r.stopTokens[pred] {
						stoppedOnEOS = true
						done = true
						break
					}
				}
			}

			// 5. Restore any ring-buffer KV slots overwritten by rejected/truncated draft tokens.
			if len(wrappedBackups) > 0 {
				if numCommitted < verifyLen {
					if err := restoreWrappedKVSlotsBench(
						kvCacheTensors, wrappedBackups,
						r.kvCacheConfig.Layout, r.kvCacheConfig.SinkPositions,
						anchorPos+numCommitted, anchorPos+verifyLen,
					); err != nil {
						if verifyHidden != nil {
							verifyHidden.FinalizeAll()
						}
						for _, bt := range wrappedBackups {
							bt.FinalizeAll()
						}
						return genResult{}, err
					}
				}
				for _, bt := range wrappedBackups {
					bt.FinalizeAll()
				}
			}

			if done || len(allGenIDs) >= totalSteps {
				if verifyHidden != nil {
					verifyHidden.FinalizeAll()
				}
				decodeTime += proposeElapsed + time.Since(stepStart)
				decodeCPUTime += proposeCPUElapsed + (support.CPUTime() - stepCPUStart)
				break
			}

			// 6. Pass unsliced [1, blockSize, D] verify hidden states directly on-device to DFlash2.
			// Drafter writes them in-place via DynamicUpdateSlice at contextPos=anchorPos and masks
			// out uncommitted slots >= anchorPos+numCommitted, eliminating host D2H+H2D copies and
			// keeping a single fixed-shape Draft graph / CUDA Graph across all verify steps.
			pendingHidden = verifyHidden

			decodeTime += proposeElapsed + time.Since(stepStart)
			decodeCPUTime += proposeCPUElapsed + (support.CPUTime() - stepCPUStart)

			anchorToken = nextAnchor
			anchorPos += numCommitted
		}
	}

	rawText := r.tokenizer.Decode(displayIDs)
	text := trimSpaceString(rawText)
	res := genResult{
		text:          text,
		rawText:       rawText,
		allGenIDs:     allGenIDs,
		stoppedOnEOS:  stoppedOnEOS,
		promptTokens:  promptLen,
		bucketLen:     bucketLen,
		genTokens:     len(allGenIDs),
		ttft:          ttft,
		decodeTime:    decodeTime,
		decodeCPUTime: decodeCPUTime,
		totalTime:     ttft + decodeTime,
		compileTime:   compileTime,
		compileCount:  compileCount,
		draftSteps:       draftSteps,
		draftProposed:    draftProposed,
		draftAccepted:    draftAccepted,
		draftPosAccepted: draftPosAccepted,
	}
	if ref != nil {
		comparedTotal := len(ref.tokenIDs)
		if ref.expectStop {
			comparedTotal++
		}
		res.teacherForced = true
		res.teacherMatchedTokens = matchedTokens
		res.teacherTotalTokens = comparedTotal
		res.teacherExactMatch = comparedTotal > 0 && matchedTokens == comparedTotal
		res.firstMismatchStep = firstMismatchStep
		res.firstMismatchGot = firstMismatchGot
		res.firstMismatchWant = firstMismatchWant
	}
	return res, nil
}

func trimSpaceString(s string) string {
	// Avoid re-importing strings just for TrimSpace by trimming via standard whitespace helper.
	i, j := 0, len(s)
	for i < j && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i++
	}
	for j > i && (s[j-1] == ' ' || s[j-1] == '\t' || s[j-1] == '\n' || s[j-1] == '\r') {
		j--
	}
	return s[i:j]
}

// sliceHiddenPrefix slices a [1, seqLen, hiddenDim] tensor along axis 1 to [1, numTokens, hiddenDim].
func sliceHiddenPrefix(t *tensors.Tensor, numTokens int) (*tensors.Tensor, error) {
	sh := t.Shape()
	if sh.Rank() != 3 || sh.Dimensions[0] != 1 {
		return nil, fmt.Errorf("expected hidden states shape [1, seqLen, hiddenDim], got %s", sh)
	}
	if numTokens <= 0 || numTokens > sh.Dimensions[1] {
		return nil, fmt.Errorf("invalid hidden slice length %d for shape %s", numTokens, sh)
	}
	outShape := shapes.Make(sh.DType, 1, numTokens, sh.Dimensions[2])
	out := tensors.FromShape(outShape)
	copyBytes := int(outShape.ByteSize())

	var copyErr error
	if err := t.ConstBytes(func(src []byte) {
		copyErr = out.MutableBytes(func(dst []byte) {
			copy(dst[:copyBytes], src[:copyBytes])
		})
	}); err != nil {
		out.FinalizeAll()
		return nil, err
	}
	if copyErr != nil {
		out.FinalizeAll()
		return nil, copyErr
	}
	return out, nil
}

func restoreWrappedKVSlotsBench(
	updated kvcache.KVCacheTensors,
	backups kvcache.KVCacheTensors,
	layout attention.AxesLayout,
	sinkPositions int,
	rejectStart, rejectEnd int,
) error {
	for key, backupT := range backups {
		updT, ok := updated[key]
		if !ok || updT == nil {
			continue
		}
		sh := updT.Shape()
		if sh.Rank() != 4 {
			continue
		}
		B := sh.Dimensions[0]
		elemBytes := int(sh.ByteSize() / int64(sh.Size()))
		cacheSeqLen := sh.Dimensions[2]
		if layout == attention.LayoutBSHD {
			cacheSeqLen = sh.Dimensions[1]
		}
		slotForPos := func(p int) int {
			if p < cacheSeqLen {
				return p
			}
			if sinkPositions > 0 && cacheSeqLen > sinkPositions {
				rollingSize := cacheSeqLen - sinkPositions
				return ((p - sinkPositions) % rollingSize) + sinkPositions
			}
			return p % cacheSeqLen
		}
		var copyErr error
		if err := backupT.ConstBytes(func(src []byte) {
			copyErr = updT.MutableBytes(func(dst []byte) {
				if layout == attention.LayoutBSHD {
					H, D := sh.Dimensions[2], sh.Dimensions[3]
					slotBytes := H * D * elemBytes
					batchBytes := cacheSeqLen * slotBytes
					for p := rejectStart; p < rejectEnd; p++ {
						slot := slotForPos(p)
						for b := range B {
							off := b*batchBytes + slot*slotBytes
							copy(dst[off:off+slotBytes], src[off:off+slotBytes])
						}
					}
				} else {
					H, D := sh.Dimensions[1], sh.Dimensions[3]
					slotBytes := D * elemBytes
					headBytes := cacheSeqLen * slotBytes
					for p := rejectStart; p < rejectEnd; p++ {
						slot := slotForPos(p)
						for b := range B {
							for h := range H {
								off := (b*H+h)*headBytes + slot*slotBytes
								copy(dst[off:off+slotBytes], src[off:off+slotBytes])
							}
						}
					}
				}
			})
		}); err != nil {
			return err
		}
		if copyErr != nil {
			return copyErr
		}
	}
	return nil
}
